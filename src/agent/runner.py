"""Orchestrator for the LLM-based ETL agent."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import yaml

from src.agent.executor import execute_mapping, validate_mapping_spec
from src.agent.llm_client import (
    call_llm,
    create_client,
    load_env,
    resolve_model_deployment,
)
from src.agent.prompts import SYSTEM_PROMPT, render_user_prompt
from src.agent.sampler import select_diverse_rows
from src.agent.usage import LLMUsageCollector
from src.export.export_helpers import build_surrogate_map
from src.utils.config import project_root, resolve_from_root

logger = logging.getLogger(__name__)

# Table pair configurations: source -> OMOP target
# type_concept_ids: fixed constants the executor sets (not memorized by the agent)
# terminology_fields: source columns whose unique values are sent to the LLM
TABLE_PAIRS = [
    {
        "target_table": "person",
        "pk_field": "person_id",
        "pk_source_field": "patient_id",
        "fk_config": [],
        "type_concept_ids": {},
        "fixed_value_fields": {
            "race_concept_id": 0,
            "ethnicity_concept_id": 0,
        },
        "direct_concept_id_fields": ["gender_concept_id"],
        "terminology_fields": ["sex", "race", "gender_code", "race_text"],
        "mapping_guidance": (
            "For gender_concept_id, infer the standard OMOP Gender concept_id "
            "directly from the source gender/sex value. Preserve the source "
            "gender/sex surface in gender_source_value. Preserve patient_id in "
            "person_source_value. Race and ethnicity concept IDs are not part of "
            "the terminology task for this benchmark; keep race_concept_id and "
            "ethnicity_concept_id at 0 and preserve race text in race_source_value "
            "when present."
        ),
        "concept_hint": (
            "Infer standard OMOP Gender concept IDs from source gender/sex values."
        ),
    },
    {
        "target_table": "visit_occurrence",
        "pk_field": "visit_occurrence_id",
        "pk_source_field": "encounter_id",
        "fk_config": [
            {
                "target_field": "person_id",
                "source_field": "patient_id",
                "surrogate_map_key": "patient_id",
            },
        ],
        "type_concept_ids": {
            "visit_type_concept_id": 32827,  # EHR encounter record
        },
        "direct_concept_id_fields": ["visit_concept_id"],
        "terminology_fields": ["encounter_type", "visit_type"],
        "mapping_guidance": (
            "For visit_concept_id, infer the standard OMOP Visit concept_id "
            "directly from the source encounter/visit type. Preserve the source "
            "encounter identifier in visit_source_value; do not use "
            "visit_source_value for the OMOP concept code."
        ),
        "concept_hint": (
            "Infer standard OMOP Visit concept IDs from source encounter/visit type values."
        ),
    },
    {
        "target_table": "measurement",
        "pk_field": "measurement_id",
        "pk_source_field": "lab_result_id",
        "fk_config": [
            {
                "target_field": "person_id",
                "source_field": "patient_id",
                "surrogate_map_key": "patient_id",
            },
            {
                "target_field": "visit_occurrence_id",
                "source_field": "encounter_id",
                "surrogate_map_key": "encounter_id",
            },
        ],
        "type_concept_ids": {
            "measurement_type_concept_id": 32817,  # EHR
        },
        "terminology_concept_id_fields": ["measurement_concept_id"],
        "terminology_source_value_fields": ["measurement_source_value"],
        "terminology_fields": ["test_name", "test_code", "lab_name", "lab_code"],
        "mapping_guidance": (
            "For OMOP measurement timing, map the clinical measurement timestamp rather than "
            "the reporting timestamp. Prefer collection_datetime over result_datetime when both "
            "exist. On split-schema inputs, recombine collection_date + collection_time first; "
            "only fall back to result_date + result_time when the collection timestamp is missing. "
            "measurement_date must be the date portion of the same chosen timestamp. "
            "value_source_value should preserve the reported result surface by preferring "
            "result_value_raw, then result_text, then result_num. "
            "Measurement lab names may be compressed site-style aliases rather than canonical "
            "LOINC display names. Preserve any explicit specimen, method, assay, or population "
            "cues when resolving terminology."
        ),
        "concept_hint": (
            "Map EVERY lab test name to its LOINC code using your medical knowledge. "
            "You MUST generate one concept_entry per unique test_name from the inventory. "
            "Put the LOINC code in measurement_source_value so the executor can link it. "
            "If a lab name is abbreviated or compressed, expand it conservatively before "
            "resolving terminology, but do not invent unsupported qualifiers."
        ),
    },
    {
        "target_table": "drug_exposure",
        "pk_field": "drug_exposure_id",
        "pk_source_field": "med_order_id",
        "fk_config": [
            {
                "target_field": "person_id",
                "source_field": "patient_id",
                "surrogate_map_key": "patient_id",
            },
            {
                "target_field": "visit_occurrence_id",
                "source_field": "encounter_id",
                "surrogate_map_key": "encounter_id",
            },
        ],
        "type_concept_ids": {
            "drug_type_concept_id": 32838,  # EHR prescription
        },
        "mapping_guidance": (
            "Preserve explicit route cues in route_source_value whenever the source "
            "contains them. Recover route text from sig, route-like source fields, "
            "or medication wording when needed rather than leaving route_source_value "
            "blank. Preserve product detail in drug_source_value and sig instead of "
            "normalizing it away. When date/time inputs are split across columns, "
            "use single-expression pandas code with no temporary assignments."
        ),
        "terminology_concept_id_fields": ["drug_concept_id"],
        "terminology_source_value_fields": ["drug_source_value"],
        "terminology_fields": ["generic_name", "drug_name", "medication"],
        "concept_hint": (
            "Map EVERY medication to the RxNorm code implied by the source wording. "
            "Preserve product-level specificity when the source surface includes "
            "strength, dose form, route, or brand detail; only use ingredient-level "
            "codes when the source surface is ingredient-like. You MUST generate the "
            "concept_entries needed for the medication terms you rely on from the "
            "inventory. Put the chosen RxNorm code in drug_source_value so the "
            "executor can link it."
        ),
    },
]

_BENCHMARK_FK_SOURCES = {
    "patient_id": ("canonical_patient.csv", "patient_id"),
    "encounter_id": ("canonical_encounter.csv", "encounter_id"),
}


def _find_table_pair(target_table: str) -> dict:
    """Find the table pair config for a given target table."""
    for pair in TABLE_PAIRS:
        if pair["target_table"] == target_table:
            return pair
    valid = [p["target_table"] for p in TABLE_PAIRS]
    raise ValueError(f"Unknown target table: {target_table!r}. Valid: {valid}")


def _load_target_schema(target_schemas_path: Path | None, target_table: str) -> list[dict]:
    """Load OMOP target schema fields from target_schemas.yaml."""
    if target_schemas_path is None:
        target_schemas_path = project_root() / "configs" / "generator" / "target_schemas.yaml"
    with open(target_schemas_path) as f:
        schemas = yaml.safe_load(f)
    return schemas["omop"]["tables"][target_table]["fields"]


def _collect_unique_values(
    source_df: pd.DataFrame, terminology_fields: list[str]
) -> dict[str, list[str]]:
    """Collect unique non-null values for terminology fields."""
    unique_values: dict[str, list[str]] = {}
    for col in terminology_fields:
        if col in source_df.columns:
            vals = sorted(
                v
                for v in source_df[col].dropna().unique()
                if str(v).strip() != ""
            )
            unique_values[col] = [str(v) for v in vals]
    return unique_values


def _build_fk_surrogate_maps(
    source_df: pd.DataFrame,
    fk_config: list[dict],
    *,
    benchmark_run_id: str | None = None,
    canonical_root: str | Path | None = None,
) -> dict[str, dict[str, int]]:
    """Build FK surrogate maps from the authoritative benchmark package when available.

    The thesis benchmark treats surrogate PK/FK assignment as harness-owned logic.
    When benchmark_run_id is provided, use the full canonical patient/encounter tables
    so table-slice runs like measurement and drug_exposure stay aligned with OMOP truth.
    """
    surrogate_maps: dict[str, dict[str, int]] = {}
    if not fk_config:
        return surrogate_maps

    if benchmark_run_id:
        canonical_dir = resolve_from_root(canonical_root or "data/canonical") / benchmark_run_id
        for fk in fk_config:
            map_key = fk.get("surrogate_map_key", fk["source_field"])
            if map_key in surrogate_maps:
                continue
            source = _BENCHMARK_FK_SOURCES.get(map_key)
            if source is None:
                src_col = fk["source_field"]
                if src_col in source_df.columns:
                    surrogate_maps[map_key] = build_surrogate_map(source_df[src_col])
                continue

            file_name, column_name = source
            path = canonical_dir / file_name
            if not path.exists():
                raise FileNotFoundError(
                    "Benchmark FK surrogate map requires canonical source table: "
                    f"{path}"
                )
            canonical_df = pd.read_csv(path, dtype=str)
            if column_name not in canonical_df.columns:
                raise ValueError(
                    f"Canonical table {path} is missing required column {column_name!r}."
                )
            surrogate_maps[map_key] = build_surrogate_map(canonical_df[column_name])
        return surrogate_maps

    for fk in fk_config:
        src_col = fk["source_field"]
        map_key = fk.get("surrogate_map_key", src_col)
        if src_col in source_df.columns:
            surrogate_maps[map_key] = build_surrogate_map(source_df[src_col])
    return surrogate_maps


def run_single_table(
    source_csv: Path,
    target_table: str,
    output_dir: Path,
    *,
    target_schemas_path: Path | None = None,
    seed: int = 42,
    n_samples: int = 10,
    model: str | None = None,
    concept_id_offset: int | None = None,
    benchmark_run_id: str | None = None,
    canonical_root: str | Path | None = None,
    usage_collector: LLMUsageCollector | None = None,
) -> dict:
    """Run the ETL agent on a single source table.

    Args:
        source_csv: Path to the noisy source CSV file.
        target_table: OMOP target table name.
        output_dir: Directory for output files.
        target_schemas_path: Override path to target_schemas.yaml.
        seed: RNG seed for diverse sampling.
        n_samples: Number of diverse sample rows to show the LLM.
        model: Foundry deployment name (default from env or 'gpt-5.4').
        concept_id_offset: Starting concept_id. If None, reads from
            the offset tracker file in output_dir, or defaults to 2B.

    Returns:
        Summary dict with file paths and row counts.
    """
    # Load environment and create client
    load_env()
    client = create_client()
    deployment = resolve_model_deployment(model)

    # Load target schema
    target_fields = _load_target_schema(target_schemas_path, target_table)
    pair = _find_table_pair(target_table)

    # Read source CSV
    logger.info("Reading source: %s", source_csv)
    source_df = pd.read_csv(source_csv, dtype=str)
    logger.info("Source shape: %s", source_df.shape)

    surrogate_maps = _build_fk_surrogate_maps(
        source_df,
        pair["fk_config"],
        benchmark_run_id=benchmark_run_id,
        canonical_root=canonical_root,
    )

    # Select diverse sample rows
    sample_df = select_diverse_rows(source_df, n=n_samples, seed=seed)
    sample_csv = sample_df.to_csv(index=False)

    # Collect unique values for terminology fields
    unique_values = _collect_unique_values(source_df, pair.get("terminology_fields", []))

    # Determine PK, FK, and type-concept fields to skip
    pk_fields = [pair["pk_field"]]
    fk_fields = [fk["target_field"] for fk in pair["fk_config"]]
    type_concept_fields = list(pair.get("type_concept_ids", {}).keys())
    type_concept_fields.extend(pair.get("fixed_value_fields", {}).keys())

    # Render prompt
    user_prompt = render_user_prompt(
        target_table=target_table,
        target_fields=target_fields,
        sample_csv=sample_csv,
        source_columns=list(source_df.columns),
        row_count=len(source_df),
        concept_hint=pair["concept_hint"],
        mapping_guidance=pair.get("mapping_guidance"),
        pk_fields=pk_fields,
        fk_fields=fk_fields,
        type_concept_fields=type_concept_fields,
        unique_values=unique_values,
        model_name=deployment,
    )

    # Call LLM
    logger.info("Calling LLM for %s mapping...", target_table)
    mapping_spec = call_llm(
        client,
        SYSTEM_PROMPT,
        user_prompt,
        deployment,
        usage_collector=usage_collector,
        call_kind="arch_a_mapping",
    )

    # Save mapping spec
    spec_dir = output_dir / "mapping_specs"
    spec_dir.mkdir(parents=True, exist_ok=True)
    spec_path = spec_dir / f"{target_table}_spec.json"
    with open(spec_path, "w") as f:
        json.dump(mapping_spec, f, indent=2)
    logger.info("Saved mapping spec: %s", spec_path)
    validate_mapping_spec(mapping_spec, target_schema=target_fields)

    # Resolve concept_id_offset — read tracker or default
    if concept_id_offset is None:
        concept_id_offset = _read_concept_offset(output_dir)

    # Execute mapping
    logger.info("Executing mapping on %d rows...", len(source_df))
    target_df, concept_df = execute_mapping(
        source_df,
        mapping_spec,
        target_schema=target_fields,
        pk_field=pair["pk_field"],
        pk_source_field=pair.get("pk_source_field"),
        fk_config=pair["fk_config"],
        surrogate_maps=surrogate_maps,
        concept_id_offset=concept_id_offset,
        type_concept_ids=pair.get("type_concept_ids", {}),
        fixed_value_fields=pair.get("fixed_value_fields", {}),
        direct_concept_id_fields=pair.get("direct_concept_id_fields", ()),
    )

    # Write outputs
    output_dir.mkdir(parents=True, exist_ok=True)
    target_path = output_dir / f"{target_table}.csv"
    target_df.to_csv(target_path, index=False)
    logger.info("Wrote %s (%d rows)", target_path, len(target_df))

    # Append to concept.csv with non-colliding IDs
    concept_path = output_dir / "concept.csv"
    if not concept_df.empty:
        if concept_path.exists():
            existing = pd.read_csv(concept_path)
            concept_df = pd.concat([existing, concept_df], ignore_index=True)
        concept_df.to_csv(concept_path, index=False)
        logger.info("Wrote %s (%d total entries)", concept_path, len(concept_df))

        # Update offset tracker for next table
        next_offset = concept_id_offset + len(mapping_spec.get("concept_entries", []))
        _write_concept_offset(output_dir, next_offset)

    return {
        "target_table": target_table,
        "source_file": str(source_csv),
        "target_file": str(target_path),
        "concept_file": str(concept_path),
        "spec_file": str(spec_path),
        "source_rows": len(source_df),
        "target_rows": len(target_df),
        "concept_entries": len(mapping_spec.get("concept_entries", [])),
    }


def _read_concept_offset(output_dir: Path) -> int:
    """Read the current concept_id offset from tracker file."""
    tracker = output_dir / ".concept_offset"
    if tracker.exists():
        return int(tracker.read_text().strip())
    return 2_000_000_000


def _write_concept_offset(output_dir: Path, offset: int) -> None:
    """Write the next concept_id offset to tracker file."""
    tracker = output_dir / ".concept_offset"
    tracker.write_text(str(offset))
