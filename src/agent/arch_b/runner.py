"""Architecture B runner: schema-first ETL with grounded terminology tool calls."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import pandas as pd

from src.agent.arch_b.tools import build_tool_handler, build_tool_specs
from src.agent.executor import execute_mapping, validate_mapping_spec
from src.agent.llm_client import (
    ToolExecutionError,
    ToolPolicyError,
    call_llm,
    call_llm_with_tools,
    create_client,
    load_env,
    resolve_model_deployment,
)
from src.agent.prompts import (
    ARCHITECTURE_B_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    render_architecture_b_user_prompt,
    render_user_prompt,
)
from src.agent.runner import (
    _build_fk_surrogate_maps,
    _collect_unique_values,
    _find_table_pair,
    _load_target_schema,
    _read_concept_offset,
    _write_concept_offset,
)
from src.agent.sampler import select_diverse_rows
from src.agent.usage import LLMUsageCollector

logger = logging.getLogger(__name__)

_TERMINOLOGY_TARGETS = {"measurement", "drug_exposure"}
_REQUIRED_TOOL_NAMES = {
    "measurement": {"search_loinc_candidates", "get_loinc_candidate_evidence"},
    "drug_exposure": {"resolve_rxnorm_candidates"},
}
_MAX_TOOL_CALLS_BY_TARGET = {
    "measurement": 64,
    "drug_exposure": 24,
}


def run_single_table_arch_b(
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
    """Run Architecture B on a single table.

    Architecture B keeps Architecture A's deterministic executor and mapping-spec
    contract, but requires grounded terminology tool use for labs and medications.
    """
    load_env()
    client = create_client()
    deployment = resolve_model_deployment(model)

    target_fields = _load_target_schema(target_schemas_path, target_table)
    pair = _find_table_pair(target_table)

    logger.info("Reading source: %s", source_csv)
    source_df = pd.read_csv(source_csv, dtype=str)
    logger.info("Source shape: %s", source_df.shape)

    surrogate_maps = _build_fk_surrogate_maps(
        source_df,
        pair["fk_config"],
        benchmark_run_id=benchmark_run_id,
        canonical_root=canonical_root,
    )

    sample_df = select_diverse_rows(source_df, n=n_samples, seed=seed)
    sample_csv_text = sample_df.to_csv(index=False)
    unique_values = _collect_unique_values(source_df, pair.get("terminology_fields", []))

    pk_fields = [pair["pk_field"]]
    fk_fields = [fk["target_field"] for fk in pair["fk_config"]]
    type_concept_fields = list(pair.get("type_concept_ids", {}).keys())
    type_concept_fields.extend(pair.get("fixed_value_fields", {}).keys())

    terminology_trace_path = output_dir / "terminology_evidence.jsonl"
    if target_table in _TERMINOLOGY_TARGETS:
        user_prompt = render_architecture_b_user_prompt(
            target_table=target_table,
            target_fields=target_fields,
            sample_csv=sample_csv_text,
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
        tools = build_tool_specs(target_table)
        tool_handler = build_tool_handler(target_table)
        mapping_spec, tool_traces = call_llm_with_tools(
            client,
            ARCHITECTURE_B_SYSTEM_PROMPT,
            user_prompt,
            deployment,
            tools=tools,
            tool_handler=tool_handler,
            required_tool_names=_REQUIRED_TOOL_NAMES[target_table],
            max_tool_calls=_resolve_arch_b_tool_budget(
                target_table=target_table,
                unique_values=unique_values,
            ),
            usage_collector=usage_collector,
            call_kind="arch_b_tool_loop",
        )
        _write_jsonl(terminology_trace_path, tool_traces)
        terminology_coverage = _build_terminology_coverage_summary(
            target_table=target_table,
            unique_values=unique_values,
            tool_traces=tool_traces,
        )
    else:
        user_prompt = render_user_prompt(
            target_table=target_table,
            target_fields=target_fields,
            sample_csv=sample_csv_text,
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
        mapping_spec = call_llm(
            client,
            SYSTEM_PROMPT,
            user_prompt,
            deployment,
            usage_collector=usage_collector,
            call_kind="arch_b_mapping",
        )
        tool_traces = []
        terminology_coverage = {}

    spec_dir = output_dir / "mapping_specs"
    spec_dir.mkdir(parents=True, exist_ok=True)
    spec_path = spec_dir / f"{target_table}_spec.json"
    with spec_path.open("w", encoding="utf-8") as handle:
        json.dump(mapping_spec, handle, indent=2)
    logger.info("Saved mapping spec: %s", spec_path)
    validate_mapping_spec(mapping_spec, target_schema=target_fields)

    if concept_id_offset is None:
        concept_id_offset = _read_concept_offset(output_dir)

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

    output_dir.mkdir(parents=True, exist_ok=True)
    target_path = output_dir / f"{target_table}.csv"
    target_df.to_csv(target_path, index=False)
    logger.info("Wrote %s (%d rows)", target_path, len(target_df))

    concept_path = output_dir / "concept.csv"
    if not concept_df.empty:
        if concept_path.exists():
            existing = pd.read_csv(concept_path)
            concept_df = pd.concat([existing, concept_df], ignore_index=True)
        concept_df.to_csv(concept_path, index=False)
        logger.info("Wrote %s (%d total entries)", concept_path, len(concept_df))
        next_offset = concept_id_offset + len(mapping_spec.get("concept_entries", []))
        _write_concept_offset(output_dir, next_offset)

    summary = {
        "architecture": "b",
        "target_table": target_table,
        "source_file": str(source_csv),
        "target_file": str(target_path),
        "concept_file": str(concept_path),
        "spec_file": str(spec_path),
        "source_rows": len(source_df),
        "target_rows": len(target_df),
        "concept_entries": len(mapping_spec.get("concept_entries", [])),
        "terminology_trace_file": (
            str(terminology_trace_path)
            if target_table in _TERMINOLOGY_TARGETS
            else None
        ),
        "terminology_tool_calls": len(tool_traces),
    }
    if terminology_coverage:
        summary.update(terminology_coverage)
    return summary


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True))
            handle.write("\n")


def _build_terminology_coverage_summary(
    *,
    target_table: str,
    unique_values: dict[str, list[str]],
    tool_traces: list[dict],
) -> dict[str, int | float | list[str]]:
    if target_table != "measurement":
        return {}

    inventory_values = unique_values.get("lab_name") or unique_values.get("test_name") or []
    normalized_inventory = [
        cleaned
        for value in inventory_values
        if (cleaned := _clean_query_text(value))
    ]
    distinct_queries = {
        _clean_query_text(trace.get("arguments", {}).get("query"))
        for trace in tool_traces
        if trace.get("tool_name") == "search_loinc_candidates"
    }
    distinct_queries.discard("")

    covered_values = {
        value
        for value in normalized_inventory
        if any(query in _measurement_query_variants(value) for query in distinct_queries)
    }
    total = len(normalized_inventory)
    coverage_ratio = 0.0 if total == 0 else len(covered_values) / total

    unqueried_preview = [
        value for value in normalized_inventory if value not in covered_values
    ][:10]
    return {
        "terminology_unique_values": total,
        "terminology_distinct_queries": len(distinct_queries),
        "terminology_query_coverage_ratio": coverage_ratio,
        "terminology_unqueried_values_preview": unqueried_preview,
    }


def _resolve_arch_b_tool_budget(
    *,
    target_table: str,
    unique_values: dict[str, list[str]],
) -> int:
    if target_table != "measurement":
        return _MAX_TOOL_CALLS_BY_TARGET.get(target_table, 12)

    inventory_values = unique_values.get("lab_name") or unique_values.get("test_name") or []
    distinct_inventory = len([value for value in inventory_values if _clean_query_text(value)])
    baseline = _MAX_TOOL_CALLS_BY_TARGET.get(target_table, 12)
    scaled = (distinct_inventory * 2) + 16
    return max(baseline, min(160, scaled))


def _measurement_query_variants(value: str) -> set[str]:
    normalized = _clean_query_text(value)
    variants = {normalized}

    match = re.fullmatch(r"(.+),\s*wb", normalized, flags=re.IGNORECASE)
    if match is not None:
        analyte = match.group(1).strip()
        variants.add(f"{analyte}, whole blood")
        variants.add(f"whole blood {analyte}")
        if analyte.endswith(" total"):
            shortened = analyte[: -len(" total")].strip()
            variants.add(f"{shortened}, whole blood")
            variants.add(f"whole blood {shortened}")

    match = re.fullmatch(r"(.+),\s*serum", normalized, flags=re.IGNORECASE)
    if match is not None:
        analyte = match.group(1).strip()
        variants.add(f"{analyte} in serum or plasma")
        variants.add(f"serum {analyte}")

    if normalized == "egfr":
        variants.add("egfr mdrd")

    return {variant for variant in variants if variant}


def _clean_query_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


__all__ = [
    "ToolExecutionError",
    "ToolPolicyError",
    "run_single_table_arch_b",
]
