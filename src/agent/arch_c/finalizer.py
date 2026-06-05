"""Deterministic finalization for Architecture C semantic outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.agent.executor import _build_concept_df, _coerce_direct_concept_ids, _link_concepts
from src.agent.runner import _BENCHMARK_FK_SOURCES, _find_table_pair, _load_target_schema
from src.export.export_helpers import build_surrogate_map, map_to_surrogate

SEMANTIC_OUTPUT_DIR = "semantic"


class SemanticFinalizationError(ValueError):
    """Raised when Architecture C semantic output cannot be finalized."""


def semantic_output_path(output_dir: Path, target_table: str) -> Path:
    return Path(output_dir) / SEMANTIC_OUTPUT_DIR / f"{target_table}.csv"


def build_table_contract(
    *,
    target_table: str,
    target_schema: list[dict[str, Any]],
) -> dict[str, Any]:
    """Return the per-table Architecture C semantic/finalizer contract."""
    pair = _find_table_pair(target_table)
    source_row_key = pair.get("pk_source_field")
    auto_fields = {pair["pk_field"]}
    auto_fields.update(fk["target_field"] for fk in pair["fk_config"])
    auto_fields.update(pair.get("type_concept_ids", {}).keys())
    auto_fields.update(pair.get("fixed_value_fields", {}).keys())
    auto_fields.update(pair.get("terminology_concept_id_fields", ()))

    target_field_names = [field["name"] for field in target_schema]
    direct_concept_fields = set(pair.get("direct_concept_id_fields", ()))
    semantic_fields = [
        name
        for name in target_field_names
        if name not in auto_fields or name in direct_concept_fields
    ]

    source_patient_key = _source_field_for_surrogate(pair, "patient_id")
    source_encounter_key = _source_field_for_surrogate(pair, "encounter_id")

    return {
        "source_row_key": source_row_key,
        "source_patient_key": source_patient_key,
        "source_encounter_key": source_encounter_key,
        "required_source_keys": _unique_non_null(
            [source_row_key, source_patient_key, source_encounter_key]
        ),
        "auto_fields": [name for name in target_field_names if name in auto_fields],
        "semantic_fields": semantic_fields,
        "type_constants": dict(pair.get("type_concept_ids", {})),
        "fixed_value_fields": dict(pair.get("fixed_value_fields", {})),
        "terminology_fields": {
            "source_inventory_fields": list(pair.get("terminology_fields", [])),
            "target_source_value_fields": list(pair.get("terminology_source_value_fields", [])),
            "target_concept_id_fields": list(pair.get("terminology_concept_id_fields", [])),
        },
    }


def finalize_semantic_output(
    *,
    target_table: str,
    output_dir: Path,
    benchmark_reference_dir: Path | None = None,
    target_schemas_path: Path | None = None,
    concept_id_offset: int = 2_000_000_000,
) -> dict[str, Any]:
    """Materialize final target CSV and concept.csv from C's semantic output."""
    pair = _find_table_pair(target_table)
    schema = _load_target_schema(target_schemas_path, target_table)
    contract = build_table_contract(target_table=target_table, target_schema=schema)
    output_dir = Path(output_dir)
    semantic_path = semantic_output_path(output_dir, target_table)
    spec_path = output_dir / "mapping_specs" / f"{target_table}_spec.json"
    target_path = output_dir / f"{target_table}.csv"
    concept_path = output_dir / "concept.csv"

    if not semantic_path.exists():
        raise SemanticFinalizationError(f"Missing semantic output: {semantic_path}")
    if not spec_path.exists():
        raise SemanticFinalizationError(f"Missing review spec: {spec_path}")

    semantic_df = pd.read_csv(semantic_path, dtype=str, keep_default_na=False)
    spec_payload = json.loads(spec_path.read_text(encoding="utf-8"))
    _assert_source_keys(semantic_df, contract["required_source_keys"], semantic_path)

    target_field_names = [field["name"] for field in schema]
    auto_fields = set(contract["auto_fields"])
    direct_concept_fields = set(pair.get("direct_concept_id_fields", ()))
    result_columns: dict[str, pd.Series] = {}

    for field_name in target_field_names:
        if field_name in auto_fields and field_name not in direct_concept_fields:
            continue
        if field_name not in semantic_df.columns:
            continue
        series = semantic_df[field_name].reset_index(drop=True)
        if field_name in direct_concept_fields:
            series = _coerce_direct_concept_ids(series, field_name)
        result_columns[field_name] = series

    source_row_key = contract["source_row_key"]
    if source_row_key and source_row_key in semantic_df.columns:
        pk_map = build_surrogate_map(semantic_df[source_row_key])
        result_columns[pair["pk_field"]] = pd.Series(
            map_to_surrogate(semantic_df[source_row_key], pk_map)
        )
    else:
        result_columns[pair["pk_field"]] = pd.Series(range(1, len(semantic_df) + 1))

    surrogate_maps = _build_reference_surrogate_maps(
        semantic_df=semantic_df,
        fk_config=pair["fk_config"],
        benchmark_reference_dir=benchmark_reference_dir,
    )
    for fk in pair["fk_config"]:
        source_fk = fk["source_field"]
        target_fk = fk["target_field"]
        map_key = fk.get("surrogate_map_key", source_fk)
        if source_fk not in semantic_df.columns:
            result_columns[target_fk] = pd.Series([0] * len(semantic_df))
            continue
        result_columns[target_fk] = pd.Series(
            map_to_surrogate(semantic_df[source_fk], surrogate_maps[map_key])
        )

    for field_name, concept_id in pair.get("type_concept_ids", {}).items():
        if field_name in target_field_names:
            result_columns[field_name] = pd.Series([concept_id] * len(semantic_df))
    for field_name, value in pair.get("fixed_value_fields", {}).items():
        if field_name in target_field_names:
            result_columns[field_name] = pd.Series([value] * len(semantic_df))

    concept_entries = spec_payload.get("concept_entries", [])
    if not isinstance(concept_entries, list):
        raise SemanticFinalizationError("Review spec field concept_entries must be a list.")
    concept_df = _build_concept_df(concept_entries, concept_id_offset)
    if not concept_df.empty:
        result_columns = _link_concepts(
            result_columns,
            concept_df,
            target_field_names,
            direct_concept_id_fields=direct_concept_fields,
        )

    target_df = pd.DataFrame()
    for field in schema:
        name = field["name"]
        if name in result_columns:
            target_df[name] = result_columns[name]
        else:
            target_df[name] = np.nan

    target_df.to_csv(target_path, index=False)
    concept_df.to_csv(concept_path, index=False)

    return {
        "semantic_file": str(semantic_path),
        "target_file": str(target_path),
        "concept_file": str(concept_path),
        "target_rows": len(target_df),
        "concept_rows": len(concept_df),
        "auto_fields": contract["auto_fields"],
    }


def _source_field_for_surrogate(pair: dict[str, Any], map_key: str) -> str | None:
    for fk in pair["fk_config"]:
        if fk.get("surrogate_map_key", fk["source_field"]) == map_key:
            return fk["source_field"]
    if pair.get("pk_source_field") == map_key:
        return pair["pk_source_field"]
    return None


def _unique_non_null(values: list[str | None]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for value in values:
        if value is None or value in seen:
            continue
        seen.add(value)
        unique.append(value)
    return unique


def _assert_source_keys(
    semantic_df: pd.DataFrame,
    required_source_keys: list[str],
    semantic_path: Path,
) -> None:
    missing = [field for field in required_source_keys if field not in semantic_df.columns]
    if missing:
        raise SemanticFinalizationError(
            f"Semantic output {semantic_path} is missing required source keys: {missing}"
        )
    empty = [
        field
        for field in required_source_keys
        if semantic_df[field].astype(str).str.strip().eq("").any()
    ]
    if empty:
        raise SemanticFinalizationError(
            f"Semantic output {semantic_path} has blank required source keys: {empty}"
        )


def _build_reference_surrogate_maps(
    *,
    semantic_df: pd.DataFrame,
    fk_config: list[dict[str, Any]],
    benchmark_reference_dir: Path | None,
) -> dict[str, dict[str, int]]:
    surrogate_maps: dict[str, dict[str, int]] = {}
    for fk in fk_config:
        source_fk = fk["source_field"]
        map_key = fk.get("surrogate_map_key", source_fk)
        if map_key in surrogate_maps:
            continue
        reference_series = _reference_series(
            map_key=map_key,
            benchmark_reference_dir=benchmark_reference_dir,
        )
        if reference_series is not None:
            surrogate_maps[map_key] = build_surrogate_map(reference_series)
        elif source_fk in semantic_df.columns:
            surrogate_maps[map_key] = build_surrogate_map(semantic_df[source_fk])
        else:
            surrogate_maps[map_key] = {}
    return surrogate_maps


def _reference_series(
    *,
    map_key: str,
    benchmark_reference_dir: Path | None,
) -> pd.Series | None:
    if benchmark_reference_dir is None:
        return None
    source = _BENCHMARK_FK_SOURCES.get(map_key)
    if source is None:
        return None
    file_name, column_name = source
    path = Path(benchmark_reference_dir) / file_name
    if not path.exists():
        return None
    reference_df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if column_name not in reference_df.columns:
        return None
    return reference_df[column_name]
