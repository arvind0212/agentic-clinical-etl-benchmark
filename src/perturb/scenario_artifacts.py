"""Helpers for scenario-level source artifacts in the perturbation pipeline."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd


def source_table_name(canonical_table: str) -> str:
    """Convert an internal canonical table name to an emitted source-table name."""
    return canonical_table.removeprefix("canonical_")


def init_source_schema_rows(schema: dict) -> list[dict[str, Any]]:
    """Initialize identity mappings from canonical fields to source fields."""
    rows: list[dict[str, Any]] = []
    for canonical_table, table_cfg in (schema.get("tables") or {}).items():
        for field_cfg in table_cfg.get("fields") or []:
            field_name = field_cfg.get("name")
            if not field_name:
                continue
            rows.append(
                {
                    "source_table": source_table_name(canonical_table),
                    "source_field": field_name,
                    "canonical_table": canonical_table,
                    "canonical_field": field_name,
                    "transform_rule_id": "",
                    "relationship_type": "identity",
                    "attainable": True,
                    "notes": "",
                }
            )
    return rows


def init_source_term_rows() -> list[dict[str, Any]]:
    """Initialize an empty terminology artifact row collection."""
    return []


def init_scenario_transform_rows() -> list[dict[str, Any]]:
    """Initialize an empty scenario transform artifact row collection."""
    return []


def init_scenario_attainability_rows() -> list[dict[str, Any]]:
    """Initialize an empty scenario attainability artifact row collection."""
    return []


def append_source_term_row(
    rows: list[dict[str, Any]],
    *,
    scenario_id: str,
    source_table: str,
    source_field: str,
    source_value_type: str,
    source_value: str,
    source_code_system: str,
    canonical_table: str,
    canonical_code_field: str,
    canonical_local_code: str,
    canonical_display_name: str,
    standard_code: str,
    standard_system: str,
    item_type: str,
    relationship_type: str,
    reversible: bool,
    classification_hint: str = "",
    accepted_alternate_codes: str = "",
    notes: str = "",
) -> None:
    """Append one reversible source-side terminology mapping row."""
    rows.append(
        {
            "scenario_id": scenario_id,
            "source_table": source_table,
            "source_field": source_field,
            "source_value_type": source_value_type,
            "source_value": source_value,
            "source_code_system": source_code_system,
            "canonical_table": canonical_table,
            "canonical_code_field": canonical_code_field,
            "canonical_local_code": canonical_local_code,
            "canonical_display_name": canonical_display_name,
            "standard_code": standard_code,
            "standard_system": standard_system,
            "item_type": item_type,
            "relationship_type": relationship_type,
            "reversible": reversible,
            "classification_hint": classification_hint,
            "accepted_alternate_codes": accepted_alternate_codes,
            "notes": notes,
        }
    )


def append_scenario_transform_row(
    rows: list[dict[str, Any]],
    *,
    scenario_id: str,
    rule_id: str,
    description: str,
    expression: str,
    params: dict[str, Any],
) -> None:
    """Append one scenario-scoped reversible transform rule row."""
    rows.append(
        {
            "scenario_id": scenario_id,
            "rule_id": rule_id,
            "description": description,
            "expression": expression,
            "params_json": json.dumps(params, ensure_ascii=False, sort_keys=True),
        }
    )


def append_scenario_attainability_row(
    rows: list[dict[str, Any]],
    *,
    scenario_id: str,
    layer: str,
    source_table: str,
    source_record_id_field: str,
    source_record_id: str,
    source_code_field: str,
    source_code_value: str,
    standard_code: str,
    standard_system: str,
    rule_id: str,
    attainable: bool,
    reason_code: str,
    notes: str = "",
) -> None:
    """Append one scenario-scoped attainability decision row."""
    rows.append(
        {
            "scenario_id": scenario_id,
            "layer": layer,
            "source_table": source_table,
            "source_record_id_field": source_record_id_field,
            "source_record_id": source_record_id,
            "source_code_field": source_code_field,
            "source_code_value": source_code_value,
            "standard_code": standard_code,
            "standard_system": standard_system,
            "rule_id": rule_id,
            "attainable": attainable,
            "reason_code": reason_code,
            "notes": notes,
        }
    )


def rename_source_field(
    rows: list[dict[str, Any]],
    *,
    table_name: str,
    old_field: str,
    new_field: str,
    notes: str = "",
) -> None:
    """Rename one source field in-place in the source schema map rows."""
    source_table = source_table_name(table_name)
    for row in rows:
        if row["source_table"] != source_table or row["source_field"] != old_field:
            continue
        row["source_field"] = new_field
        row["relationship_type"] = "rename"
        row["notes"] = _merge_notes(row.get("notes", ""), notes)


def split_source_field(
    rows: list[dict[str, Any]],
    *,
    table_name: str,
    old_field: str,
    new_fields: list[dict[str, str]],
    notes: str = "",
) -> None:
    """Replace one field mapping with multiple source-field mappings."""
    source_table = source_table_name(table_name)
    matching = [
        row
        for row in rows
        if row["source_table"] == source_table and row["source_field"] == old_field
    ]
    rows[:] = [
        row
        for row in rows
        if not (row["source_table"] == source_table and row["source_field"] == old_field)
    ]

    for row in matching:
        for new_field in new_fields:
            rows.append(
                {
                    "source_table": source_table,
                    "source_field": new_field["source_field"],
                    "canonical_table": row["canonical_table"],
                    "canonical_field": row["canonical_field"],
                    "transform_rule_id": new_field.get("transform_rule_id", ""),
                    "relationship_type": "split",
                    "attainable": row.get("attainable", True),
                    "notes": _merge_notes(notes, new_field.get("notes", "")),
                }
            )


def merge_source_fields(
    rows: list[dict[str, Any]],
    *,
    table_name: str,
    input_fields: list[str],
    output_field: str,
    transform_rule_ids: dict[str, str],
    notes: str = "",
) -> None:
    """Replace multiple source-field mappings with one merged field mapping."""
    source_table = source_table_name(table_name)
    matching = [
        row
        for row in rows
        if row["source_table"] == source_table and row["source_field"] in input_fields
    ]
    rows[:] = [
        row
        for row in rows
        if not (row["source_table"] == source_table and row["source_field"] in input_fields)
    ]

    for row in matching:
        transform_rule_id = transform_rule_ids.get(
            row["canonical_field"],
            transform_rule_ids.get(row["source_field"], ""),
        )
        rows.append(
            {
                "source_table": source_table,
                "source_field": output_field,
                "canonical_table": row["canonical_table"],
                "canonical_field": row["canonical_field"],
                "transform_rule_id": transform_rule_id,
                "relationship_type": "merge",
                "attainable": row.get("attainable", True),
                "notes": _merge_notes(row.get("notes", ""), notes),
            }
        )


def source_schema_map_to_dataframe(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert source schema rows to a stable, sorted DataFrame."""
    columns = [
        "source_table",
        "source_field",
        "canonical_table",
        "canonical_field",
        "transform_rule_id",
        "relationship_type",
        "attainable",
        "notes",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame(rows)
    return df[columns].sort_values(
        by=[
            "source_table",
            "source_field",
            "canonical_table",
            "canonical_field",
            "transform_rule_id",
        ],
        kind="mergesort",
    ).reset_index(drop=True)


def source_term_map_to_dataframe(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert source terminology rows to a stable, sorted DataFrame."""
    columns = [
        "scenario_id",
        "source_table",
        "source_field",
        "source_value_type",
        "source_value",
        "source_code_system",
        "canonical_table",
        "canonical_code_field",
        "canonical_local_code",
        "canonical_display_name",
        "standard_code",
        "standard_system",
        "item_type",
        "relationship_type",
        "reversible",
        "classification_hint",
        "accepted_alternate_codes",
        "notes",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame(rows)
    return df[columns].sort_values(
        by=[
            "source_table",
            "source_field",
            "canonical_local_code",
            "source_value",
            "relationship_type",
        ],
        kind="mergesort",
    ).reset_index(drop=True)


def scenario_transform_map_to_dataframe(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert scenario transform rows to a stable, deduplicated DataFrame."""
    columns = [
        "scenario_id",
        "rule_id",
        "description",
        "expression",
        "params_json",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["scenario_id", "rule_id"], keep="first")
    return df[columns].sort_values(
        by=["scenario_id", "rule_id"],
        kind="mergesort",
    ).reset_index(drop=True)


def scenario_attainability_map_to_dataframe(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert scenario attainability rows to a stable, deduplicated DataFrame."""
    columns = [
        "scenario_id",
        "layer",
        "source_table",
        "source_record_id_field",
        "source_record_id",
        "source_code_field",
        "source_code_value",
        "standard_code",
        "standard_system",
        "rule_id",
        "attainable",
        "reason_code",
        "notes",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(
        subset=[
            "scenario_id",
            "layer",
            "source_table",
            "source_record_id_field",
            "source_record_id",
        ],
        keep="first",
    )
    return df[columns].sort_values(
        by=[
            "scenario_id",
            "layer",
            "source_table",
            "source_record_id",
        ],
        kind="mergesort",
    ).reset_index(drop=True)


def build_scenario_manifest(
    *,
    run_id: str,
    scenario_id: str,
    layer_ids: list[str],
    recipe: dict,
    tables: dict[str, pd.DataFrame],
    canonical_input_tables: list[str],
    seed: int,
    notes: str,
    track: str = "ad_hoc",
    term_map_rows: int | None = None,
    extra_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a scenario manifest for one noisy dataset output."""
    operator_ids: list[str] = []
    for layer_id in layer_ids:
        layer_cfg = recipe["layers"][layer_id]
        operator_ids.extend(op["id"] for op in layer_cfg.get("operators", []))

    source_tables = []
    for table_name, df in tables.items():
        source_tables.append(
            {
                "table": source_table_name(table_name),
                "columns": list(df.columns),
                "row_count": int(len(df)),
            }
        )

    manifest = {
        "run_id": run_id,
        "scenario_id": scenario_id,
        "track": track,
        "seed": seed,
        "layers_applied": layer_ids,
        "operator_ids": operator_ids,
        "source_tables": source_tables,
        "canonical_input_tables": canonical_input_tables,
        "notes": notes,
    }
    if term_map_rows is not None:
        manifest["term_map_rows"] = int(term_map_rows)
    if extra_summary:
        manifest.update(extra_summary)
    return manifest


def _merge_notes(*parts: str) -> str:
    cleaned = [part.strip() for part in parts if part and part.strip()]
    return " | ".join(cleaned)
