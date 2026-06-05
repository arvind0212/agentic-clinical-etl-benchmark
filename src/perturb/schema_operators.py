"""L2 schema/contract perturbation operators."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.perturb.provenance import make_provenance_row
from src.perturb.scenario_artifacts import (
    merge_source_fields,
    rename_source_field,
    split_source_field,
)
from src.utils.helpers import is_null, parse_dt

_KNOWN_SENTINELS = {"NULL", "NA", "N/A", "--", "None", "missing"}


def apply_column_rename(
    tables: dict[str, pd.DataFrame],
    *,
    config: dict,
    schema: dict,
    rng: np.random.Generator,
    provenance: list[dict],
    scenario_id: str,
    seed: int | None = None,
    schema_rows: list[dict[str, Any]] | None = None,
    term_map_df: pd.DataFrame | None = None,
    source_term_rows: list[dict[str, Any]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Rename configured columns within existing tables."""
    del term_map_df, source_term_rows
    mappings = config["mappings"]
    for table_name, rename_map in mappings.items():
        if table_name not in tables:
            continue

        df = tables[table_name]
        actual = {old: new for old, new in rename_map.items() if old in df.columns}
        if not actual:
            continue

        df = df.rename(columns=actual)
        for old_field, new_field in actual.items():
            if schema_rows is not None:
                rename_source_field(
                    schema_rows,
                    table_name=table_name,
                    old_field=old_field,
                    new_field=new_field,
                    notes=f"renamed {old_field} to {new_field}",
                )
            provenance.append(
                make_provenance_row(
                    scenario_id=scenario_id,
                    layer="L2",
                    operator_id="column_rename",
                    source_table=table_name,
                    source_field=new_field,
                    transform_type="column_rename",
                    params={"from": old_field, "to": new_field},
                    cells_affected=int(len(df)),
                    reversible=True,
                    seed=seed,
                )
            )
        tables[table_name] = df
    return tables


def apply_datetime_split(
    tables: dict[str, pd.DataFrame],
    *,
    config: dict,
    schema: dict,
    rng: np.random.Generator,
    provenance: list[dict],
    scenario_id: str,
    seed: int | None = None,
    schema_rows: list[dict[str, Any]] | None = None,
    term_map_df: pd.DataFrame | None = None,
    source_term_rows: list[dict[str, Any]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Split a datetime column into separate date and time columns."""
    del term_map_df, source_term_rows
    mappings = config["mappings"]
    for table_name, field_map in mappings.items():
        if table_name not in tables:
            continue

        df = tables[table_name]
        for source_field, split_cfg in field_map.items():
            if source_field not in df.columns:
                continue

            date_field = split_cfg["date_field"]
            time_field = split_cfg["time_field"]
            rule_id = split_cfg["transform_rule_id"]

            date_values: list[Any] = []
            time_values: list[Any] = []
            cells_affected = 0

            for value in df[source_field]:
                date_part, time_part, changed = _split_datetime_value(value)
                date_values.append(date_part)
                time_values.append(time_part)
                if changed:
                    cells_affected += 1

            insert_at = df.columns.get_loc(source_field)
            df.insert(insert_at, date_field, date_values)
            df.insert(insert_at + 1, time_field, time_values)
            df = df.drop(columns=[source_field])

            if schema_rows is not None:
                split_source_field(
                    schema_rows,
                    table_name=table_name,
                    old_field=source_field,
                    new_fields=[
                        {
                            "source_field": date_field,
                            "transform_rule_id": rule_id,
                            "notes": "date component",
                        },
                        {
                            "source_field": time_field,
                            "transform_rule_id": rule_id,
                            "notes": "time component",
                        },
                    ],
                    notes=f"split {source_field} into {date_field} and {time_field}",
                )

            provenance.append(
                make_provenance_row(
                    scenario_id=scenario_id,
                    layer="L2",
                    operator_id="datetime_split",
                    source_table=table_name,
                    source_field=date_field,
                    transform_type="datetime_split",
                    params={
                        "from": source_field,
                        "to": [date_field, time_field],
                        "transform_rule_id": rule_id,
                    },
                    cells_affected=cells_affected,
                    reversible=True,
                    seed=seed,
                )
            )
            provenance.append(
                make_provenance_row(
                    scenario_id=scenario_id,
                    layer="L2",
                    operator_id="datetime_split",
                    source_table=table_name,
                    source_field=time_field,
                    transform_type="datetime_split",
                    params={
                        "from": source_field,
                        "to": [date_field, time_field],
                        "transform_rule_id": rule_id,
                    },
                    cells_affected=cells_affected,
                    reversible=True,
                    seed=seed,
                )
            )
        tables[table_name] = df
    return tables


def apply_text_field_merge(
    tables: dict[str, pd.DataFrame],
    *,
    config: dict,
    schema: dict,
    rng: np.random.Generator,
    provenance: list[dict],
    scenario_id: str,
    seed: int | None = None,
    schema_rows: list[dict[str, Any]] | None = None,
    term_map_df: pd.DataFrame | None = None,
    source_term_rows: list[dict[str, Any]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Merge multiple fields into one free-text field."""
    del term_map_df, source_term_rows
    merges = config["merges"]
    for table_name, merge_specs in merges.items():
        if table_name not in tables:
            continue

        df = tables[table_name]
        for merge_cfg in merge_specs:
            input_fields = [field for field in merge_cfg["input_fields"] if field in df.columns]
            if not input_fields:
                continue

            output_field = merge_cfg["output_field"]
            merge_format = merge_cfg.get("format", "joined_text")
            separator = merge_cfg.get("separator", " ")

            merged_values: list[Any] = []
            cells_affected = 0
            for _, row in df[input_fields].iterrows():
                merged = _merge_row_values(
                    row.to_dict(),
                    input_fields=input_fields,
                    merge_format=merge_format,
                    separator=separator,
                )
                merged_values.append(merged)
                if not _is_source_missing(merged):
                    cells_affected += 1

            insert_at = min(df.columns.get_loc(field) for field in input_fields)
            df.insert(insert_at, output_field, merged_values)
            df = df.drop(columns=input_fields)

            if schema_rows is not None:
                merge_source_fields(
                    schema_rows,
                    table_name=table_name,
                    input_fields=input_fields,
                    output_field=output_field,
                    transform_rule_ids=merge_cfg.get("transform_rule_ids", {}),
                    notes=f"merged {input_fields} into {output_field}",
                )

            provenance.append(
                make_provenance_row(
                    scenario_id=scenario_id,
                    layer="L2",
                    operator_id="text_field_merge",
                    source_table=table_name,
                    source_field=output_field,
                    transform_type="text_field_merge",
                    params={
                        "input_fields": input_fields,
                        "output_field": output_field,
                        "format": merge_format,
                    },
                    cells_affected=cells_affected,
                    reversible=True,
                    seed=seed,
                )
            )
        tables[table_name] = df
    return tables


def apply_column_reorder(
    tables: dict[str, pd.DataFrame],
    *,
    config: dict,
    schema: dict,
    rng: np.random.Generator,
    provenance: list[dict],
    scenario_id: str,
    seed: int | None = None,
    schema_rows: list[dict[str, Any]] | None = None,
    term_map_df: pd.DataFrame | None = None,
    source_term_rows: list[dict[str, Any]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Apply a stable, configured column order to each table."""
    del term_map_df, source_term_rows
    column_orders = config["column_orders"]
    for table_name, ordered_columns in column_orders.items():
        if table_name not in tables:
            continue
        df = tables[table_name]
        existing = [col for col in ordered_columns if col in df.columns]
        extras = [col for col in df.columns if col not in existing]
        df = df[existing + extras]
        provenance.append(
            make_provenance_row(
                scenario_id=scenario_id,
                layer="L2",
                operator_id="column_reorder",
                source_table=table_name,
                source_field="*",
                transform_type="column_reorder",
                params={"column_order": existing + extras},
                cells_affected=int(len(df)),
                reversible=True,
                seed=seed,
            )
        )
        tables[table_name] = df
    return tables


def _split_datetime_value(value: Any) -> tuple[Any, Any, bool]:
    if is_null(value):
        return pd.NA, pd.NA, False
    parsed = parse_dt(value)
    if parsed is not None:
        return parsed.strftime("%Y-%m-%d"), parsed.strftime("%H:%M:%S"), True
    if isinstance(value, str) and value.strip():
        raw = value.strip()
        return raw, raw, True
    return pd.NA, pd.NA, False


def _merge_row_values(
    row: dict[str, Any],
    *,
    input_fields: list[str],
    merge_format: str,
    separator: str,
) -> Any:
    if merge_format == "reference_range":
        low = row.get(input_fields[0]) if len(input_fields) > 0 else pd.NA
        high = row.get(input_fields[1]) if len(input_fields) > 1 else pd.NA
        return _merge_reference_range(low, high)

    parts = [row.get(field) for field in input_fields]
    return _merge_parts(parts, separator=separator)


def _merge_reference_range(low: Any, high: Any) -> Any:
    low_missing = _is_source_missing(low)
    high_missing = _is_source_missing(high)
    if low_missing and high_missing:
        if _same_raw_value(low, high):
            return _stringify(low)
        return pd.NA

    low_text = _stringify(low) if not low_missing else ""
    high_text = _stringify(high) if not high_missing else ""
    if low_text and high_text:
        return f"{low_text} - {high_text}"
    if low_text:
        return f">= {low_text}"
    if high_text:
        return f"<= {high_text}"
    return pd.NA


def _merge_parts(parts: list[Any], *, separator: str) -> Any:
    rendered = [_stringify(part) for part in parts if not _is_source_missing(part)]
    if not rendered:
        return pd.NA
    return separator.join(rendered)


def _is_source_missing(value: Any) -> bool:
    if is_null(value):
        return True
    if isinstance(value, str) and value.strip() in _KNOWN_SENTINELS:
        return True
    return False


def _stringify(value: Any) -> str:
    if is_null(value):
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value)


def _same_raw_value(left: Any, right: Any) -> bool:
    if is_null(left) and is_null(right):
        return False
    return _stringify(left) == _stringify(right)
