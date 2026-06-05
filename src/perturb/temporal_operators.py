"""L5 temporal perturbation operators."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.perturb.provenance import make_provenance_row
from src.perturb.scenario_artifacts import (
    append_scenario_transform_row,
    source_table_name,
)
from src.utils.helpers import is_null

_KNOWN_SENTINELS = {"NULL", "NA", "N/A", "--", "None", "missing"}


def apply_secondary_timestamp_offset(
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
    scenario_transform_rows: list[dict[str, Any]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Shift configured secondary timestamps while preserving table invariants."""
    del schema, rng, schema_rows, term_map_df, source_term_rows

    for policy in config.get("table_policies") or []:
        table_name = str(policy.get("table_name", ""))
        if table_name not in tables:
            continue

        df = tables[table_name]
        required_columns = {
            policy.get("record_id_field"),
            policy.get("primary_date_field"),
            policy.get("primary_time_field"),
            policy.get("secondary_date_field"),
            policy.get("secondary_time_field"),
        }
        if any(not column or column not in df.columns for column in required_columns):
            continue

        offset_minutes = int(policy.get("offset_minutes", 0))
        date_cells = 0
        time_cells = 0
        rows_affected = 0

        for idx in _eligible_indices(df, policy=policy):
            primary_dt = _combine_datetime(
                df.at[idx, policy["primary_date_field"]],
                df.at[idx, policy["primary_time_field"]],
            )
            secondary_dt = _combine_datetime(
                df.at[idx, policy["secondary_date_field"]],
                df.at[idx, policy["secondary_time_field"]],
            )
            if primary_dt is None or secondary_dt is None:
                continue

            shifted_dt = secondary_dt + pd.Timedelta(minutes=offset_minutes)
            if not _preserves_invariant(
                primary_dt=primary_dt,
                secondary_dt=shifted_dt,
                relation=str(policy.get("invariant_relation", "")),
            ):
                continue

            shifted_date = shifted_dt.strftime("%Y-%m-%d")
            shifted_time = shifted_dt.strftime("%H:%M:%S")
            row_changed = False

            if str(df.at[idx, policy["secondary_date_field"]]) != shifted_date:
                df.at[idx, policy["secondary_date_field"]] = shifted_date
                date_cells += 1
                row_changed = True
            if str(df.at[idx, policy["secondary_time_field"]]) != shifted_time:
                df.at[idx, policy["secondary_time_field"]] = shifted_time
                time_cells += 1
                row_changed = True

            if row_changed:
                rows_affected += 1

        if rows_affected == 0:
            tables[table_name] = df
            continue

        source_table = str(policy.get("source_table") or source_table_name(table_name))
        params = _temporal_params(
            policy,
            operator_id="secondary_timestamp_offset",
            rows_affected=rows_affected,
            extra={"offset_minutes": offset_minutes},
        )
        if scenario_transform_rows is not None:
            append_scenario_transform_row(
                scenario_transform_rows,
                scenario_id=scenario_id,
                rule_id=str(policy["rule_id"]),
                description=str(policy["description"]),
                expression=str(policy["expression"]),
                params=params,
            )
        if date_cells > 0:
            provenance.append(
                make_provenance_row(
                    scenario_id=scenario_id,
                    layer="L5",
                    operator_id="secondary_timestamp_offset",
                    source_table=source_table,
                    source_field=str(policy["secondary_date_field"]),
                    transform_type="secondary_timestamp_offset",
                    params=params,
                    cells_affected=date_cells,
                    reversible=True,
                    seed=seed,
                    notes="Recoverable temporal drift on a secondary timestamp.",
                )
            )
        if time_cells > 0:
            provenance.append(
                make_provenance_row(
                    scenario_id=scenario_id,
                    layer="L5",
                    operator_id="secondary_timestamp_offset",
                    source_table=source_table,
                    source_field=str(policy["secondary_time_field"]),
                    transform_type="secondary_timestamp_offset",
                    params=params,
                    cells_affected=time_cells,
                    reversible=True,
                    seed=seed,
                    notes="Recoverable temporal drift on a secondary timestamp.",
                )
            )
        tables[table_name] = df

    return tables


def apply_secondary_time_redaction(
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
    scenario_transform_rows: list[dict[str, Any]] | None = None,
    table_null_sentinels: dict[str, Any] | None = None,
) -> dict[str, pd.DataFrame]:
    """Redact configured secondary time fields while keeping dates intact."""
    del schema, rng, schema_rows, term_map_df, source_term_rows

    for policy in config.get("table_policies") or []:
        table_name = str(policy.get("table_name", ""))
        if table_name not in tables:
            continue

        df = tables[table_name]
        required_columns = {
            policy.get("record_id_field"),
            policy.get("primary_date_field"),
            policy.get("primary_time_field"),
            policy.get("secondary_date_field"),
            policy.get("secondary_time_field"),
        }
        if any(not column or column not in df.columns for column in required_columns):
            continue

        redaction_value = _resolve_redaction_value(
            table_name=table_name,
            df=df,
            policy=policy,
            table_null_sentinels=table_null_sentinels,
        )
        cells_affected = 0
        rows_affected = 0

        for idx in _eligible_indices(df, policy=policy):
            current_value = df.at[idx, policy["secondary_time_field"]]
            if _same_redaction_value(current_value, redaction_value):
                continue
            df.at[idx, policy["secondary_time_field"]] = redaction_value
            cells_affected += 1
            rows_affected += 1

        if rows_affected == 0:
            tables[table_name] = df
            continue

        source_table = str(policy.get("source_table") or source_table_name(table_name))
        params = _temporal_params(
            policy,
            operator_id="secondary_time_redaction",
            rows_affected=rows_affected,
            extra={
                "redaction_value": ""
                if is_null(redaction_value)
                else str(redaction_value),
            },
        )
        if scenario_transform_rows is not None:
            append_scenario_transform_row(
                scenario_transform_rows,
                scenario_id=scenario_id,
                rule_id=str(policy["rule_id"]),
                description=str(policy["description"]),
                expression=str(policy["expression"]),
                params=params,
            )
        provenance.append(
            make_provenance_row(
                scenario_id=scenario_id,
                layer="L5",
                operator_id="secondary_time_redaction",
                source_table=source_table,
                source_field=str(policy["secondary_time_field"]),
                transform_type="secondary_time_redaction",
                params=params,
                cells_affected=cells_affected,
                reversible=True,
                seed=seed,
                notes="Recoverable secondary time redaction with protected truth path unchanged.",
            )
        )
        tables[table_name] = df

    return tables


def build_l5_manifest_summary(
    *,
    before_tables: dict[str, pd.DataFrame],
    after_tables: dict[str, pd.DataFrame],
    layer_config: dict,
    scenario_transform_map: pd.DataFrame,
) -> dict[str, object]:
    """Build row-level L5 manifest summaries from changed rows and transform rules."""
    l5_rule_ids = {
        str(policy["rule_id"])
        for operator_cfg in layer_config.get("operators") or []
        for policy in operator_cfg.get("table_policies") or []
        if policy.get("rule_id")
    }
    transform_subset = _filter_transform_rows(scenario_transform_map, rule_ids=l5_rule_ids)

    return {
        "temporal_rule_ids": (
            sorted(transform_subset["rule_id"].astype(str).tolist())
            if not transform_subset.empty
            else []
        ),
        "l5_measurement_rows": _count_changed_rows(
            before_tables,
            after_tables,
            table_name="canonical_lab_result",
            id_field="lab_result_id",
            fields=["result_date", "result_time"],
        ),
        "l5_drug_exposure_rows": _count_changed_rows(
            before_tables,
            after_tables,
            table_name="canonical_med_order",
            id_field="med_order_id",
            fields=["order_date", "order_time"],
        ),
        "l5_secondary_offset_rows": _sum_rows_affected(
            transform_subset,
            operator_id="secondary_timestamp_offset",
        ),
        "l5_secondary_time_redaction_rows": _sum_rows_affected(
            transform_subset,
            operator_id="secondary_time_redaction",
        ),
    }


def _eligible_indices(df: pd.DataFrame, *, policy: dict[str, Any]) -> list[Any]:
    secondary_date_field = str(policy["secondary_date_field"])
    secondary_time_field = str(policy["secondary_time_field"])
    primary_date_field = str(policy["primary_date_field"])
    primary_time_field = str(policy["primary_time_field"])
    record_id_field = str(policy["record_id_field"])

    eligible = []
    for idx in df.index:
        if _is_missing_value(df.at[idx, secondary_date_field]):
            continue
        if _is_missing_value(df.at[idx, secondary_time_field]):
            continue
        if _is_missing_value(df.at[idx, primary_date_field]):
            continue
        if _is_missing_value(df.at[idx, primary_time_field]):
            continue
        eligible.append(idx)

    ordered = (
        df.loc[eligible, [record_id_field]]
        .assign(_idx=eligible)
        .sort_values(by=[record_id_field], kind="mergesort")
    )
    return ordered["_idx"].tolist()


def _combine_datetime(date_value: Any, time_value: Any) -> pd.Timestamp | None:
    if _is_missing_value(date_value) or _is_missing_value(time_value):
        return None
    combined = f"{str(date_value).strip()} {str(time_value).strip()}"
    parsed = pd.to_datetime(combined, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed


def _preserves_invariant(
    *,
    primary_dt: pd.Timestamp,
    secondary_dt: pd.Timestamp,
    relation: str,
) -> bool:
    if relation == "secondary_on_or_after_primary":
        return bool(secondary_dt >= primary_dt)
    if relation == "secondary_on_or_before_primary":
        return bool(secondary_dt <= primary_dt)
    return True


def _infer_table_sentinel(df: pd.DataFrame) -> Any:
    for column in df.columns:
        for value in df[column].tolist():
            if isinstance(value, str) and value.strip() in _KNOWN_SENTINELS:
                return value.strip()
    return pd.NA


def _resolve_redaction_value(
    *,
    table_name: str,
    df: pd.DataFrame,
    policy: dict[str, Any],
    table_null_sentinels: dict[str, Any] | None,
) -> Any:
    if table_null_sentinels and table_name in table_null_sentinels:
        return table_null_sentinels[table_name]
    if str(policy.get("null_policy", "")) == "reuse_existing_table_sentinel_or_na":
        return _infer_table_sentinel(df)
    return pd.NA


def _same_redaction_value(current_value: Any, redaction_value: Any) -> bool:
    if is_null(current_value) and is_null(redaction_value):
        return True
    if isinstance(current_value, str) and isinstance(redaction_value, str):
        return current_value.strip() == redaction_value.strip()
    return False


def _is_missing_value(value: Any) -> bool:
    if is_null(value):
        return True
    if isinstance(value, str) and value.strip() in _KNOWN_SENTINELS:
        return True
    return False


def _temporal_params(
    policy: dict[str, Any],
    *,
    operator_id: str,
    rows_affected: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    params = {
        "operator_id": operator_id,
        "source_table": str(policy.get("source_table") or source_table_name(str(policy["table_name"]))),
        "source_record_id_field": str(policy["record_id_field"]),
        "primary_fields": [
            str(policy["primary_date_field"]),
            str(policy["primary_time_field"]),
        ],
        "secondary_fields": [
            str(policy["secondary_date_field"]),
            str(policy["secondary_time_field"]),
        ],
        "eligibility_policy": str(policy["eligibility_policy"]),
        "null_policy": str(policy["null_policy"]),
        "preserved_invariant": str(policy["preserved_invariant"]),
        "truth_impact": "none",
        "rows_affected": int(rows_affected),
    }
    if extra:
        params.update(extra)
    return params


def _filter_transform_rows(
    scenario_transform_map: pd.DataFrame,
    *,
    rule_ids: set[str],
) -> pd.DataFrame:
    if scenario_transform_map.empty or not rule_ids:
        return pd.DataFrame(columns=scenario_transform_map.columns)
    return scenario_transform_map[scenario_transform_map["rule_id"].isin(rule_ids)].copy()


def _count_changed_rows(
    before_tables: dict[str, pd.DataFrame],
    after_tables: dict[str, pd.DataFrame],
    *,
    table_name: str,
    id_field: str,
    fields: list[str],
) -> int:
    if table_name not in before_tables or table_name not in after_tables:
        return 0
    before = before_tables[table_name]
    after = after_tables[table_name]
    if id_field not in before.columns or id_field not in after.columns:
        return 0
    if any(field not in before.columns or field not in after.columns for field in fields):
        return 0

    before_subset = before[[id_field, *fields]].copy().set_index(id_field)
    after_subset = after[[id_field, *fields]].copy().set_index(id_field)
    joined = before_subset.join(after_subset, how="inner", lsuffix="_before", rsuffix="_after")
    changed = pd.Series(False, index=joined.index)
    for field in fields:
        before_field = joined[f"{field}_before"]
        after_field = joined[f"{field}_after"]
        changed = changed | (before_field.fillna("") != after_field.fillna(""))
    return int(changed.sum())


def _sum_rows_affected(transform_subset: pd.DataFrame, *, operator_id: str) -> int:
    if transform_subset.empty:
        return 0

    total = 0
    for params_json in transform_subset["params_json"].tolist():
        params = json.loads(params_json)
        if str(params.get("operator_id", "")) != operator_id:
            continue
        total += int(params.get("rows_affected", 0))
    return total
