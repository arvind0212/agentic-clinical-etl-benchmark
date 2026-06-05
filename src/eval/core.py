from __future__ import annotations

import json
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.eval.scoring_exceptions import (
    ScoringException,
    apply_exception_rule,
    group_exceptions_by_field,
)
from src.utils.config import resolve_from_root

_INVALID = object()


@dataclass(frozen=True)
class FieldSpec:
    name: str
    comparison_mode: str
    status: str


@dataclass(frozen=True)
class AppliedException:
    rule_id: str
    accepted_value: str
    rationale: str


def load_target_table_schema(
    target_table: str,
    target_schema_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    schema_path = resolve_from_root(target_schema_path or "configs/generator/target_schemas.yaml")
    with schema_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    try:
        return config["omop"]["tables"][target_table]["fields"]
    except KeyError as exc:
        raise ValueError(f"Unknown OMOP target table in target_schemas.yaml: {target_table}") from exc


def score_table(
    *,
    table: str,
    pk_field: str,
    agent_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    canonical_df: pd.DataFrame | None,
    schema_fields: list[dict[str, Any]],
    field_specs: list[FieldSpec],
    fk_reference_values: dict[str, set[int]],
    scoring_exceptions: list[ScoringException],
) -> dict[str, Any]:
    field_spec_map = {spec.name: spec for spec in field_specs}
    schema_field_names = [field["name"] for field in schema_fields]
    required_columns = [field["name"] for field in schema_fields if field.get("required")]

    agent_frame = _prepare_frame(agent_df, schema_field_names, pk_field)
    truth_frame = _prepare_frame(truth_df, schema_field_names, pk_field)
    canonical_frame = _prepare_canonical_frame(canonical_df, pk_field) if canonical_df is not None else None

    agent_index = _dedupe_by_pk(agent_frame, pk_field)
    truth_index = _dedupe_by_pk(truth_frame, pk_field)
    canonical_index = _dedupe_by_pk(canonical_frame, pk_field) if canonical_frame is not None else {}

    shared_pks = sorted(set(truth_index) & set(agent_index))
    missing_pks = sorted(set(truth_index) - set(agent_index))
    unexpected_pks = sorted(set(agent_index) - set(truth_index))

    field_diffs: list[dict[str, Any]] = []
    exceptions_applied: list[dict[str, Any]] = []

    field_metrics: dict[str, dict[str, Any]] = {
        spec.name: {
            "comparison_mode": spec.comparison_mode,
            "status": spec.status,
            "eligible_rows": 0,
            "exact_matches": 0,
            "exception_matches": 0,
            "mismatches": 0,
        }
        for spec in field_specs
    }

    exceptions_by_field = group_exceptions_by_field(scoring_exceptions)
    field_order = [spec.name for spec in field_specs]

    for pk in shared_pks:
        agent_row = agent_index[pk]
        truth_row = truth_index[pk]
        canonical_row = canonical_index.get(pk)

        for spec in field_specs:
            field = spec.name
            metrics = field_metrics[field]
            metrics["eligible_rows"] += 1

            truth_value = truth_row.get(field)
            agent_value = agent_row.get(field)
            exact_match = _compare_values(
                comparison_mode=spec.comparison_mode,
                truth_value=truth_value,
                agent_value=agent_value,
                fk_reference_values=fk_reference_values.get(field),
            )

            outcome = "exact_match" if exact_match else "mismatch"
            exception_rule_id: str | None = None

            if not exact_match:
                exception_hit = _apply_exception_rules(
                    rules=exceptions_by_field.get(field, []),
                    agent_value=agent_value,
                    canonical_row=canonical_row,
                )
                if exception_hit is not None:
                    outcome = "exception_match"
                    exception_rule_id = exception_hit.rule_id
                    metrics["exception_matches"] += 1
                    exceptions_applied.append(
                        {
                            "pk": pk,
                            "field": field,
                            "rule_id": exception_hit.rule_id,
                            "truth_value": _value_for_artifact(truth_value),
                            "agent_value": _value_for_artifact(agent_value),
                            "accepted_value": exception_hit.accepted_value,
                            "rationale": exception_hit.rationale,
                        }
                    )
                else:
                    metrics["mismatches"] += 1
            else:
                metrics["exact_matches"] += 1

            field_diffs.append(
                {
                    "pk": pk,
                    "field": field,
                    "comparison_mode": spec.comparison_mode,
                    "status": spec.status,
                    "truth_value": _value_for_artifact(truth_value),
                    "agent_value": _value_for_artifact(agent_value),
                    "outcome": outcome,
                    "exception_rule_id": exception_rule_id,
                }
            )

    pk_spec = field_spec_map[pk_field]
    for pk in missing_pks:
        field_diffs.append(
            {
                "pk": pk,
                "field": pk_field,
                "comparison_mode": pk_spec.comparison_mode,
                "status": pk_spec.status,
                "truth_value": pk,
                "agent_value": None,
                "outcome": "missing_truth_row",
                "exception_rule_id": None,
            }
        )

    for pk in unexpected_pks:
        field_diffs.append(
            {
                "pk": pk,
                "field": pk_field,
                "comparison_mode": pk_spec.comparison_mode,
                "status": pk_spec.status,
                "truth_value": None,
                "agent_value": pk,
                "outcome": "unexpected_row",
                "exception_rule_id": None,
            }
        )

    total_scored_eligible = sum(
        metrics["eligible_rows"]
        for metrics in field_metrics.values()
        if metrics["status"] == "scored"
    )
    total_exact_matches = sum(
        metrics["exact_matches"]
        for metrics in field_metrics.values()
        if metrics["status"] == "scored"
    )
    total_exception_matches = sum(
        metrics["exception_matches"]
        for metrics in field_metrics.values()
        if metrics["status"] == "scored"
    )

    for metrics in field_metrics.values():
        eligible_rows = metrics["eligible_rows"]
        if eligible_rows == 0:
            metrics["exact_match_rate"] = 0.0
            metrics["accepted_match_rate"] = 0.0
        else:
            metrics["exact_match_rate"] = metrics["exact_matches"] / eligible_rows
            metrics["accepted_match_rate"] = (
                metrics["exact_matches"] + metrics["exception_matches"]
            ) / eligible_rows

    metrics = {
        "target_table": table,
        "primary_key_field": pk_field,
        "row_count_expected": len(truth_df),
        "row_count_actual": len(agent_df),
        "row_count_match": len(agent_df) == len(truth_df),
        "missing_required_columns": [column for column in required_columns if column not in agent_df.columns],
        "duplicate_pk_count": _count_duplicate_pks(agent_frame[pk_field]),
        "missing_pk_count": len(missing_pks),
        "unexpected_pk_count": len(unexpected_pks),
        "fk_invalid_counts": {
            field: _count_invalid_foreign_keys(agent_frame[field], valid_values)
            for field, valid_values in fk_reference_values.items()
        },
        "scored_field_count": sum(1 for spec in field_specs if spec.status == "scored"),
        "review_only_field_count": sum(1 for spec in field_specs if spec.status == "review_only"),
        "eligible_comparisons": total_scored_eligible,
        "exact_matches": total_exact_matches,
        "exception_matches": total_exception_matches,
        "mismatches": total_scored_eligible - total_exact_matches - total_exception_matches,
        "exact_match_rate": (
            0.0 if total_scored_eligible == 0 else total_exact_matches / total_scored_eligible
        ),
        "accepted_match_rate": (
            0.0
            if total_scored_eligible == 0
            else (total_exact_matches + total_exception_matches) / total_scored_eligible
        ),
        "fields": field_metrics,
    }

    field_diffs_df = pd.DataFrame(
        field_diffs,
        columns=[
            "pk",
            "field",
            "comparison_mode",
            "status",
            "truth_value",
            "agent_value",
            "outcome",
            "exception_rule_id",
        ],
    )
    if not field_diffs_df.empty:
        field_diffs_df["field"] = pd.Categorical(
            field_diffs_df["field"],
            categories=field_order,
            ordered=True,
        )
        field_diffs_df = field_diffs_df.sort_values(["pk", "field"], kind="stable").reset_index(drop=True)
        field_diffs_df["field"] = field_diffs_df["field"].astype(str)

    exceptions_df = pd.DataFrame(
        exceptions_applied,
        columns=[
            "pk",
            "field",
            "rule_id",
            "truth_value",
            "agent_value",
            "accepted_value",
            "rationale",
        ],
    )
    if not exceptions_df.empty:
        exceptions_df = exceptions_df.sort_values(["pk", "field", "rule_id"], kind="stable").reset_index(drop=True)

    return {
        "metrics": metrics,
        "field_diffs": field_diffs_df,
        "exceptions_applied": exceptions_df,
    }


def write_score_artifacts(result: dict[str, Any], output_dir: str | Path) -> None:
    artifact_dir = Path(output_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = artifact_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(result["metrics"], handle, indent=2)
        handle.write("\n")

    result["field_diffs"].to_csv(artifact_dir / "field_diffs.csv", index=False)
    result["exceptions_applied"].to_csv(artifact_dir / "exceptions_applied.csv", index=False)


def _prepare_frame(df: pd.DataFrame, expected_columns: list[str], pk_field: str) -> pd.DataFrame:
    prepared = df.copy()
    for column in expected_columns:
        if column not in prepared.columns:
            prepared[column] = pd.NA
    if pk_field not in prepared.columns:
        prepared[pk_field] = pd.NA
    return prepared[expected_columns].reset_index(drop=True)


def _prepare_canonical_frame(df: pd.DataFrame, pk_field: str) -> pd.DataFrame:
    prepared = df.copy()
    if pk_field not in prepared.columns:
        prepared[pk_field] = pd.NA
    return prepared.reset_index(drop=True)


def _dedupe_by_pk(df: pd.DataFrame | None, pk_field: str) -> dict[int, pd.Series]:
    if df is None or df.empty:
        return {}

    indexed: dict[int, pd.Series] = {}
    for _, row in df.iterrows():
        pk = _normalize_integer(row.get(pk_field))
        if pk is None:
            continue
        if pk not in indexed:
            indexed[pk] = row
    return indexed


def _count_duplicate_pks(series: pd.Series) -> int:
    normalized = series.map(_normalize_integer)
    valid = normalized.dropna()
    return int(valid.duplicated().sum())


def _count_invalid_foreign_keys(series: pd.Series, valid_values: set[int]) -> int:
    invalid = 0
    for value in series:
        normalized = _normalize_integer(value)
        if normalized is None:
            continue
        if normalized is _INVALID or normalized not in valid_values:
            invalid += 1
    return invalid


def _apply_exception_rules(
    *,
    rules: list[ScoringException],
    agent_value: Any,
    canonical_row: pd.Series | None,
) -> AppliedException | None:
    if canonical_row is None:
        return None

    canonical_context = canonical_row.to_dict() if hasattr(canonical_row, "to_dict") else canonical_row
    for rule in rules:
        accepted_value = apply_exception_rule(
            rule,
            agent_value=agent_value,
            canonical_row=canonical_context,
        )
        if accepted_value is not None:
            return AppliedException(
                rule_id=rule.rule_id,
                accepted_value=accepted_value,
                rationale=rule.rationale,
            )

    return None


def _compare_values(
    *,
    comparison_mode: str,
    truth_value: Any,
    agent_value: Any,
    fk_reference_values: set[int] | None,
) -> bool:
    if comparison_mode == "review_only":
        return _compare_values(
            comparison_mode="string_normalized",
            truth_value=truth_value,
            agent_value=agent_value,
            fk_reference_values=None,
        )

    if comparison_mode == "pk_exact":
        return _compare_nullable(_normalize_integer(truth_value), _normalize_integer(agent_value))

    if comparison_mode == "fk_exact_nullable":
        truth_normalized = _normalize_integer(truth_value)
        agent_normalized = _normalize_integer(agent_value)
        if not _compare_nullable(truth_normalized, agent_normalized):
            return False
        if agent_normalized is None:
            return True
        return fk_reference_values is not None and agent_normalized in fk_reference_values

    if comparison_mode == "integer_exact_nullable":
        return _compare_nullable(_normalize_integer(truth_value), _normalize_integer(agent_value))

    if comparison_mode == "date_exact":
        return _compare_nullable(_normalize_date_string(truth_value), _normalize_date_string(agent_value))

    if comparison_mode == "datetime_exact":
        return _compare_nullable(
            _normalize_datetime_string(truth_value),
            _normalize_datetime_string(agent_value),
        )

    if comparison_mode == "datetime_minute_exact":
        return _compare_nullable(
            _normalize_datetime_minute_string(truth_value),
            _normalize_datetime_minute_string(agent_value),
        )

    if comparison_mode == "decimal_exact_nullable":
        return _compare_nullable(_normalize_decimal(truth_value), _normalize_decimal(agent_value))

    if comparison_mode == "string_normalized":
        return _compare_nullable(_normalize_string(truth_value), _normalize_string(agent_value))

    raise ValueError(f"Unsupported comparison mode: {comparison_mode}")


def _compare_nullable(truth_value: Any, agent_value: Any) -> bool:
    if truth_value is _INVALID or agent_value is _INVALID:
        return False
    if truth_value is None and agent_value is None:
        return True
    if truth_value is None or agent_value is None:
        return False
    return truth_value == agent_value


def _normalize_integer(value: Any) -> int | None | object:
    if _is_null_like(value):
        return None

    try:
        decimal_value = Decimal(str(value).strip())
    except (InvalidOperation, AttributeError):
        return _INVALID

    if decimal_value != decimal_value.to_integral_value():
        return _INVALID

    return int(decimal_value)


def _normalize_decimal(value: Any) -> Decimal | None | object:
    if _is_null_like(value):
        return None

    try:
        return Decimal(str(value).strip())
    except (InvalidOperation, AttributeError):
        return _INVALID


def _normalize_date_string(value: Any) -> str | None | object:
    if _is_null_like(value):
        return None

    timestamp = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(timestamp):
        return _INVALID
    return timestamp.date().isoformat()


def _normalize_datetime_string(value: Any) -> str | None | object:
    if _is_null_like(value):
        return None

    timestamp = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(timestamp):
        return _INVALID

    iso_value = timestamp.isoformat()
    if iso_value.endswith("+00:00"):
        iso_value = iso_value[:-6] + "Z"
    return iso_value


def _normalize_datetime_minute_string(value: Any) -> str | None | object:
    normalized = _normalize_datetime_string(value)
    if normalized in {None, _INVALID}:
        return normalized
    return normalized[:16]


def _normalize_string(value: Any) -> str | None:
    if _is_null_like(value):
        return None

    normalized = re.sub(r"\s+", " ", str(value).strip()).lower()
    return normalized or None


def _is_null_like(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    try:
        return bool(pd.isna(value))
    except TypeError:
        return False


def _value_for_artifact(value: Any) -> Any:
    if _is_null_like(value):
        return None
    if isinstance(value, Decimal):
        return str(value)
    return value
