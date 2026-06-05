from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd
import yaml

from src.eval.axes.protocol import AxisContext, AxisResult
from src.eval.comparators import compare_values
from src.export.export_helpers import build_surrogate_map, map_to_surrogate
from src.utils.config import resolve_from_root

PK_FK_FIELDS = ("measurement_id", "person_id", "visit_occurrence_id")
TEMPORAL_FIELDS = ("measurement_date", "measurement_datetime")
UNIT_VALUE_FIELDS = (
    "unit_source_value",
    "value_as_number",
    "range_low",
    "range_high",
    "value_source_value",
)

_RAW_VALUE_RE = re.compile(
    r"^\s*(?P<comparator><=|>=|<|>|=)?\s*(?P<number>[+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+))"
    r"(?:\s*(?P<unit>\S(?:.*\S)?))?\s*$"
)


@dataclass(frozen=True)
class UnitRule:
    rule_id: str
    transform_kind: str
    standard_codes: frozenset[str]
    source_unit: str
    target_unit: str
    factor: Decimal
    offset: Decimal
    precision: int


class MeasurementUnitValueAxisBuilder:
    """Semantic equivalence axis for measurement values/units."""

    id: ClassVar[str] = "measurement_unit_value"

    def build(self, ctx: AxisContext) -> AxisResult:
        if ctx.canonical_df is None:
            raise ValueError(
                "MeasurementUnitValueAxisBuilder requires canonical_df "
                "(spec.canonical must be set)."
            )
        unit_rules_path = ctx.options.get("unit_rules_path")
        if unit_rules_path is not None:
            unit_rules_path = Path(unit_rules_path)

        unit_result = build_measurement_unit_axis(
            agent_df=ctx.agent_df,
            truth_df=ctx.truth_df,
            canonical_lab_result_df=ctx.canonical_df,
            benchmark_run_id=ctx.benchmark_run_id,
            ground_truth_root=ctx.ground_truth_root,
            unit_rules_path=unit_rules_path,
        )
        return AxisResult(
            axis_id=self.id,
            output_key=ctx.options.get("output_key", "unit_value_axis"),
            summary=unit_result["axis"],
            artifacts=[("unit_axis_diffs.csv", unit_result["diffs"])],
        )


def build_measurement_unit_axis(
    *,
    agent_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    canonical_lab_result_df: pd.DataFrame,
    benchmark_run_id: str,
    ground_truth_root: str | Path | None = None,
    layer_recipes_path: str | Path | None = None,
    unit_rules_path: str | Path | None = None,
) -> dict[str, Any]:
    canonical_eval = canonical_lab_result_df.copy()
    surrogate_map = build_surrogate_map(canonical_eval["lab_result_id"])
    canonical_eval["measurement_id"] = map_to_surrogate(
        canonical_eval["lab_result_id"],
        surrogate_map,
    )

    canonical_index = _index_by_pk(canonical_eval, "measurement_id")
    truth_index = _index_by_pk(truth_df, "measurement_id")
    agent_index = _index_by_pk(agent_df, "measurement_id")
    shared_pks = sorted(set(truth_index) & set(agent_index))

    standard_code_lookup = _load_standard_code_lookup(
        benchmark_run_id=benchmark_run_id,
        ground_truth_root=ground_truth_root,
    )
    unit_rules = _load_measurement_unit_rules(
        layer_recipes_path=layer_recipes_path,
        unit_rules_path=unit_rules_path,
    )
    field_metrics = {
        field: {
            "comparison_mode": _field_comparison_mode(field),
            "status": "supplemental_semantic",
            "eligible_rows": 0,
            "exact_matches": 0,
            "semantic_equivalent_matches": 0,
            "accepted_matches": 0,
            "mismatches": 0,
        }
        for field in UNIT_VALUE_FIELDS
    }

    diff_rows: list[dict[str, Any]] = []
    exact_row_matches = 0
    semantic_equivalent_rows = 0
    mismatched_rows = 0
    applied_rule_counts: dict[str, int] = {}
    rows_with_standard_code = 0
    rows_with_supported_rule = 0

    for pk in shared_pks:
        truth_row = truth_index[pk]
        agent_row = agent_index[pk]
        canonical_row = canonical_index.get(pk)
        standard_code = _resolve_standard_code(canonical_row, standard_code_lookup)
        if standard_code:
            rows_with_standard_code += 1

        unit_rule = _resolve_unit_rule(
            standard_code=standard_code,
            truth_unit=truth_row.get("unit_source_value"),
            agent_unit=agent_row.get("unit_source_value"),
            rules=unit_rules,
        )
        if unit_rule is not None:
            rows_with_supported_rule += 1
            applied_rule_counts[unit_rule.rule_id] = applied_rule_counts.get(unit_rule.rule_id, 0) + 1

        row_exact = True
        row_accepted = True
        for field in UNIT_VALUE_FIELDS:
            metrics = field_metrics[field]
            metrics["eligible_rows"] += 1

            truth_value = truth_row.get(field)
            agent_value = agent_row.get(field)
            exact = compare_values(
                truth_value,
                agent_value,
                _field_comparison_mode(field),
            ).exact_match
            semantic = exact or _field_semantically_equivalent(
                field=field,
                truth_row=truth_row,
                agent_row=agent_row,
                truth_value=truth_value,
                agent_value=agent_value,
                unit_rule=unit_rule,
            )

            if exact:
                metrics["exact_matches"] += 1
            elif semantic:
                metrics["semantic_equivalent_matches"] += 1
            else:
                metrics["mismatches"] += 1
                row_accepted = False

            if exact or semantic:
                metrics["accepted_matches"] += 1
            if not exact:
                row_exact = False
                outcome = "semantic_equivalent" if semantic else "mismatch"
                note = _semantic_note(
                    field=field,
                    truth_row=truth_row,
                    agent_row=agent_row,
                    unit_rule=unit_rule,
                    semantic=semantic,
                )
                diff_rows.append(
                    {
                        "pk": pk,
                        "standard_code": standard_code or "",
                        "field": field,
                        "truth_value": _artifact_value(truth_value),
                        "agent_value": _artifact_value(agent_value),
                        "outcome": outcome,
                        "rule_id": unit_rule.rule_id if unit_rule is not None else "",
                        "transform_kind": unit_rule.transform_kind if unit_rule is not None else "",
                        "note": note,
                    }
                )

        if row_exact:
            exact_row_matches += 1
        elif row_accepted:
            semantic_equivalent_rows += 1
        else:
            mismatched_rows += 1

    for metrics in field_metrics.values():
        eligible_rows = metrics["eligible_rows"]
        if eligible_rows == 0:
            metrics["exact_match_rate"] = 0.0
            metrics["accepted_match_rate"] = 0.0
        else:
            metrics["exact_match_rate"] = metrics["exact_matches"] / eligible_rows
            metrics["accepted_match_rate"] = metrics["accepted_matches"] / eligible_rows

    eligible_comparisons = sum(field_metrics[field]["eligible_rows"] for field in UNIT_VALUE_FIELDS)
    exact_matches = sum(field_metrics[field]["exact_matches"] for field in UNIT_VALUE_FIELDS)
    semantic_equivalent_matches = sum(
        field_metrics[field]["semantic_equivalent_matches"] for field in UNIT_VALUE_FIELDS
    )
    accepted_matches = sum(field_metrics[field]["accepted_matches"] for field in UNIT_VALUE_FIELDS)
    axis = {
        "status": "supplemental_semantic_axis",
        "field_names": list(UNIT_VALUE_FIELDS),
        "eligible_rows": len(shared_pks),
        "exact_row_matches": exact_row_matches,
        "semantic_equivalent_rows": semantic_equivalent_rows,
        "accepted_row_matches": exact_row_matches + semantic_equivalent_rows,
        "mismatched_rows": mismatched_rows,
        "exact_row_match_rate": 0.0 if not shared_pks else exact_row_matches / len(shared_pks),
        "accepted_row_match_rate": (
            0.0 if not shared_pks else (exact_row_matches + semantic_equivalent_rows) / len(shared_pks)
        ),
        "eligible_comparisons": eligible_comparisons,
        "exact_matches": exact_matches,
        "semantic_equivalent_matches": semantic_equivalent_matches,
        "accepted_matches": accepted_matches,
        "mismatches": eligible_comparisons - accepted_matches,
        "exact_match_rate": 0.0 if eligible_comparisons == 0 else exact_matches / eligible_comparisons,
        "accepted_match_rate": (
            0.0 if eligible_comparisons == 0 else accepted_matches / eligible_comparisons
        ),
        "rows_with_standard_code": rows_with_standard_code,
        "rows_with_supported_rule": rows_with_supported_rule,
        "applied_rule_counts": dict(sorted(applied_rule_counts.items())),
        "fields": field_metrics,
    }

    diffs_df = pd.DataFrame(
        diff_rows,
        columns=[
            "pk",
            "standard_code",
            "field",
            "truth_value",
            "agent_value",
            "outcome",
            "rule_id",
            "transform_kind",
            "note",
        ],
    )
    if not diffs_df.empty:
        diffs_df["field"] = pd.Categorical(
            diffs_df["field"],
            categories=list(UNIT_VALUE_FIELDS),
            ordered=True,
        )
        diffs_df = diffs_df.sort_values(["pk", "field"], kind="stable").reset_index(drop=True)
        diffs_df["field"] = diffs_df["field"].astype(str)

    return {"axis": axis, "diffs": diffs_df}


def _field_semantically_equivalent(
    *,
    field: str,
    truth_row: pd.Series,
    agent_row: pd.Series,
    truth_value: Any,
    agent_value: Any,
    unit_rule: UnitRule | None,
) -> bool:
    truth_unit = truth_row.get("unit_source_value")
    agent_unit = agent_row.get("unit_source_value")

    if field == "unit_source_value":
        return _units_compatible(truth_unit, agent_unit, unit_rule=unit_rule)

    if field in {"value_as_number", "range_low", "range_high"}:
        return _numeric_values_equivalent(
            truth_value,
            agent_value,
            truth_unit=truth_unit,
            agent_unit=agent_unit,
            unit_rule=unit_rule,
        )

    if field == "value_source_value":
        return _raw_values_equivalent(
            truth_value,
            agent_value,
            truth_unit=truth_unit,
            agent_unit=agent_unit,
            unit_rule=unit_rule,
        )

    return False


def _semantic_note(
    *,
    field: str,
    truth_row: pd.Series,
    agent_row: pd.Series,
    unit_rule: UnitRule | None,
    semantic: bool,
) -> str:
    if semantic:
        if field == "unit_source_value":
            return "Reviewed unit pair is semantically equivalent."
        if field in {"value_as_number", "range_low", "range_high"}:
            return "Numeric value is consistent with the reviewed unit conversion."
        if field == "value_source_value":
            return "Raw value rendering preserves comparator and numeric meaning under the reviewed unit semantics."
        return "Semantically equivalent."

    if field == "unit_source_value":
        return "Unit string is neither exact nor covered by the reviewed unit rules."
    if field in {"value_as_number", "range_low", "range_high"}:
        if unit_rule is None:
            return "Numeric mismatch is not covered by a reviewed unit-conversion rule."
        return "Numeric value is inconsistent with the claimed unit conversion."
    if field == "value_source_value":
        if unit_rule is None:
            return "Raw value surface differs beyond supported numeric-plus-unit rendering."
        return "Raw value surface is inconsistent with the reviewed unit conversion."
    return "Mismatch."


def _units_compatible(
    truth_unit: Any,
    agent_unit: Any,
    *,
    unit_rule: UnitRule | None,
) -> bool:
    truth_norm = _normalize_unit(truth_unit)
    agent_norm = _normalize_unit(agent_unit)
    if truth_norm == agent_norm:
        return truth_norm is not None
    if unit_rule is None or truth_norm is None or agent_norm is None:
        return False
    return {
        truth_norm,
        agent_norm,
    } == {unit_rule.source_unit, unit_rule.target_unit}


def _numeric_values_equivalent(
    truth_value: Any,
    agent_value: Any,
    *,
    truth_unit: Any,
    agent_unit: Any,
    unit_rule: UnitRule | None,
) -> bool:
    truth_number = _parse_decimal(truth_value)
    agent_number = _parse_decimal(agent_value)
    if truth_number is None or agent_number is None:
        return False

    if _units_compatible(truth_unit, agent_unit, unit_rule=unit_rule) is False:
        return False

    if unit_rule is None or unit_rule.transform_kind == "unit_alias":
        return truth_number == agent_number

    converted_truth = _convert_truth_to_agent_unit(
        truth_number,
        truth_unit=truth_unit,
        agent_unit=agent_unit,
        unit_rule=unit_rule,
    )
    if converted_truth is None:
        return False

    return _within_precision(agent_number, converted_truth, precision=unit_rule.precision)


def _raw_values_equivalent(
    truth_value: Any,
    agent_value: Any,
    *,
    truth_unit: Any,
    agent_unit: Any,
    unit_rule: UnitRule | None,
) -> bool:
    truth_raw = _parse_raw_value(truth_value)
    agent_raw = _parse_raw_value(agent_value)
    if truth_raw is None or agent_raw is None:
        return False
    if truth_raw["comparator"] != agent_raw["comparator"]:
        return False

    truth_unit_effective = truth_raw["unit"] or _normalize_unit(truth_unit)
    agent_unit_effective = agent_raw["unit"] or _normalize_unit(agent_unit)
    if not _units_compatible(
        truth_unit_effective,
        agent_unit_effective,
        unit_rule=unit_rule,
    ):
        return False

    if unit_rule is None or unit_rule.transform_kind == "unit_alias":
        return truth_raw["number"] == agent_raw["number"]

    converted_truth = _convert_truth_to_agent_unit(
        truth_raw["number"],
        truth_unit=truth_unit_effective,
        agent_unit=agent_unit_effective,
        unit_rule=unit_rule,
    )
    if converted_truth is None:
        return False
    return _within_precision(agent_raw["number"], converted_truth, precision=unit_rule.precision)


def _convert_truth_to_agent_unit(
    truth_number: Decimal,
    *,
    truth_unit: Any,
    agent_unit: Any,
    unit_rule: UnitRule,
) -> Decimal | None:
    truth_norm = _normalize_unit(truth_unit)
    agent_norm = _normalize_unit(agent_unit)
    if truth_norm is None or agent_norm is None:
        return None

    if truth_norm == unit_rule.source_unit and agent_norm == unit_rule.target_unit:
        return (truth_number * unit_rule.factor) + unit_rule.offset
    if truth_norm == unit_rule.target_unit and agent_norm == unit_rule.source_unit:
        if unit_rule.factor == 0:
            return None
        return (truth_number - unit_rule.offset) / unit_rule.factor
    if truth_norm == agent_norm:
        return truth_number
    return None


def _within_precision(actual: Decimal, expected: Decimal, *, precision: int) -> bool:
    tolerance = Decimal("1").scaleb(-max(precision, 0))
    return abs(actual - expected) <= tolerance


def _parse_raw_value(value: Any) -> dict[str, Any] | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None

    match = _RAW_VALUE_RE.match(text)
    if match is None:
        return None
    number = _parse_decimal(match.group("number"))
    if number is None:
        return None
    return {
        "comparator": (match.group("comparator") or "").strip(),
        "number": number,
        "unit": _normalize_unit(match.group("unit")),
    }


def _parse_decimal(value: Any) -> Decimal | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    if "," in text and "." not in text:
        text = text.replace(",", ".")
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def _artifact_value(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    return value


def _field_comparison_mode(field: str) -> str:
    if field in {"value_as_number", "range_low", "range_high"}:
        return "decimal_exact_nullable"
    return "string_normalized"


def _index_by_pk(df: pd.DataFrame, pk_field: str) -> dict[int, pd.Series]:
    indexed: dict[int, pd.Series] = {}
    for _, row in df.iterrows():
        pk = _normalize_integer(row.get(pk_field))
        if pk is None:
            continue
        if pk not in indexed:
            indexed[pk] = row
    return indexed


def _normalize_integer(value: Any) -> int | None:
    number = _parse_decimal(value)
    if number is None or number != number.to_integral_value():
        return None
    return int(number)


def _resolve_standard_code(
    canonical_row: pd.Series | None,
    lookup: dict[str, str],
) -> str | None:
    if canonical_row is None:
        return None
    for candidate in (
        canonical_row.get("test_code"),
        canonical_row.get("test_name"),
    ):
        key = str(candidate or "").strip()
        if key and key in lookup:
            return lookup[key]
    return None


def _load_standard_code_lookup(
    *,
    benchmark_run_id: str,
    ground_truth_root: str | Path | None,
) -> dict[str, str]:
    truth_path = resolve_from_root(
        Path(ground_truth_root or "data/ground_truth") / benchmark_run_id / "term_map.csv"
    )
    if not truth_path.exists():
        return {}
    truth_df = pd.read_csv(truth_path, dtype=str)
    filtered = truth_df[truth_df["item_type"] == "lab"].copy()
    lookup: dict[str, str] = {}
    for row in filtered.itertuples(index=False):
        local_code = str(getattr(row, "local_code", "") or "").strip()
        local_name = str(getattr(row, "local_name", "") or "").strip()
        standard_code = str(getattr(row, "standard_code", "") or "").strip()
        if not standard_code:
            continue
        if local_code:
            lookup[local_code] = standard_code
        if local_name:
            lookup[local_name] = standard_code
    return lookup


_RULE_KIND_TO_TRANSFORM_KIND = {
    "unit_alias": "unit_alias",
    "scale_drift": "scale",
}


def _load_measurement_unit_rules(
    *,
    layer_recipes_path: str | Path | None = None,
    unit_rules_path: str | Path | None = None,
) -> list[UnitRule]:
    if unit_rules_path is not None:
        return _load_unit_rules_from_eval_yaml(unit_rules_path)
    if layer_recipes_path is not None:
        return _load_unit_rules_from_layer_recipes(layer_recipes_path)
    return _load_unit_rules_from_eval_yaml("configs/eval/unit_rules.yaml")


def _load_unit_rules_from_eval_yaml(path: str | Path) -> list[UnitRule]:
    config_path = resolve_from_root(path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    rules: list[UnitRule] = []
    for rule in config.get("rules", []):
        rule_kind = str(rule.get("rule_kind", "")).strip()
        transform_kind = _RULE_KIND_TO_TRANSFORM_KIND.get(rule_kind)
        if transform_kind is None:
            raise ValueError(
                f"unit_rules.yaml rule {rule.get('rule_id')!r} has unknown rule_kind {rule_kind!r}; "
                f"expected one of {sorted(_RULE_KIND_TO_TRANSFORM_KIND)}."
            )
        rules.append(
            UnitRule(
                rule_id=str(rule["rule_id"]),
                transform_kind=transform_kind,
                standard_codes=frozenset(str(code) for code in rule.get("standard_codes") or []),
                source_unit=_normalize_unit(rule.get("source_unit")) or "",
                target_unit=_normalize_unit(rule.get("target_unit")) or "",
                factor=Decimal(str(rule.get("factor", 1.0))),
                offset=Decimal(str(rule.get("offset", 0.0))),
                precision=int(rule.get("precision", 6)),
            )
        )
    return rules


def _load_unit_rules_from_layer_recipes(path: str | Path) -> list[UnitRule]:
    config_path = resolve_from_root(path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    layers = config.get("layers", {})
    operator_ids = {"lab_unit_alias_substitution", "lab_scale_drift"}
    rules: list[UnitRule] = []
    for operator in layers.get("L4", {}).get("operators", []):
        if operator.get("id") not in operator_ids:
            continue
        precision = int((operator.get("formatting") or {}).get("precision", 6))
        for rule in operator.get("rules", []):
            rules.append(
                UnitRule(
                    rule_id=str(rule["rule_id"]),
                    transform_kind=str(rule["transform_kind"]),
                    standard_codes=frozenset(str(code) for code in rule.get("standard_codes") or []),
                    source_unit=_normalize_unit(rule.get("expected_source_unit")) or "",
                    target_unit=_normalize_unit(rule.get("emitted_unit")) or "",
                    factor=Decimal(str(rule.get("factor", 1.0))),
                    offset=Decimal(str(rule.get("offset", 0.0))),
                    precision=precision,
                )
            )
    return rules


def _resolve_unit_rule(
    *,
    standard_code: str | None,
    truth_unit: Any,
    agent_unit: Any,
    rules: list[UnitRule],
) -> UnitRule | None:
    if not standard_code:
        return None
    truth_norm = _normalize_unit(truth_unit)
    agent_norm = _normalize_unit(agent_unit)
    if truth_norm is None or agent_norm is None or truth_norm == agent_norm:
        return None

    for rule in rules:
        if standard_code not in rule.standard_codes:
            continue
        if {truth_norm, agent_norm} == {rule.source_unit, rule.target_unit}:
            return rule
    return None


def _normalize_unit(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    text = text.replace("µ", "u").replace("μ", "u")
    text = re.sub(r"\s+", " ", text)
    return text or None


__all__ = [
    "MeasurementUnitValueAxisBuilder",
    "PK_FK_FIELDS",
    "TEMPORAL_FIELDS",
    "UNIT_VALUE_FIELDS",
    "UnitRule",
    "build_measurement_unit_axis",
]
