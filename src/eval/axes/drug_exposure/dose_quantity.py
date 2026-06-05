from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd

from src.eval.axes.drug_exposure.rules import (
    default_quantity_rule,
    load_drug_rules,
    resolve_frequency_alias,
)
from src.eval.axes.protocol import AxisContext, AxisResult
from src.eval.comparators import compare_values
from src.utils.med_frequency import parse_frequency

DRUG_DOSE_QUANTITY_FIELDS = ("quantity", "days_supply", "refills", "sig")

_SIG_RE = re.compile(
    r"^\s*(?P<dose>[+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+))\s+"
    r"(?P<unit>\S+)\s+"
    r"(?P<frequency>.+?)\s*$"
)


@dataclass(frozen=True)
class ParsedSig:
    dose_value: Decimal
    dose_unit: str
    administrations_per_day: int
    canonical_frequency: str


class DrugDoseQuantityAxisBuilder:
    id: ClassVar[str] = "drug_dose_quantity"

    def build(self, ctx: AxisContext) -> AxisResult:
        rules_path = Path(ctx.options.get("drug_rules_path", "configs/eval/drug_rules.yaml"))
        result = build_drug_dose_quantity_axis(
            agent_df=ctx.agent_df,
            truth_df=ctx.truth_df,
            drug_rules_path=rules_path,
        )
        return AxisResult(
            axis_id=self.id,
            output_key=ctx.options.get("output_key", "dose_quantity_axis"),
            summary=result["axis"],
            artifacts=[("dose_quantity_diffs.csv", result["diffs"])],
        )


def build_drug_dose_quantity_axis(
    *,
    agent_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    drug_rules_path: str | Path = "configs/eval/drug_rules.yaml",
) -> dict[str, Any]:
    rules = load_drug_rules(drug_rules_path)
    quantity_rule = default_quantity_rule(rules)
    truth_index = _index_by_pk(truth_df, "drug_exposure_id")
    agent_index = _index_by_pk(agent_df, "drug_exposure_id")
    shared_pks = sorted(set(truth_index) & set(agent_index))

    field_metrics = {
        field: {
            "comparison_mode": _field_mode(field),
            "status": "supplemental_semantic",
            "eligible_rows": 0,
            "exact_matches": 0,
            "semantic_equivalent_matches": 0,
            "accepted_matches": 0,
            "mismatches": 0,
        }
        for field in DRUG_DOSE_QUANTITY_FIELDS
    }

    diff_rows: list[dict[str, Any]] = []
    exact_row_matches = 0
    semantic_equivalent_rows = 0
    mismatched_rows = 0
    parse_failure_rows = 0
    applied_rule_counts: dict[str, int] = {}

    for pk in shared_pks:
        truth_row = truth_index[pk]
        agent_row = agent_index[pk]
        truth_sig = _parse_sig(truth_row.get("sig"), rules)
        agent_sig = _parse_sig(agent_row.get("sig"), rules)
        parse_failed = truth_sig is None or agent_sig is None
        if parse_failed:
            parse_failure_rows += 1

        row_exact = True
        row_accepted = True

        for field in DRUG_DOSE_QUANTITY_FIELDS:
            metrics = field_metrics[field]
            metrics["eligible_rows"] += 1

            truth_value = truth_row.get(field)
            agent_value = agent_row.get(field)
            exact = compare_values(truth_value, agent_value, _field_mode(field)).exact_match
            semantic, note = _field_semantically_equivalent(
                field=field,
                truth_row=truth_row,
                agent_row=agent_row,
                truth_sig=truth_sig,
                agent_sig=agent_sig,
                quantity_rule_id=quantity_rule.rule_id if quantity_rule is not None else "",
            )

            if exact:
                metrics["exact_matches"] += 1
            elif semantic:
                metrics["semantic_equivalent_matches"] += 1
                if field == "sig" and quantity_rule is not None:
                    applied_rule_counts[quantity_rule.rule_id] = (
                        applied_rule_counts.get(quantity_rule.rule_id, 0) + 1
                    )
            else:
                metrics["mismatches"] += 1
                row_accepted = False

            if exact or semantic:
                metrics["accepted_matches"] += 1
            if not exact:
                row_exact = False
                diff_rows.append(
                    {
                        "pk": pk,
                        "field": field,
                        "truth_value": _artifact_value(truth_value),
                        "agent_value": _artifact_value(agent_value),
                        "outcome": "semantic_equivalent" if semantic else "mismatch",
                        "rule_id": quantity_rule.rule_id if semantic and quantity_rule is not None else "",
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
        metrics["exact_match_rate"] = 0.0 if eligible_rows == 0 else metrics["exact_matches"] / eligible_rows
        metrics["accepted_match_rate"] = (
            0.0 if eligible_rows == 0 else metrics["accepted_matches"] / eligible_rows
        )

    eligible_comparisons = sum(field_metrics[field]["eligible_rows"] for field in DRUG_DOSE_QUANTITY_FIELDS)
    exact_matches = sum(field_metrics[field]["exact_matches"] for field in DRUG_DOSE_QUANTITY_FIELDS)
    semantic_matches = sum(
        field_metrics[field]["semantic_equivalent_matches"] for field in DRUG_DOSE_QUANTITY_FIELDS
    )
    accepted_matches = sum(field_metrics[field]["accepted_matches"] for field in DRUG_DOSE_QUANTITY_FIELDS)

    axis = {
        "status": "supplemental_semantic_axis",
        "field_names": list(DRUG_DOSE_QUANTITY_FIELDS),
        "eligible_rows": len(shared_pks),
        "exact_row_matches": exact_row_matches,
        "semantic_equivalent_rows": semantic_equivalent_rows,
        "accepted_row_matches": exact_row_matches + semantic_equivalent_rows,
        "mismatched_rows": mismatched_rows,
        "parse_failure_rows": parse_failure_rows,
        "exact_row_match_rate": 0.0 if not shared_pks else exact_row_matches / len(shared_pks),
        "accepted_row_match_rate": (
            0.0 if not shared_pks else (exact_row_matches + semantic_equivalent_rows) / len(shared_pks)
        ),
        "eligible_comparisons": eligible_comparisons,
        "exact_matches": exact_matches,
        "semantic_equivalent_matches": semantic_matches,
        "accepted_matches": accepted_matches,
        "mismatches": eligible_comparisons - accepted_matches,
        "exact_match_rate": 0.0 if eligible_comparisons == 0 else exact_matches / eligible_comparisons,
        "accepted_match_rate": (
            0.0 if eligible_comparisons == 0 else accepted_matches / eligible_comparisons
        ),
        "applied_rule_counts": dict(sorted(applied_rule_counts.items())),
        "fields": field_metrics,
    }

    diffs_df = pd.DataFrame(
        diff_rows,
        columns=["pk", "field", "truth_value", "agent_value", "outcome", "rule_id", "note"],
    )
    if not diffs_df.empty:
        diffs_df["field"] = pd.Categorical(
            diffs_df["field"],
            categories=list(DRUG_DOSE_QUANTITY_FIELDS),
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
    truth_sig: ParsedSig | None,
    agent_sig: ParsedSig | None,
    quantity_rule_id: str,
) -> tuple[bool, str]:
    if field in {"days_supply", "refills"}:
        return False, f"{field} is exact-only in this axis."
    if truth_sig is None or agent_sig is None:
        return False, _parse_failure_note(truth_sig=truth_sig, agent_sig=agent_sig)
    if truth_sig.dose_value != agent_sig.dose_value:
        return False, "Dose value parsed from sig does not match."
    if truth_sig.dose_unit != agent_sig.dose_unit:
        return False, "Dose unit parsed from sig does not match."
    if truth_sig.administrations_per_day != agent_sig.administrations_per_day:
        return False, "Frequency parsed from sig does not normalize to the same administrations-per-day."

    if field == "sig":
        return True, "Sig surface differs, but parsed dose, unit, and normalized frequency are equivalent."

    if field == "quantity":
        truth_days_supply = _parse_int(truth_row.get("days_supply"))
        agent_days_supply = _parse_int(agent_row.get("days_supply"))
        truth_quantity = _parse_decimal(truth_row.get("quantity"))
        agent_quantity = _parse_decimal(agent_row.get("quantity"))
        if (
            truth_days_supply is None
            or agent_days_supply is None
            or truth_quantity is None
            or agent_quantity is None
        ):
            return False, "Quantity semantic rescue requires parseable quantity and days_supply values."
        if truth_days_supply != agent_days_supply:
            return False, "Quantity semantic rescue requires matching days_supply values."
        expected_quantity = truth_sig.dose_value * Decimal(truth_sig.administrations_per_day) * Decimal(
            truth_days_supply
        )
        if truth_quantity != expected_quantity or agent_quantity != expected_quantity:
            return False, "Quantity is inconsistent with the parsed sig arithmetic."
        return True, f"Quantity matches the reviewed {quantity_rule_id or 'quantity_consistency'} regimen arithmetic."

    return False, "Mismatch."


def _parse_sig(value: Any, rules) -> ParsedSig | None:
    text = str(value or "").strip()
    if not text:
        return None
    match = _SIG_RE.match(text)
    if match is None:
        return None

    dose_value = _parse_decimal(match.group("dose"))
    dose_unit = _normalize_text(match.group("unit"))
    frequency_text = match.group("frequency")
    if dose_value is None or not dose_unit:
        return None

    freq = parse_frequency(frequency_text)
    if freq is not None:
        return ParsedSig(
            dose_value=dose_value,
            dose_unit=dose_unit,
            administrations_per_day=freq.times_per_day,
            canonical_frequency=freq.label,
        )

    alias_rule = resolve_frequency_alias(frequency_text, rules)
    if alias_rule is None:
        return None
    return ParsedSig(
        dose_value=dose_value,
        dose_unit=dose_unit,
        administrations_per_day=alias_rule.administrations_per_day,
        canonical_frequency=alias_rule.canonical_value,
    )


def _parse_failure_note(*, truth_sig: ParsedSig | None, agent_sig: ParsedSig | None) -> str:
    if truth_sig is None and agent_sig is None:
        return "Semantic rescue skipped because both truth and agent sig values failed the benchmark parser."
    if truth_sig is None:
        return "Semantic rescue skipped because the truth sig failed the benchmark parser."
    return "Semantic rescue skipped because the agent sig failed the benchmark parser."


def _index_by_pk(df: pd.DataFrame, pk_field: str) -> dict[int, pd.Series]:
    indexed: dict[int, pd.Series] = {}
    for _, row in df.iterrows():
        pk = _parse_int(row.get(pk_field))
        if pk is None or pk in indexed:
            continue
        indexed[pk] = row
    return indexed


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


def _parse_int(value: Any) -> int | None:
    number = _parse_decimal(value)
    if number is None or number != number.to_integral_value():
        return None
    return int(number)


def _normalize_text(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def _artifact_value(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    return value


def _field_mode(field: str) -> str:
    if field == "quantity":
        return "decimal_exact_nullable"
    if field in {"days_supply", "refills"}:
        return "integer_exact_nullable"
    return "string_normalized"


__all__ = [
    "DRUG_DOSE_QUANTITY_FIELDS",
    "DrugDoseQuantityAxisBuilder",
    "build_drug_dose_quantity_axis",
]
