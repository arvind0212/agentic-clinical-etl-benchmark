from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import pandas as pd

from src.eval.axes.drug_exposure.rules import load_drug_rules, normalize_route_value
from src.eval.axes.protocol import AxisContext, AxisResult
from src.eval.comparators import compare_values

DRUG_ROUTE_FIELDS = ("route_source_value",)


class DrugRouteAxisBuilder:
    id: ClassVar[str] = "drug_route"

    def build(self, ctx: AxisContext) -> AxisResult:
        rules_path = Path(ctx.options.get("drug_rules_path", "configs/eval/drug_rules.yaml"))
        route_field = str(ctx.options.get("route_field", "route_source_value"))
        result = build_drug_route_axis(
            agent_df=ctx.agent_df,
            truth_df=ctx.truth_df,
            drug_rules_path=rules_path,
            route_field=route_field,
        )
        return AxisResult(
            axis_id=self.id,
            output_key=ctx.options.get("output_key", "route_axis"),
            summary=result["axis"],
            artifacts=[("route_axis_diffs.csv", result["diffs"])],
        )


def build_drug_route_axis(
    *,
    agent_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    drug_rules_path: str | Path = "configs/eval/drug_rules.yaml",
    route_field: str = "route_source_value",
) -> dict[str, Any]:
    rules = load_drug_rules(drug_rules_path)
    truth_index = _index_by_pk(truth_df, "drug_exposure_id")
    agent_index = _index_by_pk(agent_df, "drug_exposure_id")
    shared_pks = sorted(set(truth_index) & set(agent_index))

    field_metrics = {
        route_field: {
            "comparison_mode": "string_normalized",
            "status": "supplemental_semantic",
            "eligible_rows": 0,
            "exact_matches": 0,
            "semantic_equivalent_matches": 0,
            "accepted_matches": 0,
            "mismatches": 0,
        }
    }
    diff_rows: list[dict[str, Any]] = []
    exact_row_matches = 0
    semantic_equivalent_rows = 0
    mismatched_rows = 0

    for pk in shared_pks:
        truth_value = truth_index[pk].get(route_field)
        agent_value = agent_index[pk].get(route_field)
        metrics = field_metrics[route_field]
        metrics["eligible_rows"] += 1

        exact = compare_values(truth_value, agent_value, "string_normalized").exact_match
        truth_route = normalize_route_value(truth_value, rules)
        agent_route = normalize_route_value(agent_value, rules)
        semantic = (
            not exact
            and truth_route is not None
            and agent_route is not None
            and truth_route == agent_route
        )

        if exact:
            metrics["exact_matches"] += 1
            exact_row_matches += 1
        elif semantic:
            metrics["semantic_equivalent_matches"] += 1
            metrics["accepted_matches"] += 1
            semantic_equivalent_rows += 1
            diff_rows.append(
                {
                    "pk": pk,
                    "field": route_field,
                    "truth_value": truth_value,
                    "agent_value": agent_value,
                    "outcome": "semantic_equivalent",
                    "rule_id": "route_alias",
                    "note": "Route surfaces normalize to the same reviewed canonical route.",
                }
            )
            continue
        else:
            metrics["mismatches"] += 1
            mismatched_rows += 1
            diff_rows.append(
                {
                    "pk": pk,
                    "field": route_field,
                    "truth_value": truth_value,
                    "agent_value": agent_value,
                    "outcome": "mismatch",
                    "rule_id": "",
                    "note": "Route surface is neither exact nor covered by the reviewed route aliases.",
                }
            )
            continue

        metrics["accepted_matches"] += 1

    metrics = field_metrics[route_field]
    eligible_rows = metrics["eligible_rows"]
    metrics["exact_match_rate"] = 0.0 if eligible_rows == 0 else metrics["exact_matches"] / eligible_rows
    metrics["accepted_match_rate"] = (
        0.0 if eligible_rows == 0 else metrics["accepted_matches"] / eligible_rows
    )

    axis = {
        "status": "supplemental_semantic_axis",
        "field_names": [route_field],
        "eligible_rows": len(shared_pks),
        "exact_row_matches": exact_row_matches,
        "semantic_equivalent_rows": semantic_equivalent_rows,
        "accepted_row_matches": exact_row_matches + semantic_equivalent_rows,
        "mismatched_rows": mismatched_rows,
        "exact_row_match_rate": 0.0 if not shared_pks else exact_row_matches / len(shared_pks),
        "accepted_row_match_rate": (
            0.0 if not shared_pks else (exact_row_matches + semantic_equivalent_rows) / len(shared_pks)
        ),
        "eligible_comparisons": eligible_rows,
        "exact_matches": metrics["exact_matches"],
        "semantic_equivalent_matches": metrics["semantic_equivalent_matches"],
        "accepted_matches": metrics["accepted_matches"],
        "mismatches": metrics["mismatches"],
        "exact_match_rate": metrics["exact_match_rate"],
        "accepted_match_rate": metrics["accepted_match_rate"],
        "fields": field_metrics,
    }

    diffs_df = pd.DataFrame(
        diff_rows,
        columns=["pk", "field", "truth_value", "agent_value", "outcome", "rule_id", "note"],
    )
    return {"axis": axis, "diffs": diffs_df}


def _index_by_pk(df: pd.DataFrame, pk_field: str) -> dict[int, pd.Series]:
    indexed: dict[int, pd.Series] = {}
    numeric_pks = pd.to_numeric(df.get(pk_field), errors="coerce")
    for idx, pk in numeric_pks.items():
        if pd.isna(pk):
            continue
        key = int(pk)
        if key not in indexed:
            indexed[key] = df.iloc[idx]
    return indexed


__all__ = ["DRUG_ROUTE_FIELDS", "DrugRouteAxisBuilder", "build_drug_route_axis"]
