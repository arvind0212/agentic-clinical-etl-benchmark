from __future__ import annotations

from typing import Any, ClassVar

from src.eval.axes.protocol import AxisContext, AxisResult


class DirectConceptTerminologyAxisBuilder:
    """Supplemental exact-review axis for LLM-owned OMOP concept IDs."""

    id: ClassVar[str] = "direct_concept_terminology"

    def build(self, ctx: AxisContext) -> AxisResult:
        field_names = tuple(ctx.options.get("field_names") or ctx.spec.fields_in_axis(self.id))
        summary = build_direct_concept_terminology_axis(
            ctx.score_result["metrics"],
            field_names,
        )
        return AxisResult(
            axis_id=self.id,
            output_key=ctx.options.get("output_key", "terminology_axis"),
            summary=summary,
            artifacts=[],
        )


def build_direct_concept_terminology_axis(
    metrics: dict[str, Any],
    field_names: tuple[str, ...],
) -> dict[str, Any]:
    field_metrics = metrics["fields"]
    eligible = sum(field_metrics[field]["eligible_rows"] for field in field_names)
    exact = sum(field_metrics[field]["exact_matches"] for field in field_names)
    exception = sum(field_metrics[field]["exception_matches"] for field in field_names)
    accepted = exact + exception
    return {
        "status": "supplemental_review_only",
        "field_names": list(field_names),
        "eligible_comparisons": eligible,
        "exact_matches": exact,
        "exception_matches": exception,
        "accepted_matches": accepted,
        "mismatches": eligible - accepted,
        "exact_match_rate": 0.0 if eligible == 0 else exact / eligible,
        "accepted_match_rate": 0.0 if eligible == 0 else accepted / eligible,
    }


__all__ = [
    "DirectConceptTerminologyAxisBuilder",
    "build_direct_concept_terminology_axis",
]
