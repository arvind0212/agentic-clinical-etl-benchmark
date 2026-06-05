from __future__ import annotations

from typing import ClassVar

from src.eval.axes.common._summary import build_scored_axis_summary
from src.eval.axes.protocol import AxisContext, AxisResult


class IntegrityAxisBuilder:
    id: ClassVar[str] = "integrity"

    def build(self, ctx: AxisContext) -> AxisResult:
        field_names = ctx.spec.fields_in_axis(self.id)
        include_structural_counts = bool(
            ctx.options.get("include_structural_counts", True)
        )
        structural_fk_fields = tuple(
            ctx.options.get("structural_fk_fields", ("person_id", "visit_occurrence_id"))
        )
        summary = build_scored_axis_summary(
            ctx.score_result["metrics"],
            field_names,
            include_structural_counts=include_structural_counts,
            structural_fk_fields=structural_fk_fields,
        )
        return AxisResult(
            axis_id=self.id,
            output_key=ctx.options.get("output_key", "pk_fk_axis"),
            summary=summary,
            artifacts=[],
        )
