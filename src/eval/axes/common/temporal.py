from __future__ import annotations

from typing import ClassVar

from src.eval.axes.common._summary import build_scored_axis_summary
from src.eval.axes.protocol import AxisContext, AxisResult


class TemporalAxisBuilder:
    id: ClassVar[str] = "temporal"

    def build(self, ctx: AxisContext) -> AxisResult:
        field_names = ctx.spec.fields_in_axis(self.id)
        summary = build_scored_axis_summary(
            ctx.score_result["metrics"],
            field_names,
            include_structural_counts=False,
        )
        return AxisResult(
            axis_id=self.id,
            output_key=ctx.options.get("output_key", "temporal_axis"),
            summary=summary,
            artifacts=[],
        )
