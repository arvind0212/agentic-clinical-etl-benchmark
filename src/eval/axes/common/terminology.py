from __future__ import annotations

from typing import ClassVar

from src.eval.axes.protocol import AxisContext, AxisResult
from src.eval.terminology.review import ReviewChannel, build_terminology_review


class GenericTerminologyAxisBuilder:
    """Spec-driven terminology axis builder.

    Supports the measurement use case (lab labels → LOINC codes). The
    underlying review logic is parameterised via builder options so it can
    accommodate other label→code review shapes in the future.
    """

    id: ClassVar[str] = "terminology"

    def build(self, ctx: AxisContext) -> AxisResult:
        if ctx.canonical_df is None:
            raise ValueError(
                "GenericTerminologyAxisBuilder requires canonical_df "
                "(spec.canonical must be set)."
            )
        source_file = ctx.metadata.get("source_file")
        if not source_file:
            summary = {
                "status": "skipped",
                "reason": "run_metadata missing source_file",
            }
            return AxisResult(
                axis_id=self.id,
                output_key=ctx.options.get("output_key", "terminology_axis"),
                summary=summary,
                artifacts=[],
            )

        spec_file = None
        if ctx.options.get("concept_name_source") == "mapping_spec":
            spec_file = ctx.metadata.get("spec_file")

        if ctx.spec.canonical is None:
            raise ValueError("GenericTerminologyAxisBuilder requires spec.canonical.")

        review_result = build_terminology_review(
            agent_df=ctx.agent_df,
            canonical_source_df=ctx.canonical_df,
            source_file=source_file,
            benchmark_run_id=ctx.benchmark_run_id,
            ground_truth_root=ctx.ground_truth_root,
            spec_file=spec_file,
            pk_field=ctx.spec.pk_field,
            source_id_field=ctx.spec.canonical.surrogate_source_column,
            source_table=str(ctx.options.get("source_table", "")),
            chosen_code_field=str(ctx.options.get("chosen_code_field", "")),
            item_type=str(ctx.options.get("item_type", "")),
            review_channels=_coerce_review_channels(ctx),
        )
        review = review_result["review"]
        diffs_df = review_result["diffs"]

        summary = {"status": "supplemental_review_only", **review}
        artifacts: list[tuple[str, object]] = [
            ("terminology_review.json", dict(review)),
            ("terminology_diffs.csv", diffs_df),
        ]
        return AxisResult(
            axis_id=self.id,
            output_key=ctx.options.get("output_key", "terminology_axis"),
            summary=summary,
            artifacts=artifacts,
        )


def _coerce_review_channels(ctx: AxisContext) -> list[ReviewChannel]:
    raw_channels = ctx.options.get("review_channels") or []
    if raw_channels:
        return [
            ReviewChannel(
                source_field=str(channel["source_field"]),
                source_value_type=str(channel.get("source_value_type", "name")),
                relationship_types=tuple(
                    str(value) for value in channel.get("relationship_types") or ()
                ),
                match_policy=str(channel.get("match_policy", "row_specific")),
            )
            for channel in raw_channels
        ]

    source_value_type = str(ctx.options.get("source_value_type", "name"))
    source_label_fields = ctx.options.get("source_label_fields") or ()
    return [
        ReviewChannel(
            source_field=str(field),
            source_value_type=source_value_type,
            relationship_types=(),
            match_policy="row_specific",
        )
        for field in source_label_fields
    ]


__all__ = ["GenericTerminologyAxisBuilder"]
