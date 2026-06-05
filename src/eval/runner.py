from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from src.eval.axes.protocol import AxisContext
from src.eval.axes.registry import AXIS_REGISTRY
from src.eval.core import (
    load_target_table_schema,
    score_table,
    write_score_artifacts,
)
from src.eval.judge_review import JudgeReviewResponder, run_judge_review
from src.eval.saved_run import (
    load_run_metadata,
    persist_scored_run_metadata,
    require_matching_target_table,
    resolve_benchmark_run_id,
)
from src.eval.scoring_exceptions import load_scoring_exceptions
from src.eval.spec import TableEvaluationSpec
from src.export.export_helpers import build_surrogate_map, map_to_surrogate
from src.utils.config import resolve_from_root


class GenericTableRunner:
    """Spec-driven evaluator that reproduces today's per-table scoring flow.

    The flow mirrors `score_measurement_run` / `score_drug_exposure_run`:
      1. load run_metadata + frames
      2. score_table (using field specs + FK refs from the spec)
      3. write field-level score artifacts
      4. run each axis builder declared in the spec; collect summaries +
         per-builder artifacts (JSON dicts or DataFrames)
      5. write axis_metrics.json (only if at least one builder ran)
      6. dispatch judge review if spec.judge_review.enabled and requested
      7. persist scored-run metadata (artifact-paths block)
    """

    def run(
        self,
        agent_output_dir: str | Path,
        spec: TableEvaluationSpec,
        *,
        benchmark_run_id: str | None = None,
        target_root: str | Path | None = None,
        canonical_root: str | Path | None = None,
        ground_truth_root: str | Path | None = None,
        target_schema_path: str | Path | None = None,
        exceptions_path: str | Path | None = None,
        judge_responder: JudgeReviewResponder | None = None,
        judge_model: str | None = None,
    ) -> dict[str, Any]:
        output_dir = Path(agent_output_dir)
        metadata = load_run_metadata(output_dir)
        require_matching_target_table(metadata, spec.table)
        resolved_run_id = resolve_benchmark_run_id(metadata, benchmark_run_id)

        target_base = resolve_from_root(target_root or "data/target")
        canonical_base = resolve_from_root(canonical_root or "data/canonical")
        truth_dir = target_base / resolved_run_id / "omop"
        canonical_dir = canonical_base / resolved_run_id

        agent_df = _read_csv(output_dir / spec.agent_file)
        truth_df = _read_csv(truth_dir / spec.truth_file)
        canonical_df = None
        if spec.canonical is not None:
            raw_canonical = _read_csv(canonical_dir / spec.canonical.file)
            canonical_df = _attach_surrogate_pk(
                raw_canonical,
                source_column=spec.canonical.surrogate_source_column,
                pk_field=spec.pk_field,
            )

        fk_reference_values = {
            name: _load_reference_keys(_read_csv(truth_dir / ref.truth_file), ref.column)
            for name, ref in spec.fk_references.items()
        }

        score_result = score_table(
            table=spec.table,
            pk_field=spec.pk_field,
            agent_df=agent_df,
            truth_df=truth_df,
            canonical_df=canonical_df,
            schema_fields=load_target_table_schema(spec.table, target_schema_path),
            field_specs=spec.scored_field_specs(),
            fk_reference_values=fk_reference_values,
            scoring_exceptions=load_scoring_exceptions(exceptions_path, table=spec.table),
        )

        artifact_dir = output_dir / "evaluation" / spec.table
        axes_summary, axis_artifacts = self._run_axis_builders(
            spec=spec,
            score_result=score_result,
            agent_df=agent_df,
            truth_df=truth_df,
            canonical_df=canonical_df,
            metadata=metadata,
            benchmark_run_id=resolved_run_id,
            ground_truth_root=ground_truth_root,
        )

        _promote_official_semantic_acceptance(
            spec=spec,
            score_result=score_result,
            axes_summary=axes_summary,
            axis_artifacts=axis_artifacts,
        )

        write_score_artifacts(score_result, artifact_dir)

        for filename, payload in axis_artifacts:
            _write_axis_artifact(artifact_dir / filename, payload)

        if axes_summary:
            _write_axis_metrics(artifact_dir / "axis_metrics.json", axes_summary)

        if spec.judge_review and spec.judge_review.enabled and (
            judge_responder is not None or judge_model is not None
        ):
            run_judge_review(
                output_dir,
                benchmark_run_id=resolved_run_id,
                target_table=spec.table,
                responder=judge_responder,
                model=judge_model,
            )

        persist_scored_run_metadata(
            output_dir,
            metadata,
            benchmark_run_id=resolved_run_id,
            target_table=spec.table,
        )

        score_result["axis_metrics"] = axes_summary
        terminology_summary = axes_summary.get("terminology_axis")
        if terminology_summary is not None:
            score_result["terminology_review"] = {
                k: v for k, v in terminology_summary.items() if k != "status"
            } if terminology_summary.get("status") == "supplemental_review_only" else terminology_summary
        return score_result

    def _run_axis_builders(
        self,
        *,
        spec: TableEvaluationSpec,
        score_result: dict[str, Any],
        agent_df: pd.DataFrame,
        truth_df: pd.DataFrame,
        canonical_df: pd.DataFrame | None,
        metadata: Mapping[str, Any],
        benchmark_run_id: str,
        ground_truth_root: str | Path | None,
    ) -> tuple[dict[str, Any], list[tuple[str, Any]]]:
        axes_summary: dict[str, Any] = {}
        artifacts: list[tuple[str, Any]] = []
        ground_truth_path = Path(ground_truth_root) if ground_truth_root else None

        for builder_spec in spec.axis_builders:
            builder = AXIS_REGISTRY[builder_spec.id]()
            ctx = AxisContext(
                spec=spec,
                score_result=score_result,
                agent_df=agent_df,
                truth_df=truth_df,
                canonical_df=canonical_df,
                benchmark_run_id=benchmark_run_id,
                ground_truth_root=ground_truth_path,
                metadata=metadata,
                options=dict(builder_spec.options),
            )
            result = builder.build(ctx)
            axes_summary[builder_spec.output_key] = result.summary
            for filename, payload in result.artifacts:
                artifacts.append((filename, payload))
        return axes_summary, artifacts


def _attach_surrogate_pk(
    df: pd.DataFrame, *, source_column: str, pk_field: str
) -> pd.DataFrame:
    prepared = df.copy()
    surrogate_map = build_surrogate_map(prepared[source_column])
    prepared[pk_field] = map_to_surrogate(prepared[source_column], surrogate_map)
    return prepared


def _load_reference_keys(df: pd.DataFrame, column: str) -> set[int]:
    numeric = pd.to_numeric(df[column], errors="coerce")
    return {int(value) for value in numeric.dropna()}


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing scorer input: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _write_axis_artifact(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, pd.DataFrame):
        payload.to_csv(path, index=False)
        return
    if isinstance(payload, dict):
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        return
    raise TypeError(
        f"Unsupported axis artifact payload type {type(payload).__name__} for {path}."
    )


def _write_axis_metrics(path: Path, axes: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(axes, handle, indent=2)
        handle.write("\n")


def _promote_official_semantic_acceptance(
    *,
    spec: TableEvaluationSpec,
    score_result: dict[str, Any],
    axes_summary: dict[str, Any],
    axis_artifacts: list[tuple[str, Any]],
) -> None:
    if spec.table != "measurement":
        return

    unit_axis = axes_summary.get("unit_value_axis") or {}
    if not unit_axis:
        return

    diffs_df = _find_axis_dataframe(axis_artifacts, "unit_axis_diffs.csv")
    if diffs_df is None or diffs_df.empty:
        return

    semantic_rows = diffs_df.loc[diffs_df["outcome"] == "semantic_equivalent"].copy()
    if semantic_rows.empty:
        return

    _apply_measurement_semantic_promotions(
        score_result=score_result,
        semantic_rows=semantic_rows,
    )
    unit_axis["promoted_to_official_accepted_score"] = True


def _find_axis_dataframe(
    axis_artifacts: list[tuple[str, Any]],
    filename: str,
) -> pd.DataFrame | None:
    for artifact_name, payload in axis_artifacts:
        if artifact_name == filename and isinstance(payload, pd.DataFrame):
            return payload
    return None


def _apply_measurement_semantic_promotions(
    *,
    score_result: dict[str, Any],
    semantic_rows: pd.DataFrame,
) -> None:
    field_diffs = score_result["field_diffs"].copy()
    exceptions_applied = score_result["exceptions_applied"].copy()
    metrics = score_result["metrics"]

    promoted_count = 0
    for row in semantic_rows.itertuples(index=False):
        mask = (
            (field_diffs["pk"].astype(str) == str(row.pk))
            & (field_diffs["field"] == row.field)
            & (field_diffs["outcome"] == "mismatch")
        )
        if not mask.any():
            continue

        promoted_count += 1
        field_diffs.loc[mask, "outcome"] = "exception_match"
        field_diffs.loc[mask, "exception_rule_id"] = str(row.rule_id)

        field_metrics = metrics["fields"][str(row.field)]
        field_metrics["exception_matches"] += 1
        field_metrics["mismatches"] -= 1

        exceptions_applied = pd.concat(
            [
                exceptions_applied,
                pd.DataFrame(
                    [
                        {
                            "pk": row.pk,
                            "field": row.field,
                            "rule_id": row.rule_id,
                            "truth_value": row.truth_value,
                            "agent_value": row.agent_value,
                            "accepted_value": row.agent_value,
                            "rationale": (
                                "Accepted via measurement unit/value semantic equivalence "
                                "review."
                            ),
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )

    if promoted_count == 0:
        return

    for field_name, field_metrics in metrics["fields"].items():
        eligible_rows = field_metrics["eligible_rows"]
        if eligible_rows == 0:
            field_metrics["exact_match_rate"] = 0.0
            field_metrics["accepted_match_rate"] = 0.0
            continue
        field_metrics["exact_match_rate"] = field_metrics["exact_matches"] / eligible_rows
        field_metrics["accepted_match_rate"] = (
            field_metrics["exact_matches"] + field_metrics["exception_matches"]
        ) / eligible_rows

    scored_fields = [
        field_metrics
        for field_metrics in metrics["fields"].values()
        if field_metrics["status"] == "scored"
    ]
    metrics["exception_matches"] = sum(
        field_metrics["exception_matches"] for field_metrics in scored_fields
    )
    metrics["mismatches"] = sum(field_metrics["mismatches"] for field_metrics in scored_fields)
    metrics["exact_matches"] = sum(
        field_metrics["exact_matches"] for field_metrics in scored_fields
    )
    eligible = metrics["eligible_comparisons"]
    metrics["exact_match_rate"] = 0.0 if eligible == 0 else metrics["exact_matches"] / eligible
    metrics["accepted_match_rate"] = (
        0.0
        if eligible == 0
        else (metrics["exact_matches"] + metrics["exception_matches"]) / eligible
    )

    score_result["field_diffs"] = field_diffs
    score_result["exceptions_applied"] = (
        exceptions_applied.sort_values(["pk", "field", "rule_id"], kind="stable")
        .reset_index(drop=True)
    )


def score_with_spec(
    spec: TableEvaluationSpec,
    *,
    agent_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    canonical_df: pd.DataFrame | None = None,
    fk_reference_dfs: Mapping[str, pd.DataFrame] | None = None,
    target_schema_path: str | Path | None = None,
    exceptions_path: str | Path | None = None,
) -> dict[str, Any]:
    """In-memory spec-driven scoring used by tests. Skips axis builders and
    artifact writes; returns just the `score_table` result."""
    if spec.canonical is not None:
        if canonical_df is None:
            raise ValueError(
                f"spec.canonical is set for {spec.table!r}; canonical_df is required."
            )
        prepared_canonical = _attach_surrogate_pk(
            canonical_df,
            source_column=spec.canonical.surrogate_source_column,
            pk_field=spec.pk_field,
        )
    else:
        prepared_canonical = None

    fk_reference_dfs = fk_reference_dfs or {}
    fk_reference_values: dict[str, set[int]] = {}
    for name, ref in spec.fk_references.items():
        if name not in fk_reference_dfs:
            raise ValueError(
                f"fk_reference_dfs missing entry {name!r} required by spec {spec.table!r}."
            )
        fk_reference_values[name] = _load_reference_keys(fk_reference_dfs[name], ref.column)

    return score_table(
        table=spec.table,
        pk_field=spec.pk_field,
        agent_df=agent_df,
        truth_df=truth_df,
        canonical_df=prepared_canonical,
        schema_fields=load_target_table_schema(spec.table, target_schema_path),
        field_specs=spec.scored_field_specs(),
        fk_reference_values=fk_reference_values,
        scoring_exceptions=load_scoring_exceptions(exceptions_path, table=spec.table),
    )


__all__ = ["GenericTableRunner", "score_with_spec"]
