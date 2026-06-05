from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_run_metadata(agent_output_dir: str | Path) -> dict[str, Any]:
    output_dir = Path(agent_output_dir)
    metadata_path = output_dir / "run_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing run_metadata.json: {metadata_path}")

    with metadata_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_scored_target_table(run_metadata: dict[str, Any]) -> str:
    from src.eval.registry import registered_tables

    target_table = str(run_metadata.get("target_table") or "").strip()
    if not target_table:
        raise ValueError("run_metadata.json must contain a non-empty target_table.")
    supported = registered_tables()
    if target_table not in supported:
        raise ValueError(
            f"Saved-run scoring is only implemented for {', '.join(supported)}; "
            f"got {target_table!r}."
        )
    return target_table


def require_matching_target_table(run_metadata: dict[str, Any], expected_table: str) -> None:
    actual_table = str(run_metadata.get("target_table") or "").strip()
    if actual_table != expected_table:
        raise ValueError(
            f"Expected run_metadata.json with target_table={expected_table!r}; "
            f"got {actual_table!r}."
        )


def resolve_benchmark_run_id(
    run_metadata: dict[str, Any],
    benchmark_run_id: str | None = None,
) -> str:
    resolved = benchmark_run_id or run_metadata.get("benchmark_run_id")
    resolved_text = str(resolved or "").strip()
    if not resolved_text:
        raise ValueError(
            "benchmark_run_id is required for saved-run scoring. "
            "Persist it in run_metadata.json or pass it explicitly."
        )
    return resolved_text


def build_evaluation_artifact_paths(
    agent_output_dir: str | Path,
    target_table: str,
) -> dict[str, str]:
    artifact_dir = Path(agent_output_dir) / "evaluation" / target_table
    paths = {
        "artifact_dir": str(artifact_dir),
        "metrics_path": str(artifact_dir / "metrics.json"),
        "field_diffs_path": str(artifact_dir / "field_diffs.csv"),
        "exceptions_applied_path": str(artifact_dir / "exceptions_applied.csv"),
    }
    judge_review_path = artifact_dir / "judge_review.json"
    if judge_review_path.exists():
        paths["judge_review_path"] = str(judge_review_path)
    terminology_review_path = artifact_dir / "terminology_review.json"
    if terminology_review_path.exists():
        paths["terminology_review_path"] = str(terminology_review_path)
    terminology_diffs_path = artifact_dir / "terminology_diffs.csv"
    if terminology_diffs_path.exists():
        paths["terminology_diffs_path"] = str(terminology_diffs_path)
    axis_metrics_path = artifact_dir / "axis_metrics.json"
    if axis_metrics_path.exists():
        paths["axis_metrics_path"] = str(axis_metrics_path)
    for key, filename in (
        ("unit_axis_diffs_path", "unit_axis_diffs.csv"),
        ("dose_quantity_diffs_path", "dose_quantity_diffs.csv"),
        ("route_axis_diffs_path", "route_axis_diffs.csv"),
    ):
        artifact_path = artifact_dir / filename
        if artifact_path.exists():
            paths[key] = str(artifact_path)
    return paths


def persist_scored_run_metadata(
    agent_output_dir: str | Path,
    run_metadata: dict[str, Any],
    *,
    benchmark_run_id: str,
    target_table: str,
) -> dict[str, Any]:
    metadata = dict(run_metadata)
    metadata["benchmark_run_id"] = benchmark_run_id

    evaluation = dict(metadata.get("evaluation") or {})
    evaluation[target_table] = build_evaluation_artifact_paths(agent_output_dir, target_table)
    metadata["evaluation"] = evaluation

    write_run_metadata(agent_output_dir, metadata)
    return metadata


def write_run_metadata(agent_output_dir: str | Path, metadata: dict[str, Any]) -> None:
    output_dir = Path(agent_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "run_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
        handle.write("\n")


def score_saved_run(
    agent_output_dir: str | Path,
    *,
    benchmark_run_id: str | None = None,
    target_root: str | Path | None = None,
    canonical_root: str | Path | None = None,
    ground_truth_root: str | Path | None = None,
    target_schema_path: str | Path | None = None,
    exceptions_path: str | Path | None = None,
    judge_responder: Any | None = None,
    judge_model: str | None = None,
) -> dict[str, Any]:
    from src.eval.registry import resolve as resolve_table_spec
    from src.eval.runner import GenericTableRunner

    run_metadata = load_run_metadata(agent_output_dir)
    target_table = validate_scored_target_table(run_metadata)
    resolved_benchmark_run_id = resolve_benchmark_run_id(run_metadata, benchmark_run_id)

    spec = resolve_table_spec(target_table)
    result = GenericTableRunner().run(
        agent_output_dir,
        spec,
        benchmark_run_id=resolved_benchmark_run_id,
        target_root=target_root,
        canonical_root=canonical_root,
        ground_truth_root=ground_truth_root,
        target_schema_path=target_schema_path,
        exceptions_path=exceptions_path,
        judge_responder=judge_responder,
        judge_model=judge_model,
    )

    return {
        "target_table": target_table,
        "benchmark_run_id": resolved_benchmark_run_id,
        "artifact_paths": build_evaluation_artifact_paths(agent_output_dir, target_table),
        "metrics": result["metrics"],
    }
