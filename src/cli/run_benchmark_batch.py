from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from src.cli.run_etl_agent import resolve_output_dir, run_etl_agent
from src.eval.saved_run import score_saved_run

PRIMARY_METRICS = (
    "exact_match_rate",
    "accepted_match_rate",
    "row_count_expected",
    "row_count_actual",
    "missing_pk_count",
    "unexpected_pk_count",
)
REPLICATE_COLUMN_ORDER = (
    "replicate_index",
    "replicate_run_id",
    "status",
    "output_dir",
    "evaluation_artifact_dir",
    *PRIMARY_METRICS,
    "error_type",
    "error_message",
)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be >= 1")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Repeat one ETL benchmark cell across multiple saved-run replicates."
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Path to one noisy source CSV file",
    )
    parser.add_argument(
        "--target-table",
        required=True,
        choices=["person", "visit_occurrence", "measurement", "drug_exposure"],
        help="OMOP target table name",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/agent_output"),
        help="Base output directory (default: data/agent_output)",
    )
    parser.add_argument(
        "--run-id",
        required=True,
        help="Base run identifier for the batch",
    )
    parser.add_argument(
        "--benchmark-run-id",
        required=True,
        help="Benchmark dataset/export run ID used for scoring",
    )
    parser.add_argument(
        "--architecture",
        choices=["a", "b", "c"],
        default="a",
        help="Agent architecture to run (default: a)",
    )
    parser.add_argument(
        "--output-layout",
        choices=["default", "split"],
        default="default",
        help=(
            "Output layout policy. 'default' preserves legacy Architecture A output "
            "paths; 'split' writes to arch_<architecture>/ subdirectories."
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Foundry deployment name (Azure OpenAI or Azure Direct model; "
            "default: env or gpt-5.4)"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed for diverse row sampling (default: 42)",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=10,
        help="Number of diverse sample rows (default: 10)",
    )
    parser.add_argument(
        "--n-repeats",
        type=_positive_int,
        default=3,
        help="Number of replicate runs to execute (default: 3)",
    )
    parser.add_argument(
        "--max-tool-calls",
        type=_positive_int,
        default=40,
        help="Architecture C tool-call cap passed to run_etl_agent (default: 40)",
    )
    parser.add_argument(
        "--wall-clock-s",
        type=_positive_int,
        default=900,
        help="Architecture C wall-clock cap in seconds (default: 900)",
    )
    parser.add_argument(
        "--arch-c-tool-profile",
        choices=["full", "core"],
        default="full",
        help=(
            "Architecture C tool profile passed to run_etl_agent. Use 'core' for "
            "matched benchmarks without web_search/fetch_url (default: full)."
        ),
    )
    parser.add_argument(
        "--canonical-root",
        type=Path,
        default=None,
        help=(
            "Optional canonical benchmark root directory. Passed through to both "
            "the ETL run and scoring when provided."
        ),
    )
    parser.add_argument(
        "--target-root",
        type=Path,
        default=Path("data/target"),
        help="Base directory for deterministic target truth (default: data/target)",
    )
    parser.add_argument(
        "--target-schema-path",
        type=Path,
        default=None,
        help="Optional override for target_schemas.yaml during scoring",
    )
    parser.add_argument(
        "--exceptions-path",
        type=Path,
        default=None,
        help="Optional override for scoring_exceptions.yaml during scoring",
    )
    return parser


def format_replicate_run_id(run_id: str, replicate_index: int, n_repeats: int) -> str:
    width = max(2, len(str(n_repeats)))
    return f"{run_id}-rep{replicate_index:0{width}d}"


def run_benchmark_batch(
    *,
    source: Path,
    target_table: str,
    output: Path = Path("data/agent_output"),
    run_id: str,
    benchmark_run_id: str,
    architecture: str = "a",
    output_layout: str = "default",
    model: str | None = None,
    seed: int = 42,
    n_samples: int = 10,
    n_repeats: int = 3,
    max_tool_calls: int = 40,
    wall_clock_s: int = 900,
    arch_c_tool_profile: str = "full",
    canonical_root: Path | None = None,
    target_root: Path = Path("data/target"),
    target_schema_path: Path | None = None,
    exceptions_path: Path | None = None,
) -> dict[str, Any]:
    if not source.exists():
        raise FileNotFoundError(f"source file not found: {source}")

    batch_output_dir = (
        resolve_output_dir(
            base_output=output,
            run_id=run_id,
            architecture=architecture,
            output_layout=output_layout,
        )
        / "batch"
    )
    batch_output_dir.mkdir(parents=True, exist_ok=True)

    replicate_rows: list[dict[str, Any]] = []
    for replicate_index in range(1, n_repeats + 1):
        replicate_run_id = format_replicate_run_id(run_id, replicate_index, n_repeats)
        replicate_output_dir = resolve_output_dir(
            base_output=output,
            run_id=replicate_run_id,
            architecture=architecture,
            output_layout=output_layout,
        )
        replicate_row: dict[str, Any] = {
            "replicate_index": replicate_index,
            "replicate_run_id": replicate_run_id,
            "status": "failed",
            "output_dir": str(replicate_output_dir),
        }

        try:
            run_etl_agent(
                source=source,
                target_table=target_table,
                output=output,
                run_id=replicate_run_id,
                architecture=architecture,
                benchmark_run_id=benchmark_run_id,
                canonical_root=canonical_root,
                output_layout=output_layout,
                model=model,
                seed=seed,
                n_samples=n_samples,
                max_tool_calls=max_tool_calls,
                wall_clock_s=wall_clock_s,
                arch_c_tool_profile=arch_c_tool_profile,
            )
            score_result = score_saved_run(
                agent_output_dir=replicate_output_dir,
                benchmark_run_id=benchmark_run_id,
                target_root=target_root,
                canonical_root=canonical_root,
                target_schema_path=target_schema_path,
                exceptions_path=exceptions_path,
            )
        except Exception as exc:
            replicate_row["error_type"] = type(exc).__name__
            replicate_row["error_message"] = str(exc)
        else:
            replicate_row["status"] = "ok"
            replicate_row["evaluation_artifact_dir"] = score_result["artifact_paths"]["artifact_dir"]
            replicate_row.update(_extract_replicate_metrics(score_result))

        replicate_rows.append(replicate_row)

    replicates_path = batch_output_dir / "replicates.csv"
    summary_path = batch_output_dir / "summary.csv"
    summary_json_path = batch_output_dir / "summary.json"

    _write_replicates_csv(replicate_rows, replicates_path)
    aggregate_values = aggregate_metrics(replicate_rows)
    _write_summary_csv(aggregate_values, summary_path)

    summary_payload = {
        "run_id": run_id,
        "benchmark_run_id": benchmark_run_id,
        "target_table": target_table,
        "architecture": architecture,
        "output_layout": output_layout,
        "arch_c_tool_profile": arch_c_tool_profile,
        "source_file": str(source),
        "batch_output_dir": str(batch_output_dir),
        "n_repeats_requested": n_repeats,
        "n_successful_replicates": sum(1 for row in replicate_rows if row["status"] == "ok"),
        "n_failed_replicates": sum(1 for row in replicate_rows if row["status"] != "ok"),
        "replicates_csv": str(replicates_path),
        "summary_csv": str(summary_path),
        "aggregate_metrics": aggregate_values,
        "replicates": [
            {
                "replicate_index": row["replicate_index"],
                "replicate_run_id": row["replicate_run_id"],
                "status": row["status"],
                "output_dir": row["output_dir"],
            }
            for row in replicate_rows
        ],
    }
    with summary_json_path.open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2)
        handle.write("\n")

    if summary_payload["n_successful_replicates"] == 0:
        raise RuntimeError(
            "Benchmark batch completed with no successful scored replicates. "
            f"See {replicates_path} for failure details."
        )

    return summary_payload


def aggregate_metrics(replicate_rows: list[dict[str, Any]]) -> dict[str, dict[str, float | int]]:
    metric_values: dict[str, list[float]] = {}
    for row in replicate_rows:
        if row.get("status") != "ok":
            continue
        for key, value in row.items():
            if key in {"replicate_index"}:
                continue
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)):
                metric_values.setdefault(key, []).append(float(value))

    aggregates: dict[str, dict[str, float | int]] = {}
    for metric in sorted(metric_values):
        values = metric_values[metric]
        std = statistics.stdev(values) if len(values) >= 2 else 0.0
        aggregates[metric] = {
            "mean": statistics.mean(values),
            "std": std,
            "n": len(values),
        }
    return aggregates


def _extract_replicate_metrics(score_result: dict[str, Any]) -> dict[str, Any]:
    metrics = score_result["metrics"]
    extracted = {
        metric_name: metrics[metric_name]
        for metric_name in PRIMARY_METRICS
        if metric_name in metrics
    }
    extracted.update(
        {
            metric_name: metric_value
            for metric_name, metric_value in sorted(metrics.items())
            if metric_name not in extracted
            and not isinstance(metric_value, bool)
            and isinstance(metric_value, (int, float))
        }
    )
    extracted.update(_load_flat_axis_metrics(score_result))
    return extracted


def _load_flat_axis_metrics(score_result: dict[str, Any]) -> dict[str, float]:
    axis_metrics_path = score_result.get("artifact_paths", {}).get("axis_metrics_path")
    if not axis_metrics_path:
        return {}
    with Path(axis_metrics_path).open("r", encoding="utf-8") as handle:
        axis_metrics = json.load(handle)
    return _flatten_numeric_mapping(axis_metrics)


def _flatten_numeric_mapping(
    values: dict[str, Any],
    *,
    prefix: str = "",
) -> dict[str, float]:
    flattened: dict[str, float] = {}
    for key, value in values.items():
        full_key = f"{prefix}__{key}" if prefix else key
        if isinstance(value, dict):
            flattened.update(_flatten_numeric_mapping(value, prefix=full_key))
            continue
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            flattened[full_key] = float(value)
    return flattened


def _write_replicates_csv(replicate_rows: list[dict[str, Any]], path: Path) -> None:
    extra_columns = sorted(
        {
            key
            for row in replicate_rows
            for key in row
            if key not in REPLICATE_COLUMN_ORDER
        }
    )
    columns = [*REPLICATE_COLUMN_ORDER, *extra_columns]
    frame = pd.DataFrame(replicate_rows)
    if frame.empty:
        frame = pd.DataFrame(columns=columns)
    else:
        frame = frame.reindex(columns=columns)
    frame.to_csv(path, index=False)


def _write_summary_csv(
    aggregate_values: dict[str, dict[str, float | int]],
    path: Path,
) -> None:
    rows = [
        {
            "metric": metric,
            "mean": values["mean"],
            "std": values["std"],
            "n": values["n"],
        }
        for metric, values in sorted(aggregate_values.items())
    ]
    pd.DataFrame(rows, columns=["metric", "mean", "std", "n"]).to_csv(path, index=False)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        summary = run_benchmark_batch(
            source=args.source,
            target_table=args.target_table,
            output=args.output,
            run_id=args.run_id,
            benchmark_run_id=args.benchmark_run_id,
            architecture=args.architecture,
            output_layout=args.output_layout,
            model=args.model,
            seed=args.seed,
            n_samples=args.n_samples,
            n_repeats=args.n_repeats,
            max_tool_calls=args.max_tool_calls,
            wall_clock_s=args.wall_clock_s,
            arch_c_tool_profile=args.arch_c_tool_profile,
            canonical_root=args.canonical_root,
            target_root=args.target_root,
            target_schema_path=args.target_schema_path,
            exceptions_path=args.exceptions_path,
        )
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    print("\n=== Benchmark Batch Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
