from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.eval.saved_run import score_saved_run


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Score one saved ETL-agent run against deterministic benchmark truth."
    )
    parser.add_argument(
        "--agent-output-dir",
        type=Path,
        required=True,
        help="Path to one saved agent output directory containing run_metadata.json",
    )
    parser.add_argument(
        "--benchmark-run-id",
        default=None,
        help="Benchmark dataset/export run ID. Overrides run_metadata.json when provided.",
    )
    parser.add_argument(
        "--target-root",
        type=Path,
        default=Path("data/target"),
        help="Base directory for deterministic target truth (default: data/target)",
    )
    parser.add_argument(
        "--canonical-root",
        type=Path,
        default=Path("data/canonical"),
        help="Base directory for canonical truth tables (default: data/canonical)",
    )
    parser.add_argument(
        "--target-schema-path",
        type=Path,
        default=None,
        help="Optional override for target_schemas.yaml",
    )
    parser.add_argument(
        "--exceptions-path",
        type=Path,
        default=None,
        help="Optional override for scoring_exceptions.yaml",
    )

    args = parser.parse_args(argv)
    result = score_saved_run(
        agent_output_dir=args.agent_output_dir,
        benchmark_run_id=args.benchmark_run_id,
        target_root=args.target_root,
        canonical_root=args.canonical_root,
        target_schema_path=args.target_schema_path,
        exceptions_path=args.exceptions_path,
    )

    summary = {
        "target_table": result["target_table"],
        "benchmark_run_id": result["benchmark_run_id"],
        "artifact_paths": result["artifact_paths"],
        "metrics": {
            key: result["metrics"][key]
            for key in (
                "row_count_expected",
                "row_count_actual",
                "missing_pk_count",
                "unexpected_pk_count",
                "exact_match_rate",
                "accepted_match_rate",
            )
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
