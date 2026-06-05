"""CLI entry point for the LLM-based ETL agent.

Usage:
    .venv/bin/python -m src.cli.run_etl_agent \
        --source data/noisy/expanded-run/L1+L2/L1+L2_lab_result.csv \
        --target-table measurement \
        --output data/agent_output \
        --run-id expanded-run \
        --architecture a
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from src.agent.llm_client import load_env, resolve_model_deployment
from src.agent.usage import LLMUsageCollector
from src.eval.saved_run import write_run_metadata as _write_run_metadata


def run_etl_agent(
    *,
    source: Path,
    target_table: str,
    output: Path = Path("data/agent_output"),
    run_id: str,
    architecture: str = "a",
    benchmark_run_id: str | None = None,
    canonical_root: Path | None = None,
    output_layout: str = "default",
    model: str | None = None,
    seed: int = 42,
    n_samples: int = 10,
    max_tool_calls: int = 40,
    wall_clock_s: int = 900,
    arch_c_tool_profile: str = "full",
) -> dict[str, Any]:
    if not source.exists():
        raise FileNotFoundError(f"source file not found: {source}")

    load_env()
    deployment = resolve_model_deployment(model)
    usage_collector = LLMUsageCollector(model_deployment=deployment)

    output_dir = resolve_output_dir(
        base_output=output,
        run_id=run_id,
        architecture=architecture,
        output_layout=output_layout,
    )
    metadata = {
        "architecture": architecture,
        "run_id": run_id,
        "target_table": target_table,
        "source_file": str(source),
        "output_dir": str(output_dir),
        "output_layout": output_layout,
        "status": "failed",
        "model_deployment": deployment,
    }
    if architecture == "c":
        metadata["arch_c_tool_profile"] = arch_c_tool_profile
    if benchmark_run_id is not None:
        metadata["benchmark_run_id"] = benchmark_run_id
    if canonical_root is not None:
        metadata["canonical_root"] = str(canonical_root)

    try:
        if architecture == "a":
            from src.agent.runner import run_single_table

            summary = run_single_table(
                source_csv=source,
                target_table=target_table,
                output_dir=output_dir,
                seed=seed,
                n_samples=n_samples,
                model=model,
                benchmark_run_id=benchmark_run_id,
                canonical_root=canonical_root,
                usage_collector=usage_collector,
            )
        elif architecture == "b":
            from src.agent.arch_b.runner import run_single_table_arch_b

            summary = run_single_table_arch_b(
                source_csv=source,
                target_table=target_table,
                output_dir=output_dir,
                seed=seed,
                n_samples=n_samples,
                model=model,
                benchmark_run_id=benchmark_run_id,
                canonical_root=canonical_root,
                usage_collector=usage_collector,
            )
        else:
            from src.agent.arch_c.runner import run_single_table_arch_c

            summary = run_single_table_arch_c(
                source_csv=source,
                target_table=target_table,
                output_dir=output_dir,
                seed=seed,
                n_samples=n_samples,
                model=model,
                benchmark_run_id=benchmark_run_id,
                canonical_root=canonical_root,
                max_tool_calls=max_tool_calls,
                wall_clock_s=wall_clock_s,
                arch_c_tool_profile=arch_c_tool_profile,
                usage_collector=usage_collector,
            )
    except Exception as exc:
        metadata["error_type"] = type(exc).__name__
        metadata["error"] = str(exc)
        metadata["llm_usage"] = usage_collector.to_metadata()
        _write_run_metadata(output_dir, metadata)
        raise

    metadata["status"] = "ok"
    metadata.update(summary)
    metadata["llm_usage"] = usage_collector.to_metadata()
    _write_run_metadata(output_dir, metadata)
    return metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run LLM-based ETL agent: noisy CSV → OMOP CDM table"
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
        help="Run identifier (used as subdirectory name)",
    )
    parser.add_argument(
        "--architecture",
        choices=["a", "b", "c"],
        default="a",
        help="Agent architecture to run (default: a)",
    )
    parser.add_argument(
        "--benchmark-run-id",
        default=None,
        help=(
            "Benchmark dataset/export run ID for later scoring. "
            "When provided, it is persisted in run_metadata.json."
        ),
    )
    parser.add_argument(
        "--canonical-root",
        type=Path,
        default=None,
        help=(
            "Optional canonical benchmark root directory. Used with --benchmark-run-id "
            "to load authoritative surrogate FK maps (default: data/canonical)."
        ),
    )
    parser.add_argument(
        "--output-layout",
        choices=["default", "split"],
        default="default",
        help=(
            "Output layout policy. 'default' preserves legacy Architecture A output "
            "paths; 'split' writes to arch_a/ or arch_b/ subdirectories."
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
        "--max-tool-calls",
        type=int,
        default=40,
        help="Architecture C tool-call cap (default: 40)",
    )
    parser.add_argument(
        "--wall-clock-s",
        type=int,
        default=900,
        help="Architecture C wall-clock cap in seconds (default: 900)",
    )
    parser.add_argument(
        "--arch-c-tool-profile",
        choices=["full", "core"],
        default="full",
        help=(
            "Architecture C tool profile. 'full' preserves the existing web-enabled "
            "surface; 'core' excludes web_search and fetch_url for matched benchmarks "
            "(default: full)."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        metadata = run_etl_agent(
            source=args.source,
            target_table=args.target_table,
            output=args.output,
            run_id=args.run_id,
            architecture=args.architecture,
            benchmark_run_id=args.benchmark_run_id,
            canonical_root=args.canonical_root,
            output_layout=args.output_layout,
            model=args.model,
            seed=args.seed,
            n_samples=args.n_samples,
            max_tool_calls=args.max_tool_calls,
            wall_clock_s=args.wall_clock_s,
            arch_c_tool_profile=args.arch_c_tool_profile,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    print("\n=== ETL Agent Summary ===")
    print(json.dumps(metadata, indent=2))


def resolve_output_dir(
    *,
    base_output: Path,
    run_id: str,
    architecture: str,
    output_layout: str,
) -> Path:
    root = base_output / run_id
    if output_layout == "split":
        return root / f"arch_{architecture}"
    if architecture in {"b", "c"}:
        return root / f"arch_{architecture}"
    return root


def _resolve_output_dir(
    *,
    base_output: Path,
    run_id: str,
    architecture: str,
    output_layout: str,
) -> Path:
    return resolve_output_dir(
        base_output=base_output,
        run_id=run_id,
        architecture=architecture,
        output_layout=output_layout,
    )


if __name__ == "__main__":
    main()
