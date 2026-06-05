"""Post-hoc cost estimation from saved LLM token usage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


def compute_cost(llm_usage: dict[str, Any] | None, pricing: dict[str, Any]) -> dict[str, Any]:
    """Compute estimated cost from a saved run's token usage and pricing config."""
    if not llm_usage:
        return {"cost_status": "missing_usage"}

    deployment = str(llm_usage.get("model_deployment") or "").strip()
    if not deployment:
        return {"cost_status": "missing_deployment"}

    deployment_pricing = (pricing.get("deployments") or {}).get(deployment)
    if not deployment_pricing:
        return {"cost_status": "missing_price", "model_deployment": deployment}

    input_rate = deployment_pricing.get("input_per_1k")
    cached_input_rate = deployment_pricing.get("cached_input_per_1k")
    output_rate = deployment_pricing.get("output_per_1k")
    if input_rate is None or cached_input_rate is None or output_rate is None:
        return {"cost_status": "missing_price", "model_deployment": deployment}

    input_tokens = _int_or_zero(llm_usage.get("input_tokens"))
    cached_input_tokens = _int_or_zero(llm_usage.get("cached_input_tokens"))
    uncached_input_tokens = _int_or_zero(
        llm_usage.get("uncached_input_tokens", max(input_tokens - cached_input_tokens, 0))
    )
    output_tokens = _int_or_zero(llm_usage.get("output_tokens"))

    uncached_input_usd = uncached_input_tokens / 1000 * float(input_rate)
    cached_input_usd = cached_input_tokens / 1000 * float(cached_input_rate)
    output_usd = output_tokens / 1000 * float(output_rate)

    return {
        "cost_status": "ok",
        "model_deployment": deployment,
        "currency": pricing.get("currency", "USD"),
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_input_tokens,
        "uncached_input_tokens": uncached_input_tokens,
        "output_tokens": output_tokens,
        "uncached_input_usd": uncached_input_usd,
        "cached_input_usd": cached_input_usd,
        "output_usd": output_usd,
        "total_usd": uncached_input_usd + cached_input_usd + output_usd,
    }


def load_pricing(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_run_metadata(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Estimate saved-run LLM cost from run_metadata.json token usage."
    )
    parser.add_argument(
        "--run-metadata",
        type=Path,
        required=True,
        help="Path to a saved run_metadata.json file.",
    )
    parser.add_argument(
        "--pricing",
        type=Path,
        required=True,
        help="Path to model_pricing.yaml.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    metadata = load_run_metadata(args.run_metadata)
    pricing = load_pricing(args.pricing)
    print(json.dumps(compute_cost(metadata.get("llm_usage"), pricing), indent=2))


def _int_or_zero(value: Any) -> int:
    if value is None:
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


if __name__ == "__main__":
    main()
