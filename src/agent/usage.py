"""LLM token-usage collection for saved benchmark runs."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


def extract_usage(response: Any) -> dict[str, Any]:
    """Normalize provider token usage from an SDK object or dict response."""
    usage = _get(response, "usage")
    if usage is None:
        return _empty_usage(usage_reported=False, cached_input_tokens_reported=False)

    input_tokens = _int_or_zero(_first_present(usage, "prompt_tokens", "input_tokens"))
    output_tokens = _int_or_zero(_first_present(usage, "completion_tokens", "output_tokens"))
    total = _first_present(usage, "total_tokens")
    total_tokens = _int_or_zero(total) if total is not None else input_tokens + output_tokens

    prompt_details = _first_present(usage, "prompt_tokens_details", "input_tokens_details")
    cached_raw = _get(prompt_details, "cached_tokens") if prompt_details is not None else None
    cached_reported = cached_raw is not None
    cached_input_tokens = _int_or_zero(cached_raw)
    uncached_input_tokens = max(input_tokens - cached_input_tokens, 0)

    return {
        "usage_reported": True,
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_input_tokens,
        "cached_input_tokens_reported": cached_reported,
        "uncached_input_tokens": uncached_input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def merge_usage_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate normalized per-turn usage rows."""
    totals = {
        "turns": len(rows),
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "cached_input_tokens_reported": False,
        "uncached_input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "usage_reported_turns": 0,
        "usage_missing_turns": 0,
    }
    for row in rows:
        usage_reported = bool(row.get("usage_reported"))
        if usage_reported:
            totals["usage_reported_turns"] += 1
        else:
            totals["usage_missing_turns"] += 1
        totals["input_tokens"] += _int_or_zero(row.get("input_tokens"))
        totals["cached_input_tokens"] += _int_or_zero(row.get("cached_input_tokens"))
        totals["cached_input_tokens_reported"] = bool(
            totals["cached_input_tokens_reported"]
            or row.get("cached_input_tokens_reported")
        )
        totals["uncached_input_tokens"] += _int_or_zero(row.get("uncached_input_tokens"))
        totals["output_tokens"] += _int_or_zero(row.get("output_tokens"))
        totals["total_tokens"] += _int_or_zero(row.get("total_tokens"))
    return totals


class LLMUsageCollector:
    """Collect per-turn model usage for one saved ETL run."""

    def __init__(
        self,
        *,
        model_deployment: str,
        provider: str = "azure_openai",
    ) -> None:
        self.model_deployment = model_deployment
        self.provider = provider
        self._rows: list[dict[str, Any]] = []

    def record_response(
        self,
        response: Any,
        *,
        call_kind: str,
        turn_index: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        usage = extract_usage(response)
        row = {
            "turn_index": turn_index if turn_index is not None else len(self._rows) + 1,
            "call_kind": call_kind,
            **usage,
        }
        if extra:
            row.update(extra)
        self._rows.append(row)

    def to_metadata(self) -> dict[str, Any]:
        rows = deepcopy(self._rows)
        aggregate = merge_usage_rows(rows)
        return {
            "schema_version": 1,
            "provider": self.provider,
            "model_deployment": self.model_deployment,
            **aggregate,
            "per_turn": rows,
        }


def _empty_usage(
    *,
    usage_reported: bool,
    cached_input_tokens_reported: bool,
) -> dict[str, Any]:
    return {
        "usage_reported": usage_reported,
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "cached_input_tokens_reported": cached_input_tokens_reported,
        "uncached_input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }


def _first_present(obj: Any, *keys: str) -> Any:
    for key in keys:
        value = _get(obj, key)
        if value is not None:
            return value
    return None


def _get(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _int_or_zero(value: Any) -> int:
    if value is None:
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0
