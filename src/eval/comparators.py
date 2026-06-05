from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable

from src.utils.helpers import format_dt, is_null, parse_dt

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class ComparisonResult:
    truth_value: str | None
    agent_value: str | None
    exact_match: bool


def compare_values(
    truth_value: Any,
    agent_value: Any,
    mode: str,
    *,
    equivalents: Iterable[Any] | None = None,
) -> ComparisonResult:
    if mode == "pk_exact":
        return _compare_nullable_ints(truth_value, agent_value)
    if mode == "fk_exact_nullable":
        return _compare_nullable_ints(truth_value, agent_value)
    if mode == "integer_exact_nullable":
        return _compare_nullable_ints(truth_value, agent_value)
    if mode == "date_exact":
        return _compare_normalized(truth_value, agent_value, normalize_date)
    if mode == "datetime_exact":
        return _compare_normalized(truth_value, agent_value, normalize_datetime)
    if mode == "datetime_minute_exact":
        return _compare_normalized(truth_value, agent_value, normalize_datetime_minute)
    if mode == "decimal_exact_nullable":
        return _compare_normalized(truth_value, agent_value, normalize_decimal)
    if mode == "string_normalized":
        return _compare_normalized(truth_value, agent_value, normalize_string)
    if mode == "terminology_equivalent":
        return _compare_terminology_equivalent(
            truth_value,
            agent_value,
            equivalents=equivalents,
        )
    if mode == "review_only":
        return _compare_normalized(truth_value, agent_value, normalize_string)
    raise ValueError(f"Unsupported comparison mode: {mode!r}")


def normalize_int(value: Any) -> str | None:
    if is_null(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = Decimal(text)
    except InvalidOperation:
        return None
    if parsed != parsed.to_integral_value():
        return None
    return str(int(parsed))


def normalize_date(value: Any) -> str | None:
    if is_null(value):
        return None
    parsed = parse_dt(value)
    if parsed is None:
        return None
    return parsed.date().isoformat()


def normalize_datetime(value: Any) -> str | None:
    if is_null(value):
        return None
    parsed = parse_dt(value)
    if parsed is None:
        return None
    return format_dt(parsed)


def normalize_datetime_minute(value: Any) -> str | None:
    normalized = normalize_datetime(value)
    if normalized is None:
        return None
    return normalized[:16]


def normalize_decimal(value: Any) -> str | None:
    if is_null(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = Decimal(text)
    except InvalidOperation:
        return None
    normalized = format(parsed, "f")
    if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
    return normalized or "0"


def normalize_string(value: Any) -> str | None:
    if is_null(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    return _WHITESPACE_RE.sub(" ", text).lower()


def _compare_nullable_ints(truth_value: Any, agent_value: Any) -> ComparisonResult:
    return _compare_normalized(truth_value, agent_value, normalize_int)


def _compare_normalized(truth_value: Any, agent_value: Any, normalizer) -> ComparisonResult:
    truth_norm = normalizer(truth_value)
    agent_norm = normalizer(agent_value)
    return ComparisonResult(
        truth_value=truth_norm,
        agent_value=agent_norm,
        exact_match=truth_norm == agent_norm,
    )


def _compare_terminology_equivalent(
    truth_value: Any,
    agent_value: Any,
    *,
    equivalents: Iterable[Any] | None = None,
) -> ComparisonResult:
    truth_norm = normalize_string(truth_value)
    agent_norm = normalize_string(agent_value)
    if truth_norm == agent_norm:
        return ComparisonResult(
            truth_value=truth_norm,
            agent_value=agent_norm,
            exact_match=True,
        )

    normalized_equivalents = {
        value
        for value in (normalize_string(item) for item in equivalents or [])
        if value is not None
    }
    exact_match = (
        truth_norm is not None
        and agent_norm is not None
        and truth_norm in normalized_equivalents
        and agent_norm in normalized_equivalents
    )
    return ComparisonResult(
        truth_value=truth_norm,
        agent_value=agent_norm,
        exact_match=exact_match,
    )
