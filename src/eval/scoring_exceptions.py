from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import yaml

from src.eval.comparators import normalize_date, normalize_datetime
from src.utils.config import project_root
from src.utils.helpers import is_null


@dataclass(frozen=True)
class ScoringException:
    table: str
    field: str
    rule_id: str
    enabled: bool
    rationale: str


ExceptionRule = Callable[[Any, dict[str, Any] | None], str | None]


def load_scoring_exceptions(
    path: Path | None = None,
    *,
    table: str | None = None,
    include_disabled: bool = False,
) -> list[ScoringException]:
    config_path = path or (
        project_root() / "configs" / "eval" / "scoring_exceptions.yaml"
    )
    with config_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}

    rows = payload.get("exceptions", [])
    if not isinstance(rows, list):
        raise ValueError("scoring_exceptions.yaml must contain an 'exceptions' list")

    loaded: list[ScoringException] = []
    for raw in rows:
        if not isinstance(raw, dict):
            raise ValueError("Each scoring exception entry must be a mapping")
        exception = ScoringException(
            table=str(raw.get("table", "")).strip(),
            field=str(raw.get("field", "")).strip(),
            rule_id=str(raw.get("rule_id", "")).strip(),
            enabled=bool(raw.get("enabled", False)),
            rationale=str(raw.get("rationale", "")).strip(),
        )
        _validate_exception(exception)
        if table is not None and exception.table != table:
            continue
        if include_disabled or exception.enabled:
            loaded.append(exception)
    return loaded


def group_exceptions_by_field(
    exceptions: list[ScoringException],
) -> dict[str, list[ScoringException]]:
    grouped: dict[str, list[ScoringException]] = {}
    for exception in exceptions:
        grouped.setdefault(exception.field, []).append(exception)
    return grouped


def apply_exception_rule(
    exception: ScoringException,
    *,
    agent_value: Any,
    canonical_row: dict[str, Any] | None,
) -> str | None:
    handler = _RULES[exception.rule_id]
    return handler(agent_value, canonical_row)


def _validate_exception(exception: ScoringException) -> None:
    if not exception.table:
        raise ValueError("Scoring exception is missing 'table'")
    if not exception.field:
        raise ValueError("Scoring exception is missing 'field'")
    if exception.rule_id not in _RULES:
        raise ValueError(f"Unsupported scoring exception rule_id: {exception.rule_id!r}")
    if not exception.rationale:
        raise ValueError("Scoring exception is missing 'rationale'")


def _measurement_datetime_from_result_datetime(
    agent_value: Any,
    canonical_row: dict[str, Any] | None,
) -> str | None:
    if canonical_row is None:
        return None
    accepted = normalize_datetime(canonical_row.get("result_datetime"))
    if accepted is None:
        return None
    if normalize_datetime(agent_value) == accepted:
        return accepted
    return None


def _measurement_date_from_result_datetime(
    agent_value: Any,
    canonical_row: dict[str, Any] | None,
) -> str | None:
    if canonical_row is None:
        return None
    accepted = normalize_date(canonical_row.get("result_datetime"))
    if accepted is None:
        return None
    if normalize_date(agent_value) == accepted:
        return accepted
    return None


def _drug_exposure_end_date_from_start_date_when_stop_missing(
    agent_value: Any,
    canonical_row: dict[str, Any] | None,
) -> str | None:
    if canonical_row is None:
        return None
    if not is_null(canonical_row.get("stop_datetime")):
        return None
    accepted = normalize_date(canonical_row.get("start_datetime"))
    if accepted is None:
        return None
    if normalize_date(agent_value) == accepted:
        return accepted
    return None


_RULES: dict[str, ExceptionRule] = {
    "measurement_datetime_from_result_datetime": _measurement_datetime_from_result_datetime,
    "measurement_date_from_result_datetime": _measurement_date_from_result_datetime,
    "drug_exposure_end_date_from_start_date_when_stop_missing": (
        _drug_exposure_end_date_from_start_date_when_stop_missing
    ),
}
