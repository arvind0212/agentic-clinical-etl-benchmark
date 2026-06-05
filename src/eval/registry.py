from __future__ import annotations

from pathlib import Path

from src.eval.spec import (
    TableEvaluationSpec,
    load_specs_document,
    registered_table_names,
)

_SPEC_CACHE: dict[str, TableEvaluationSpec] = {}


def resolve(table: str, path: str | Path | None = None) -> TableEvaluationSpec:
    key = f"{table}:{path or ''}"
    if key not in _SPEC_CACHE:
        _SPEC_CACHE[key] = TableEvaluationSpec.load(table, path)
    return _SPEC_CACHE[key]


def registered_tables(path: str | Path | None = None) -> tuple[str, ...]:
    return registered_table_names(path)


def judge_review_tables(path: str | Path | None = None) -> tuple[str, ...]:
    document = load_specs_document(path)
    enabled: list[str] = []
    for name, entry in (document.get("tables") or {}).items():
        judge = entry.get("judge_review") or {}
        if judge.get("enabled"):
            enabled.append(str(name))
    return tuple(sorted(enabled))


def clear_cache() -> None:
    _SPEC_CACHE.clear()


__all__ = [
    "resolve",
    "registered_tables",
    "judge_review_tables",
    "clear_cache",
]
