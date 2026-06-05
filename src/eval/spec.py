from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from src.eval.core import FieldSpec
from src.utils.config import resolve_from_root

DEFAULT_TABLE_SPECS_PATH = Path("configs/eval/table_specs.yaml")

# Comparator modes accepted by TableEvaluationSpec.load(). Mirrors the if/elif
# chain in src.eval.comparators.compare_values; kept inline so spec validation
# does not require importing every comparator implementation.
_COMPARATOR_MODES = frozenset(
    {
        "pk_exact",
        "fk_exact_nullable",
        "integer_exact_nullable",
        "date_exact",
        "datetime_exact",
        "datetime_minute_exact",
        "decimal_exact_nullable",
        "string_normalized",
        "terminology_equivalent",
        "review_only",
    }
)


@dataclass(frozen=True)
class CanonicalSpec:
    file: str
    surrogate_source_column: str


@dataclass(frozen=True)
class FKReference:
    truth_file: str
    column: str


@dataclass(frozen=True)
class FieldEntry:
    name: str
    mode: str
    scored: bool
    axes: tuple[str, ...]


@dataclass(frozen=True)
class AxisBuilderSpec:
    id: str
    output_key: str
    options: Mapping[str, Any]


@dataclass(frozen=True)
class JudgeReviewSpec:
    enabled: bool
    requires: tuple[str, ...]
    mapping_spec_artifact: str | None


@dataclass(frozen=True)
class TableEvaluationSpec:
    table: str
    pk_field: str
    truth_file: str
    agent_file: str
    canonical: CanonicalSpec | None
    fk_references: Mapping[str, FKReference]
    fields: tuple[FieldEntry, ...]
    axis_builders: tuple[AxisBuilderSpec, ...]
    judge_review: JudgeReviewSpec | None

    @classmethod
    def load(cls, table: str, path: str | Path | None = None) -> "TableEvaluationSpec":
        document = _load_specs_document(path)
        try:
            entry = document["tables"][table]
        except KeyError as exc:
            known = ", ".join(sorted(document.get("tables", {}))) or "<none>"
            raise KeyError(
                f"Unknown table {table!r} in table_specs. Registered: {known}"
            ) from exc
        return _spec_from_dict(table, entry)

    def scored_field_specs(self) -> list[FieldSpec]:
        return [
            FieldSpec(f.name, f.mode, "scored" if f.scored else "review_only")
            for f in self.fields
            if f.scored
        ] + [
            FieldSpec(f.name, f.mode, "review_only")
            for f in self.fields
            if not f.scored
        ]

    def fields_in_axis(self, axis_id: str) -> tuple[str, ...]:
        return tuple(f.name for f in self.fields if axis_id in f.axes)


def load_specs_document(path: str | Path | None = None) -> dict[str, Any]:
    return _load_specs_document(path)


def registered_table_names(path: str | Path | None = None) -> tuple[str, ...]:
    document = _load_specs_document(path)
    return tuple(sorted(document.get("tables", {})))


def _load_specs_document(path: str | Path | None) -> dict[str, Any]:
    resolved = resolve_from_root(Path(path or DEFAULT_TABLE_SPECS_PATH))
    if not resolved.exists():
        raise FileNotFoundError(f"Missing table_specs.yaml: {resolved}")
    with resolved.open("r", encoding="utf-8") as handle:
        document = yaml.safe_load(handle) or {}
    if not isinstance(document, dict) or "tables" not in document:
        raise ValueError(
            f"table_specs document at {resolved} must be a mapping with a 'tables' key."
        )
    return document


def _spec_from_dict(table: str, entry: Mapping[str, Any]) -> TableEvaluationSpec:
    pk_field = _required_str(entry, "pk_field", table)
    truth_file = _required_str(entry, "truth_file", table)
    agent_file = _required_str(entry, "agent_file", table)

    canonical = None
    raw_canonical = entry.get("canonical")
    if raw_canonical:
        canonical = CanonicalSpec(
            file=str(raw_canonical["file"]),
            surrogate_source_column=str(raw_canonical["surrogate_source_column"]),
        )

    fk_references = {
        str(name): FKReference(
            truth_file=str(payload["truth_file"]),
            column=str(payload["column"]),
        )
        for name, payload in (entry.get("fk_references") or {}).items()
    }

    fields = tuple(
        FieldEntry(
            name=str(f["name"]),
            mode=str(f["mode"]),
            scored=bool(f.get("scored", True)),
            axes=tuple(str(a) for a in (f.get("axes") or ())),
        )
        for f in (entry.get("fields") or ())
    )
    if not fields:
        raise ValueError(f"Table {table!r} declares no fields.")

    field_names = {f.name for f in fields}

    for f in fields:
        if f.mode not in _COMPARATOR_MODES:
            raise ValueError(
                f"Table {table!r} field {f.name!r} declares unknown comparator "
                f"mode {f.mode!r}. Known: {sorted(_COMPARATOR_MODES)}"
            )

    axis_builders_raw = entry.get("axis_builders") or ()
    axis_builders = tuple(
        AxisBuilderSpec(
            id=str(b["id"]),
            output_key=str(b.get("output_key", b["id"])),
            options=dict(b.get("options") or {}),
        )
        for b in axis_builders_raw
    )

    seen_keys: set[str] = set()
    for builder in axis_builders:
        if builder.output_key in seen_keys:
            raise ValueError(
                f"Table {table!r} declares duplicate axis output_key "
                f"{builder.output_key!r}."
            )
        seen_keys.add(builder.output_key)

    _validate_axis_builders(table, axis_builders, field_names)

    judge_review_spec = None
    raw_judge = entry.get("judge_review")
    if raw_judge is not None:
        judge_review_spec = JudgeReviewSpec(
            enabled=bool(raw_judge.get("enabled", False)),
            requires=tuple(str(r) for r in (raw_judge.get("requires") or ())),
            mapping_spec_artifact=(
                str(raw_judge["mapping_spec_artifact"])
                if raw_judge.get("mapping_spec_artifact")
                else None
            ),
        )

    return TableEvaluationSpec(
        table=table,
        pk_field=pk_field,
        truth_file=truth_file,
        agent_file=agent_file,
        canonical=canonical,
        fk_references=fk_references,
        fields=fields,
        axis_builders=axis_builders,
        judge_review=judge_review_spec,
    )


def _validate_axis_builders(
    table: str,
    axis_builders: tuple[AxisBuilderSpec, ...],
    field_names: set[str],
) -> None:
    # Lazy import: AXIS_REGISTRY also imports TableEvaluationSpec via builders.
    from src.eval.axes.registry import AXIS_REGISTRY

    for builder in axis_builders:
        if builder.id not in AXIS_REGISTRY:
            known = ", ".join(sorted(AXIS_REGISTRY)) or "<none>"
            raise ValueError(
                f"Table {table!r} references unknown axis builder {builder.id!r}. "
                f"Registered: {known}"
            )
        chosen_code_field = builder.options.get("chosen_code_field") if builder.options else None
        if chosen_code_field and chosen_code_field not in field_names:
            raise ValueError(
                f"Table {table!r} axis {builder.id!r} declares chosen_code_field "
                f"{chosen_code_field!r} which is not declared in the fields block."
            )


def _required_str(entry: Mapping[str, Any], key: str, table: str) -> str:
    value = entry.get(key)
    if not value:
        raise ValueError(f"Table {table!r} missing required key {key!r}.")
    return str(value)
