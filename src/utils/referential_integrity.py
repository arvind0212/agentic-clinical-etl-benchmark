from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class IntegrityViolation:
    table: str
    rule: str
    message: str
    row_index: int | None = None
    column: str | None = None
    details: dict[str, Any] | None = None


def validate_referential_integrity(
    tables: dict[str, Any],
    *,
    schema: dict,
) -> list[IntegrityViolation]:
    violations: list[IntegrityViolation] = []
    violations.extend(validate_primary_keys(tables, schema=schema))
    violations.extend(validate_foreign_keys(tables, schema=schema))
    return violations


def validate_primary_keys(tables: dict[str, Any], *, schema: dict) -> list[IntegrityViolation]:
    import pandas as pd

    violations: list[IntegrityViolation] = []
    schema_tables = schema.get("tables") or {}

    for table_name, df in tables.items():
        table_schema = schema_tables.get(table_name) or {}
        pk = table_schema.get("primary_key")
        if not pk:
            continue
        if pk not in df.columns:
            violations.append(
                IntegrityViolation(
                    table=table_name,
                    rule="pk_missing",
                    message=f"Primary key column '{pk}' is missing.",
                    column=str(pk),
                )
            )
            continue

        series = df[pk]
        null_mask = _null_mask(series)
        if null_mask.any():
            sample = _sample_indices(null_mask)
            violations.append(
                IntegrityViolation(
                    table=table_name,
                    rule="pk_null",
                    message=f"Primary key '{pk}' contains null/empty values.",
                    row_index=sample[0] if sample else None,
                    column=pk,
                    details={"count": int(null_mask.sum()), "sample_row_indices": sample},
                )
            )

        non_null = series[~null_mask]
        dup_mask = non_null.duplicated(keep=False)
        if dup_mask.any():
            sample = _sample_indices(dup_mask)
            violations.append(
                IntegrityViolation(
                    table=table_name,
                    rule="pk_duplicate",
                    message=f"Primary key '{pk}' contains duplicate values.",
                    row_index=sample[0] if sample else None,
                    column=pk,
                    details={"count": int(dup_mask.sum()), "sample_row_indices": sample},
                )
            )

        # Ensure index alignment doesn't get confusing for callers.
        _ = pd  # silence unused import warnings in case of future edits

    return violations


def validate_foreign_keys(tables: dict[str, Any], *, schema: dict) -> list[IntegrityViolation]:
    import pandas as pd

    violations: list[IntegrityViolation] = []
    schema_tables = schema.get("tables") or {}

    # Build PK value sets for referenced tables
    pk_values: dict[tuple[str, str], set[str]] = {}
    for table_name, table_schema in schema_tables.items():
        pk = (table_schema or {}).get("primary_key")
        if not pk:
            continue
        df = tables.get(table_name)
        if df is None or pk not in df.columns:
            continue
        series = df[pk]
        mask = ~_null_mask(series)
        pk_values[(table_name, pk)] = set(series[mask].astype(str).tolist())

    for table_name, df in tables.items():
        table_schema = schema_tables.get(table_name) or {}
        for fk in list(table_schema.get("foreign_keys") or []):
            field = fk.get("field")
            ref = fk.get("references")
            required = fk.get("required", True)
            if not field or not ref:
                violations.append(
                    IntegrityViolation(
                        table=table_name,
                        rule="fk_invalid_spec",
                        message=f"Invalid foreign key spec: {fk}",
                    )
                )
                continue

            if field not in df.columns:
                violations.append(
                    IntegrityViolation(
                        table=table_name,
                        rule="fk_missing_column",
                        message=f"Foreign key column '{field}' is missing.",
                        column=str(field),
                    )
                )
                continue

            ref_table, ref_field = str(ref).split(".", 1)
            allowed = pk_values.get((ref_table, ref_field))
            if allowed is None:
                violations.append(
                    IntegrityViolation(
                        table=table_name,
                        rule="fk_missing_reference",
                        message=f"Referenced key '{ref}' not found in provided tables.",
                        column=str(field),
                        details={"references": ref},
                    )
                )
                continue

            series = df[field]
            null_mask = _null_mask(series)
            if required and null_mask.any():
                sample = _sample_indices(null_mask)
                violations.append(
                    IntegrityViolation(
                        table=table_name,
                        rule="fk_null",
                        message=f"Foreign key '{field}' is required but has null/empty values.",
                        row_index=sample[0] if sample else None,
                        column=field,
                        details={"count": int(null_mask.sum()), "sample_row_indices": sample},
                    )
                )

            present = series[~null_mask].astype(str)
            bad_mask = ~present.isin(allowed)
            if bad_mask.any():
                sample = _sample_indices(bad_mask)
                violations.append(
                    IntegrityViolation(
                        table=table_name,
                        rule="fk_not_found",
                        message=f"Foreign key '{field}' contains values not present in '{ref}'.",
                        row_index=sample[0] if sample else None,
                        column=field,
                        details={"count": int(bad_mask.sum()), "sample_row_indices": sample, "references": ref},
                    )
                )

        _ = pd  # silence unused import warnings in case of future edits

    return violations


def _null_mask(series: Any):
    import pandas as pd

    def _is_null(v: Any) -> bool:
        if isinstance(v, str) and v.strip() == "":
            return True
        return bool(pd.isna(v))

    return series.apply(_is_null)


def _sample_indices(mask: Any, *, limit: int = 5) -> list[int]:
    indices = list(mask[mask].index[:limit])
    return [int(i) for i in indices]

