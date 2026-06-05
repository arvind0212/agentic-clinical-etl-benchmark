from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SchemaViolation:
    table: str
    rule: str
    message: str
    row_index: int | None = None
    columns: list[str] | None = None
    details: dict[str, Any] | None = None


def validate_dataset(tables: dict[str, Any], *, schema: dict) -> list[SchemaViolation]:
    violations: list[SchemaViolation] = []
    for table_name, df in tables.items():
        violations.extend(validate_dataframe(df, table_name=table_name, schema=schema))
    return violations


def validate_dataframe(df: Any, *, table_name: str, schema: dict) -> list[SchemaViolation]:
    import pandas as pd

    table_schema = (schema.get("tables") or {}).get(table_name)
    if table_schema is None:
        return [
            SchemaViolation(
                table=table_name,
                rule="unknown_table",
                message=f"Table '{table_name}' not found in schema.",
            )
        ]

    fields: list[dict[str, Any]] = list(table_schema.get("fields") or [])
    constraints: list[dict[str, Any]] = list(table_schema.get("constraints") or [])
    field_defs: dict[str, dict[str, Any]] = {f["name"]: f for f in fields if "name" in f}

    violations: list[SchemaViolation] = []

    # Column presence
    expected_columns = list(field_defs.keys())
    missing_columns = [c for c in expected_columns if c not in df.columns]
    if missing_columns:
        violations.append(
            SchemaViolation(
                table=table_name,
                rule="missing_column",
                message=f"Missing required columns: {missing_columns}",
                columns=missing_columns,
            )
        )

    # Field checks (required / allowed values / type)
    for field_name, fdef in field_defs.items():
        if field_name not in df.columns:
            continue

        series = df[field_name]
        null_mask = _null_mask(series)

        if bool(fdef.get("required", False)):
            if null_mask.any():
                sample = _sample_indices(null_mask)
                violations.append(
                    SchemaViolation(
                        table=table_name,
                        rule="required_field",
                        message=(
                            f"Field '{field_name}' is required but has {int(null_mask.sum())} null/empty values."
                        ),
                        row_index=sample[0] if sample else None,
                        columns=[field_name],
                        details={"count": int(null_mask.sum()), "sample_row_indices": sample},
                    )
                )

        allowed_values = fdef.get("allowed_values")
        if allowed_values is not None:
            allowed_set = set(allowed_values)
            non_null = ~null_mask
            bad_mask = non_null & ~series.astype(str).isin(allowed_set)
            if bad_mask.any():
                sample = _sample_indices(bad_mask)
                violations.append(
                    SchemaViolation(
                        table=table_name,
                        rule="allowed_values",
                        message=f"Field '{field_name}' contains values outside {sorted(allowed_set)}.",
                        row_index=sample[0] if sample else None,
                        columns=[field_name],
                        details={
                            "count": int(bad_mask.sum()),
                            "sample_row_indices": sample,
                            "allowed_values": sorted(allowed_set),
                        },
                    )
                )

        declared_type = fdef.get("type")
        if declared_type is not None:
            type_bad_mask = _type_invalid_mask(series, declared_type)
            if type_bad_mask.any():
                sample = _sample_indices(type_bad_mask)
                violations.append(
                    SchemaViolation(
                        table=table_name,
                        rule="type",
                        message=f"Field '{field_name}' has values that do not match type '{declared_type}'.",
                        row_index=sample[0] if sample else None,
                        columns=[field_name],
                        details={
                            "count": int(type_bad_mask.sum()),
                            "sample_row_indices": sample,
                            "declared_type": declared_type,
                        },
                    )
                )

    # Constraint checks
    for constraint in constraints:
        if "at_least_one_of" in constraint:
            fields_list = list(constraint["at_least_one_of"] or [])
            missing = [c for c in fields_list if c not in df.columns]
            if missing:
                violations.append(
                    SchemaViolation(
                        table=table_name,
                        rule="constraint_missing_column",
                        message=f"Constraint at_least_one_of references missing columns: {missing}",
                        columns=missing,
                    )
                )
                continue

            all_null = pd.Series(True, index=df.index)
            for c in fields_list:
                all_null &= _null_mask(df[c])

            if all_null.any():
                sample = _sample_indices(all_null)
                violations.append(
                    SchemaViolation(
                        table=table_name,
                        rule="constraint_at_least_one_of",
                        message=f"At least one of {fields_list} must be present.",
                        row_index=sample[0] if sample else None,
                        columns=fields_list,
                        details={"count": int(all_null.sum()), "sample_row_indices": sample},
                    )
                )
            continue

        if "if_present_then_required" in constraint:
            spec = constraint["if_present_then_required"] or {}
            field = spec.get("field")
            required_fields = list(spec.get("required_fields") or [])
            if not field or not required_fields:
                violations.append(
                    SchemaViolation(
                        table=table_name,
                        rule="constraint_invalid_spec",
                        message=f"Invalid if_present_then_required spec: {spec}",
                    )
                )
                continue

            missing = [c for c in [field, *required_fields] if c not in df.columns]
            if missing:
                violations.append(
                    SchemaViolation(
                        table=table_name,
                        rule="constraint_missing_column",
                        message=f"Constraint if_present_then_required references missing columns: {missing}",
                        columns=missing,
                    )
                )
                continue

            field_present = ~_null_mask(df[field])
            missing_required = pd.Series(False, index=df.index)
            for req in required_fields:
                missing_required |= _null_mask(df[req])

            bad = field_present & missing_required
            if bad.any():
                sample = _sample_indices(bad)
                violations.append(
                    SchemaViolation(
                        table=table_name,
                        rule="constraint_if_present_then_required",
                        message=f"If '{field}' is present, {required_fields} must also be present.",
                        row_index=sample[0] if sample else None,
                        columns=[field, *required_fields],
                        details={"count": int(bad.sum()), "sample_row_indices": sample},
                    )
                )
            continue

        if "if_both_present_then" in constraint:
            spec = constraint["if_both_present_then"] or {}
            left = spec.get("left")
            right = spec.get("right")
            op = spec.get("op")
            if not left or not right or not op:
                violations.append(
                    SchemaViolation(
                        table=table_name,
                        rule="constraint_invalid_spec",
                        message=f"Invalid if_both_present_then spec: {spec}",
                    )
                )
                continue

            missing = [c for c in [left, right] if c not in df.columns]
            if missing:
                violations.append(
                    SchemaViolation(
                        table=table_name,
                        rule="constraint_missing_column",
                        message=f"Constraint if_both_present_then references missing columns: {missing}",
                        columns=missing,
                    )
                )
                continue

            left_type = (field_defs.get(left) or {}).get("type")
            right_type = (field_defs.get(right) or {}).get("type")
            bad_mask = _compare_invalid_mask(df[left], df[right], op, left_type, right_type)
            if bad_mask.any():
                sample = _sample_indices(bad_mask)
                violations.append(
                    SchemaViolation(
                        table=table_name,
                        rule="constraint_if_both_present_then",
                        message=f"Constraint failed: if both present, '{left}' {op} '{right}'.",
                        row_index=sample[0] if sample else None,
                        columns=[left, right],
                        details={"count": int(bad_mask.sum()), "sample_row_indices": sample, "op": op},
                    )
                )
            continue

        violations.append(
            SchemaViolation(
                table=table_name,
                rule="constraint_unknown",
                message=f"Unknown constraint type: {constraint}",
            )
        )

    return violations


def raise_on_violations(violations: list[SchemaViolation]) -> None:
    if not violations:
        return
    preview = "\n".join(f"- {v.table}: {v.rule}: {v.message}" for v in violations[:10])
    extra = "" if len(violations) <= 10 else f"\n... ({len(violations) - 10} more)"
    raise ValueError(f"Schema validation failed with {len(violations)} violation(s):\n{preview}{extra}")


def _null_mask(series: Any):
    import pandas as pd

    # pd.isna handles None/NaN/pd.NA. We also treat empty/whitespace-only strings as null.
    def _is_null(v: Any) -> bool:
        if isinstance(v, str) and v.strip() == "":
            return True
        return bool(pd.isna(v))

    return series.apply(_is_null)


def _sample_indices(mask: Any, *, limit: int = 5) -> list[int]:
    # mask is a boolean Series
    indices = list(mask[mask].index[:limit])
    return [int(i) for i in indices]


def _type_invalid_mask(series: Any, declared_type: str):
    import pandas as pd

    null_mask = _null_mask(series)
    non_null = series[~null_mask]
    if non_null.empty:
        return pd.Series(False, index=series.index)

    declared_type = str(declared_type).lower().strip()

    if declared_type == "string":
        return pd.Series(False, index=series.index)

    if declared_type == "float":
        parsed = pd.to_numeric(non_null, errors="coerce")
        bad = parsed.isna()
        out = pd.Series(False, index=series.index)
        out.loc[bad.index] = bad
        return out

    if declared_type == "integer":
        def _ok_int(v: Any) -> bool:
            if isinstance(v, bool):
                return False
            if isinstance(v, int):
                return True
            if isinstance(v, float):
                return v.is_integer()
            if isinstance(v, str):
                s = v.strip()
                if s.startswith(("+", "-")):
                    s = s[1:]
                return s.isdigit()
            return False

        ok = non_null.apply(_ok_int)
        out = pd.Series(False, index=series.index)
        out.loc[ok.index] = ~ok
        return out

    if declared_type == "boolean":
        def _ok_bool(v: Any) -> bool:
            if isinstance(v, bool):
                return True
            if isinstance(v, int) and v in (0, 1):
                return True
            if isinstance(v, str):
                s = v.strip().lower()
                return s in {"true", "false", "0", "1"}
            return False

        ok = non_null.apply(_ok_bool)
        out = pd.Series(False, index=series.index)
        out.loc[ok.index] = ~ok
        return out

    if declared_type == "date":
        parsed = pd.to_datetime(non_null, errors="coerce", utc=True)
        bad = parsed.isna()
        out = pd.Series(False, index=series.index)
        out.loc[bad.index] = bad
        return out

    if declared_type == "datetime":
        parsed = pd.to_datetime(non_null, errors="coerce", utc=True)
        bad = parsed.isna()
        out = pd.Series(False, index=series.index)
        out.loc[bad.index] = bad
        return out

    out = pd.Series(False, index=series.index)
    out.loc[non_null.index] = True
    return out


def _compare_invalid_mask(left_series: Any, right_series: Any, op: str, left_type: Any, right_type: Any):
    import pandas as pd

    left_null = _null_mask(left_series)
    right_null = _null_mask(right_series)
    both_present = ~left_null & ~right_null
    if not both_present.any():
        return pd.Series(False, index=left_series.index)

    op = str(op).strip()

    def _as_datetime(s: Any):
        return pd.to_datetime(s, errors="coerce", utc=True)

    def _as_float(s: Any):
        return pd.to_numeric(s, errors="coerce")

    left_kind = str(left_type).lower().strip() if left_type is not None else ""
    right_kind = str(right_type).lower().strip() if right_type is not None else ""

    if "datetime" in {left_kind, right_kind} or "date" in {left_kind, right_kind}:
        l = _as_datetime(left_series)
        r = _as_datetime(right_series)
    elif left_kind in {"float", "integer"} and right_kind in {"float", "integer"}:
        l = _as_float(left_series)
        r = _as_float(right_series)
    else:
        l = left_series.astype(str)
        r = right_series.astype(str)

    # Only evaluate comparisons where both original values are present.
    l_eval = l[both_present]
    r_eval = r[both_present]

    if op == ">=":
        ok = l_eval >= r_eval
    elif op == "<=":
        ok = l_eval <= r_eval
    elif op == ">":
        ok = l_eval > r_eval
    elif op == "<":
        ok = l_eval < r_eval
    elif op == "==":
        ok = l_eval == r_eval
    elif op == "!=":
        ok = l_eval != r_eval
    else:
        ok = pd.Series(False, index=l_eval.index)

    bad = ~ok
    out = pd.Series(False, index=left_series.index)
    out.loc[bad.index] = bad
    return out

