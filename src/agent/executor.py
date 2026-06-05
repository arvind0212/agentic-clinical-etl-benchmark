"""Deterministic execution engine for LLM-generated mapping specs."""

from __future__ import annotations

import ast
import logging
import re
from typing import Any

import numpy as np
import pandas as pd

from src.export.export_helpers import build_surrogate_map, map_to_surrogate

logger = logging.getLogger(__name__)

# Patterns banned from eval'd code for safety
_BANNED_PATTERNS = re.compile(
    r"(import\s|__[a-z]|exec\s*\(|eval\s*\(|open\s*\(|os\.|subprocess|system\s*\()"
)


class MappingSpecValidationError(ValueError):
    """Raised when a mapping spec violates the executor contract."""


def execute_mapping(
    source_df: pd.DataFrame,
    mapping_spec: dict,
    *,
    target_schema: list[dict],
    pk_field: str,
    pk_source_field: str | None = None,
    fk_config: list[dict] | None = None,
    surrogate_maps: dict[str, dict[str, int]] | None = None,
    concept_id_offset: int = 2_000_000_000,
    type_concept_ids: dict[str, int] | None = None,
    fixed_value_fields: dict[str, Any] | None = None,
    direct_concept_id_fields: set[str] | list[str] | tuple[str, ...] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute a mapping spec on the full source dataframe.

    Args:
        source_df: Full source CSV as DataFrame.
        mapping_spec: Parsed JSON from the LLM (column_mappings, null_sentinels, concept_entries).
        target_schema: List of field dicts from target_schemas.yaml.
        pk_field: Primary key field name (e.g., "person_id").
        pk_source_field: Source column to build PK surrogate from (e.g., "patient_id").
            If None, uses row-id string "0","1",... as source.
        fk_config: List of FK configs, each with {target_field, source_field, surrogate_map_key}.
        surrogate_maps: Pre-built surrogate maps keyed by map name.
        concept_id_offset: Starting concept_id for generated concepts.
        type_concept_ids: Dict of target_field -> fixed integer value for type concept fields
            (e.g., {"measurement_type_concept_id": 32817}). These are set by the executor,
            not by the LLM, to remove low-value constant memorization.
        direct_concept_id_fields: Concept ID fields where the model's emitted
            OMOP integer concept_id should be preserved directly instead of
            being resolved through generated concept_entries.

    Returns:
        (target_df, concept_df) tuple.
    """
    n_rows = len(source_df)
    df = source_df.copy()
    surrogate_maps = surrogate_maps or {}
    fk_config = fk_config or []
    type_concept_ids = type_concept_ids or {}
    fixed_value_fields = fixed_value_fields or {}
    direct_concept_id_fields = set(direct_concept_id_fields or ())

    # Step 1: Replace null sentinels
    sentinels = mapping_spec.get("null_sentinels", [])
    df = _replace_sentinels(df, sentinels)

    # Step 2: Execute column mappings
    target_field_names = [f["name"] for f in target_schema]
    column_mappings = mapping_spec.get("column_mappings", [])
    result_columns: dict[str, pd.Series] = {}

    # Collect which fields are handled by the executor (PK, FK, type constants)
    executor_fields = {pk_field}
    executor_fields.update(fk["target_field"] for fk in fk_config)
    executor_fields.update(type_concept_ids.keys())
    executor_fields.update(fixed_value_fields.keys())

    for cm in column_mappings:
        target_field = cm["target_field"]
        if target_field not in target_field_names:
            logger.warning("Skipping unknown target field: %s", target_field)
            continue
        if target_field in executor_fields:
            logger.debug("Skipping executor-managed field %s", target_field)
            continue

        code = cm.get("code", "")
        source_fields = cm.get("source_fields", [])
        series = _eval_mapping_code(code, source_fields, df, n_rows)
        if series is not None:
            if target_field in direct_concept_id_fields:
                series = _coerce_direct_concept_ids(series, target_field)
            result_columns[target_field] = series
        else:
            result_columns[target_field] = pd.Series([np.nan] * n_rows)

    # Step 3: Handle PK via surrogate map (same strategy as FKs for consistency)
    if pk_source_field and pk_source_field in df.columns:
        pk_map = build_surrogate_map(df[pk_source_field])
        result_columns[pk_field] = pd.Series(map_to_surrogate(df[pk_source_field], pk_map))
    else:
        # Fallback: sequential row-order IDs (for tables without a natural source PK column)
        pk_map = build_surrogate_map(pd.Series([str(i) for i in range(n_rows)]))
        result_columns[pk_field] = pd.Series(range(1, n_rows + 1))

    # Step 4: Handle FKs
    for fk in fk_config:
        target_fk = fk["target_field"]
        source_fk = fk["source_field"]
        map_key = fk.get("surrogate_map_key", source_fk)

        if source_fk not in df.columns:
            logger.warning("FK source column %s not found, filling with 0", source_fk)
            result_columns[target_fk] = pd.Series([0] * n_rows)
            continue

        if map_key in surrogate_maps:
            smap = surrogate_maps[map_key]
        else:
            smap = build_surrogate_map(df[source_fk])
            surrogate_maps[map_key] = smap

        result_columns[target_fk] = pd.Series(map_to_surrogate(df[source_fk], smap))

    # Step 5: Apply type concept ID constants
    for field_name, concept_id in type_concept_ids.items():
        if field_name in target_field_names:
            result_columns[field_name] = pd.Series([concept_id] * n_rows)

    # Step 5b: Apply fixed executor-owned constants
    for field_name, value in fixed_value_fields.items():
        if field_name in target_field_names:
            result_columns[field_name] = pd.Series([value] * n_rows)

    # Step 6: Build concept table
    concept_entries = mapping_spec.get("concept_entries", [])
    concept_df = _build_concept_df(concept_entries, concept_id_offset)

    # Step 7: Link concepts — resolve *_concept_id from *_source_value via concept_code
    if not concept_df.empty:
        result_columns = _link_concepts(
            result_columns,
            concept_df,
            target_field_names,
            direct_concept_id_fields=direct_concept_id_fields,
        )

    # Step 8: Validate *_concept_id fields are integer, not string
    for field_name in target_field_names:
        if not field_name.endswith("_concept_id"):
            continue
        if field_name in executor_fields:
            continue
        if field_name in direct_concept_id_fields:
            continue
        if field_name in result_columns:
            col = result_columns[field_name]
            # If column contains strings, it's a schema violation — replace with 0
            if col.dtype == object:
                n_bad = col.notna().sum()
                logger.warning(
                    "Field %s contains non-integer values (%d rows) — replacing with 0",
                    field_name,
                    n_bad,
                )
                result_columns[field_name] = pd.Series([0] * n_rows)

    # Assemble target dataframe with correct column order
    target_df = pd.DataFrame()
    for f in target_schema:
        name = f["name"]
        if name in result_columns:
            target_df[name] = result_columns[name]
        else:
            target_df[name] = np.nan

    return target_df, concept_df


def validate_mapping_spec(
    mapping_spec: dict[str, Any],
    *,
    target_schema: list[dict[str, Any]],
) -> None:
    """Fail closed when the model emits code outside the supported eval contract."""
    target_field_names = {field["name"] for field in target_schema}
    findings: list[str] = []
    column_mappings = mapping_spec.get("column_mappings", [])
    if not isinstance(column_mappings, list):
        raise MappingSpecValidationError("mapping_spec.column_mappings must be a list.")

    for index, column_mapping in enumerate(column_mappings, start=1):
        if not isinstance(column_mapping, dict):
            findings.append(f"column_mappings[{index}] must be an object.")
            continue
        target_field = str(column_mapping.get("target_field", "")).strip()
        code = column_mapping.get("code", "")
        if not target_field:
            findings.append(f"column_mappings[{index}] is missing target_field.")
            continue
        if target_field not in target_field_names:
            findings.append(
                f"column_mappings[{index}] targets unknown field {target_field!r}."
            )
            continue
        if not isinstance(code, str) or not code.strip():
            findings.append(f"{target_field}: code must be a non-empty string.")
            continue
        stripped = code.strip()
        if "\n" in stripped or ";" in stripped:
            findings.append(
                f"{target_field}: code must be a single expression with no semicolons or newlines."
            )
            continue
        try:
            ast.parse(stripped, mode="eval")
        except SyntaxError as exc:
            findings.append(f"{target_field}: code is not a valid eval expression ({exc.msg}).")

    if findings:
        message = "Invalid mapping spec for deterministic executor:\n- " + "\n- ".join(findings)
        raise MappingSpecValidationError(message)


def _coerce_direct_concept_ids(series: pd.Series, field_name: str) -> pd.Series:
    """Coerce direct OMOP concept IDs to nullable integers, failing closed to 0."""
    numeric = pd.to_numeric(series, errors="coerce")
    non_null = series.notna()
    integral = numeric.notna() & (numeric % 1 == 0)
    n_bad = int((non_null & ~integral).sum())
    if n_bad:
        logger.warning(
            "Field %s contains %d invalid direct concept_id values — replacing with 0",
            field_name,
            n_bad,
        )
    return numeric.where(integral, 0).fillna(0).astype(int)


def _replace_sentinels(df: pd.DataFrame, sentinels: list[str]) -> pd.DataFrame:
    """Replace sentinel strings with NaN across all columns."""
    if not sentinels:
        return df
    for col in df.columns:
        df[col] = df[col].apply(
            lambda v: np.nan if isinstance(v, str) and v.strip() in sentinels else v
        )
    return df


def _eval_mapping_code(
    code: str,
    source_fields: list[str],
    df: pd.DataFrame,
    expected_length: int,
) -> pd.Series | None:
    """Safely evaluate a pandas expression from the mapping spec.

    Fail-closed: every result must be a pd.Series of length expected_length.
    Scalars are broadcast. numpy arrays are converted. Anything else is rejected.

    Returns None on failure (caller should substitute NaN column).
    """
    if not code or not code.strip():
        return None

    # Safety check
    if _BANNED_PATTERNS.search(code):
        logger.error("Blocked unsafe code: %s", code)
        return None

    # Build restricted namespace with safe builtins
    safe_builtins = {
        "int": int,
        "float": float,
        "str": str,
        "bool": bool,
        "object": object,
        "len": len,
        "range": range,
        "list": list,
        "dict": dict,
        "tuple": tuple,
        "set": set,
        "min": min,
        "max": max,
        "abs": abs,
        "round": round,
        "sorted": sorted,
        "enumerate": enumerate,
        "zip": zip,
        "map": map,
        "filter": filter,
        "isinstance": isinstance,
        "None": None,
        "True": True,
        "False": False,
    }
    namespace: dict[str, Any] = {"pd": pd, "np": np, "df": df}

    # Set `s` to the first source field's Series
    if source_fields and source_fields[0] in df.columns:
        namespace["s"] = df[source_fields[0]]
    elif source_fields:
        logger.warning("Source field %s not found in dataframe", source_fields[0])
        namespace["s"] = pd.Series([np.nan] * expected_length)

    try:
        result = eval(code, {"__builtins__": safe_builtins}, namespace)  # noqa: S307
    except Exception as e:
        retry_result = _retry_datetimeindex_dt_pattern(
            code,
            error=e,
            namespace=namespace,
            safe_builtins=safe_builtins,
        )
        if retry_result is None:
            logger.error("Failed to eval code %r: %s", code, e)
            return None
        result = retry_result

    # Coerce result to pd.Series of correct length
    if isinstance(result, pd.Series):
        if len(result) != expected_length:
            logger.error(
                "Code %r returned Series of length %d, expected %d",
                code,
                len(result),
                expected_length,
            )
            return None
        return result.reset_index(drop=True)

    if isinstance(result, np.ndarray):
        if result.ndim == 1 and len(result) == expected_length:
            return pd.Series(result).reset_index(drop=True)
        logger.error(
            "Code %r returned ndarray of shape %s, expected (%d,)",
            code,
            result.shape,
            expected_length,
        )
        return None

    if isinstance(result, pd.Index):
        if len(result) == expected_length:
            return pd.Series(result).reset_index(drop=True)
        logger.error(
            "Code %r returned Index of length %d, expected %d",
            code,
            len(result),
            expected_length,
        )
        return None

    # Scalar — broadcast to Series
    if isinstance(result, (int, float, str, bool, type(None), np.integer, np.floating)):
        return pd.Series([result] * expected_length)

    # Reject anything else (list, dict, etc.)
    logger.error(
        "Code %r returned unsupported type %s — rejecting",
        code,
        type(result).__name__,
    )
    return None


def _retry_datetimeindex_dt_pattern(
    code: str,
    *,
    error: Exception,
    namespace: dict[str, Any],
    safe_builtins: dict[str, Any],
) -> Any | None:
    """Retry a common safe pattern where pd.to_datetime(np.where(...)) yields a DatetimeIndex.

    GPT-generated code sometimes applies `.dt` to `pd.to_datetime(np.where(...))`.
    On array-like inputs, pandas returns a DatetimeIndex instead of a Series, so `.dt`
    fails despite the overall logic being valid. Retrying with an explicit Series wrapper
    keeps the executor deterministic while preserving the model-authored fallback chain.
    """
    if "DatetimeIndex" not in str(error) or ".dt." not in code or "pd.to_datetime(" not in code:
        return None

    patched_code = code.replace("pd.to_datetime(", "pd.Series(pd.to_datetime(", 1)
    patched_code = patched_code.replace(".dt.", ").dt.", 1)
    try:
        return eval(patched_code, {"__builtins__": safe_builtins}, namespace)  # noqa: S307
    except Exception:
        return None


def _build_concept_df(
    concept_entries: list[dict],
    start_id: int,
) -> pd.DataFrame:
    """Build a concept table from LLM-generated concept entries."""
    if not concept_entries:
        return pd.DataFrame(
            columns=[
                "concept_id",
                "concept_name",
                "domain_id",
                "vocabulary_id",
                "concept_class_id",
                "concept_code",
            ]
        )

    rows = []
    for i, entry in enumerate(concept_entries):
        rows.append(
            {
                "concept_id": start_id + i,
                "concept_name": entry.get("concept_name", ""),
                "domain_id": entry.get("domain_id", ""),
                "vocabulary_id": entry.get("vocabulary_id", ""),
                "concept_class_id": entry.get("concept_class_id", ""),
                "concept_code": entry.get("concept_code", ""),
            }
        )

    return pd.DataFrame(rows)


def _link_concepts(
    result_columns: dict[str, pd.Series],
    concept_df: pd.DataFrame,
    target_field_names: list[str],
    *,
    direct_concept_id_fields: set[str] | None = None,
) -> dict[str, pd.Series]:
    """Resolve *_concept_id from *_source_value via concept_code lookup.

    For each *_concept_id field, finds the corresponding *_source_value field
    and looks up concept_code -> concept_id. If the LLM already set non-zero
    integer values, those are preserved.
    """
    direct_concept_id_fields = direct_concept_id_fields or set()
    # Build code -> concept_id lookup
    code_to_id = dict(zip(concept_df["concept_code"].astype(str), concept_df["concept_id"]))

    for field_name in target_field_names:
        if not field_name.endswith("_concept_id"):
            continue
        if field_name in direct_concept_id_fields:
            continue

        # Skip if the LLM already mapped this field with valid non-zero integers
        if field_name in result_columns:
            existing = result_columns[field_name]
            if existing.dtype != object and existing.notna().any() and (existing.fillna(0) != 0).any():
                continue

        # Find the corresponding source_value field
        base = field_name.replace("_concept_id", "")
        source_value_field = f"{base}_source_value"

        if source_value_field in result_columns:
            source_vals = result_columns[source_value_field]
            concept_ids = source_vals.map(
                lambda v: code_to_id.get(str(v).strip(), 0) if pd.notna(v) else 0
            )
            result_columns[field_name] = concept_ids.astype(int)

    return result_columns
