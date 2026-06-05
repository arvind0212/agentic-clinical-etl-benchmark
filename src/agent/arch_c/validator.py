"""Output validator for Architecture C."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.agent.runner import (
    _BENCHMARK_FK_SOURCES,
    _find_table_pair,
    _load_target_schema,
)
from src.export.export_helpers import build_surrogate_map

_LOCAL_CONCEPT_START = 2_000_000_000
_TERMINOLOGY_TARGETS = {"measurement", "drug_exposure"}


def validate_output(
    *,
    target_table: str,
    output_dir: Path,
    benchmark_reference_dir: Path | None = None,
    target_schemas_path: Path | None = None,
) -> dict[str, Any]:
    pair = _find_table_pair(target_table)
    schema = _load_target_schema(target_schemas_path, target_table)
    output_dir = Path(output_dir)

    target_path = output_dir / f"{target_table}.csv"
    spec_path = output_dir / "mapping_specs" / f"{target_table}_spec.json"
    concept_path = output_dir / "concept.csv"
    findings: list[dict[str, Any]] = []
    spec_payload: dict[str, Any] | None = None
    concept_df = pd.DataFrame()

    if not target_path.exists():
        findings.append(_finding("missing_target_csv", "error", 1, [str(target_path)]))
        return _result(findings)

    target_df = pd.read_csv(target_path, dtype=str, keep_default_na=False)
    if target_df.empty:
        findings.append(_finding("empty_target_csv", "error", 1, [str(target_path)]))

    if not spec_path.exists():
        findings.append(_finding("missing_review_spec", "error", 1, [str(spec_path)]))
    else:
        try:
            spec_payload = json.loads(spec_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            findings.append(_finding("invalid_review_spec_json", "error", 1, [str(exc)]))

    if target_table in _TERMINOLOGY_TARGETS:
        concept_entries = None if spec_payload is None else spec_payload.get("concept_entries")
        if not isinstance(concept_entries, list):
            findings.append(
                _finding("missing_concept_entries", "error", 1, [str(spec_path)])
            )

    required_fields = [field["name"] for field in schema]
    missing_fields = [field for field in required_fields if field not in target_df.columns]
    if missing_fields:
        findings.append(_finding("missing_columns", "error", len(missing_fields), missing_fields))

    for field in schema:
        name = field["name"]
        if not field["required"] or name not in target_df.columns:
            continue
        null_mask = _nullish_mask(target_df[name])
        if int(null_mask.sum()) > 0:
            findings.append(
                _finding(
                    "required_nulls",
                    "error",
                    int(null_mask.sum()),
                    [{"field": name, "sample": target_df.loc[null_mask, name].head(5).tolist()}],
                )
            )

    pk_field = pair["pk_field"]
    if pk_field in target_df.columns:
        duplicate_mask = target_df[pk_field].astype(str).str.strip().ne("") & target_df[
            pk_field
        ].duplicated(keep=False)
        if int(duplicate_mask.sum()) > 0:
            findings.append(
                _finding(
                    "duplicate_primary_key",
                    "error",
                    int(duplicate_mask.sum()),
                    target_df.loc[duplicate_mask, pk_field].head(5).tolist(),
                )
            )

    _validate_foreign_keys(
        findings=findings,
        target_df=target_df,
        fk_config=pair["fk_config"],
        benchmark_reference_dir=benchmark_reference_dir,
    )

    if concept_path.exists():
        concept_df = pd.read_csv(concept_path, dtype=str, keep_default_na=False)
        required_concept_cols = {
            "concept_id",
            "concept_name",
            "domain_id",
            "vocabulary_id",
            "concept_class_id",
            "concept_code",
        }
        missing_concept_cols = sorted(required_concept_cols - set(concept_df.columns))
        if missing_concept_cols:
            findings.append(
                _finding(
                    "malformed_concept_csv",
                    "error",
                    len(missing_concept_cols),
                    missing_concept_cols,
                )
            )
    elif target_table in _TERMINOLOGY_TARGETS:
        findings.append(_finding("missing_concept_csv", "error", 1, [str(concept_path)]))

    if not concept_df.empty:
        _validate_concept_references(findings=findings, target_df=target_df, concept_df=concept_df)

    return _result(findings)


def _validate_foreign_keys(
    *,
    findings: list[dict[str, Any]],
    target_df: pd.DataFrame,
    fk_config: list[dict[str, Any]],
    benchmark_reference_dir: Path | None,
) -> None:
    if not fk_config:
        return
    if benchmark_reference_dir is None:
        findings.append(
            _finding(
                "missing_fk_reference",
                "warning",
                len(fk_config),
                [fk["target_field"] for fk in fk_config],
            )
        )
        return

    for fk in fk_config:
        target_field = fk["target_field"]
        if target_field not in target_df.columns:
            continue
        map_key = fk.get("surrogate_map_key", fk["source_field"])
        source = _BENCHMARK_FK_SOURCES.get(map_key)
        if source is None:
            continue
        file_name, column_name = source
        ref_path = benchmark_reference_dir / file_name
        if not ref_path.exists():
            findings.append(_finding("missing_fk_reference_file", "error", 1, [str(ref_path)]))
            continue
        reference_df = pd.read_csv(ref_path, dtype=str, keep_default_na=False)
        if column_name not in reference_df.columns:
            findings.append(
                _finding(
                    "missing_fk_reference_column",
                    "error",
                    1,
                    [f"{ref_path}:{column_name}"],
                )
            )
            continue
        allowed_ids = {
            str(value)
            for value in build_surrogate_map(reference_df[column_name]).values()
        }
        series = target_df[target_field].astype(str).str.strip()
        invalid_mask = series.ne("") & ~series.isin(allowed_ids)
        if int(invalid_mask.sum()) > 0:
            findings.append(
                _finding(
                    "foreign_key_violation",
                    "error",
                    int(invalid_mask.sum()),
                    [{"field": target_field, "sample": series[invalid_mask].head(5).tolist()}],
                )
            )


def _validate_concept_references(
    *,
    findings: list[dict[str, Any]],
    target_df: pd.DataFrame,
    concept_df: pd.DataFrame,
) -> None:
    local_ids = {
        int(value)
        for value in concept_df["concept_id"].astype(str)
        if value.strip().isdigit()
    }
    concept_fields = [name for name in target_df.columns if name.endswith("_concept_id")]
    for field in concept_fields:
        numeric = pd.to_numeric(target_df[field], errors="coerce")
        invalid_numeric = numeric.isna() & target_df[field].astype(str).str.strip().ne("")
        if int(invalid_numeric.sum()) > 0:
            findings.append(
                _finding(
                    "non_integer_concept_id",
                    "error",
                    int(invalid_numeric.sum()),
                    [
                        {
                            "field": field,
                            "sample": target_df.loc[invalid_numeric, field].head(5).tolist(),
                        }
                    ],
                )
            )
        local_missing = numeric.ge(_LOCAL_CONCEPT_START) & ~numeric.isin(local_ids)
        local_missing = local_missing.fillna(False)
        if int(local_missing.sum()) > 0:
            findings.append(
                _finding(
                    "missing_local_concept_reference",
                    "error",
                    int(local_missing.sum()),
                    [
                        {
                            "field": field,
                            "sample": target_df.loc[local_missing, field].head(5).tolist(),
                        }
                    ],
                )
            )


def _nullish_mask(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.strip()
    return series.isna() | text.isin({"", "nan", "NaN", "None", "<NA>"})


def _finding(rule: str, severity: str, count: int, sample: Any) -> dict[str, Any]:
    return {
        "rule": rule,
        "severity": severity,
        "count": int(count),
        "sample": sample,
    }


def _result(findings: list[dict[str, Any]]) -> dict[str, Any]:
    has_error = any(finding["severity"] == "error" for finding in findings)
    return {
        "status": "error" if has_error else "ok",
        "findings": findings,
    }
