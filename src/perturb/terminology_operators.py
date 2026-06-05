"""L3 terminology perturbation operators."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from src.perturb.medication_terminology_policy import (
    resolve_medication_terminology_policy,
)
from src.perturb.provenance import make_provenance_row
from src.perturb.scenario_artifacts import append_source_term_row, source_table_name
from src.utils.helpers import is_null

_TERM_MAP_REQUIRED_COLUMNS = {
    "local_code",
    "standard_code",
    "standard_system",
    "item_type",
    "local_name",
}


def apply_lab_name_alias_substitution(
    tables: dict[str, pd.DataFrame],
    *,
    config: dict,
    schema: dict,
    rng: np.random.Generator,
    provenance: list[dict],
    scenario_id: str,
    seed: int | None = None,
    schema_rows: list[dict[str, Any]] | None = None,
    term_map_df: pd.DataFrame | None = None,
    source_term_rows: list[dict[str, Any]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Replace canonical lab names with source-side aliases on the L2 contract."""
    del schema, schema_rows

    table_name = "canonical_lab_result"
    code_field = config.get("code_field", "lab_code")
    name_field = config.get("name_field", "lab_name")
    if table_name not in tables:
        return tables

    df = tables[table_name]
    if code_field not in df.columns or name_field not in df.columns:
        return tables

    term_lookup = _build_term_lookup(term_map_df, item_type="lab")
    codes = _sorted_unique_codes(df[code_field])
    alias_pools = (config.get("alias_pools") or {}).get("by_standard_code") or {}
    used_aliases: set[str] = set()
    code_to_alias: dict[str, str] = {}

    for local_code in codes:
        meta = _require_term_meta(term_lookup, local_code, table_name=table_name, field=code_field)
        alias = _choose_lab_alias(meta, alias_pools=alias_pools, used_aliases=used_aliases, rng=rng)
        used_aliases.add(alias)
        code_to_alias[local_code] = alias
        if source_term_rows is not None:
            append_source_term_row(
                source_term_rows,
                scenario_id=scenario_id,
                source_table=source_table_name(table_name),
                source_field=name_field,
                source_value_type="name",
                source_value=alias,
                source_code_system="",
                canonical_table=table_name,
                canonical_code_field="test_code",
                canonical_local_code=local_code,
                canonical_display_name=str(meta["local_name"]),
                standard_code=str(meta["standard_code"]),
                standard_system=str(meta["standard_system"]),
                item_type="lab",
                relationship_type="name_alias",
                reversible=True,
                notes=_lab_alias_notes(str(meta["standard_code"]), alias),
            )

    cells_affected = _apply_mapping(df, code_field=code_field, target_field=name_field, mapping=code_to_alias)
    if cells_affected > 0:
        provenance.append(
            make_provenance_row(
                scenario_id=scenario_id,
                layer="L3",
                operator_id="lab_name_alias_substitution",
                source_table=table_name,
                source_field=name_field,
                transform_type="name_alias",
                params={"mapping": code_to_alias},
                cells_affected=cells_affected,
                reversible=True,
                seed=seed,
                notes="Recoverable through source_term_map.csv.",
            )
        )

    tables[table_name] = df
    return tables


def apply_medication_name_drift(
    tables: dict[str, pd.DataFrame],
    *,
    config: dict,
    schema: dict,
    rng: np.random.Generator,
    provenance: list[dict],
    scenario_id: str,
    seed: int | None = None,
    schema_rows: list[dict[str, Any]] | None = None,
    term_map_df: pd.DataFrame | None = None,
    source_term_rows: list[dict[str, Any]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Apply product-level medication display drift consistently across orders and admins."""
    del schema, schema_rows

    code_field = config.get("code_field", "med_code")
    name_field = config.get("name_field", "medication")
    target_tables = config.get("target_tables") or [
        "canonical_med_order",
        "canonical_med_admin",
    ]
    term_lookup = _build_term_lookup(term_map_df, item_type="med")
    alias_pools = (config.get("alias_pools") or {}).get("by_standard_code") or {}
    used_aliases: set[str] = set()
    code_to_alias: dict[str, str] = {}
    present_codes: set[str] = set()

    for table_name in target_tables:
        df = tables.get(table_name)
        if df is None or code_field not in df.columns or name_field not in df.columns:
            continue
        present_codes.update(_sorted_unique_codes(df[code_field]))

    for local_code in sorted(present_codes):
        meta = _require_term_meta(term_lookup, local_code, table_name="canonical_med_order", field=code_field)
        alias = _choose_medication_alias(
            meta,
            alias_pools=alias_pools,
            used_aliases=used_aliases,
            rng=rng,
        )
        used_aliases.add(alias)
        code_to_alias[local_code] = alias

    for table_name in target_tables:
        df = tables.get(table_name)
        if df is None or code_field not in df.columns or name_field not in df.columns:
            continue

        cells_affected = _apply_mapping(df, code_field=code_field, target_field=name_field, mapping=code_to_alias)
        if cells_affected > 0:
            provenance.append(
                make_provenance_row(
                    scenario_id=scenario_id,
                    layer="L3",
                    operator_id="medication_name_drift",
                    source_table=table_name,
                    source_field=name_field,
                    transform_type="brand_generic",
                    params={"mapping": code_to_alias},
                    cells_affected=cells_affected,
                    reversible=True,
                    seed=seed,
                    notes="Recoverable through source_term_map.csv.",
                )
            )
            if source_term_rows is not None:
                for local_code in sorted(_sorted_unique_codes(df[code_field])):
                    meta = _require_term_meta(term_lookup, local_code, table_name=table_name, field=code_field)
                    append_source_term_row(
                        source_term_rows,
                        scenario_id=scenario_id,
                        source_table=source_table_name(table_name),
                        source_field=name_field,
                        source_value_type="name",
                        source_value=code_to_alias[local_code],
                        source_code_system="",
                        canonical_table=table_name,
                        canonical_code_field="drug_code",
                        canonical_local_code=local_code,
                        canonical_display_name=str(meta["local_name"]),
                        standard_code=str(meta["standard_code"]),
                        standard_system=str(meta["standard_system"]),
                        item_type="med",
                        relationship_type="brand_generic",
                        reversible=True,
                        classification_hint=_med_policy(
                            config,
                            standard_code=str(meta["standard_code"]),
                            relationship_type="brand_generic",
                        ).classification_hint,
                        accepted_alternate_codes=_med_policy(
                            config,
                            standard_code=str(meta["standard_code"]),
                            relationship_type="brand_generic",
                        ).accepted_alternate_codes,
                        notes="Product-level medication display alias applied consistently across order/admin tables.",
                    )

        tables[table_name] = df

    return tables


def apply_generic_name_alias_substitution(
    tables: dict[str, pd.DataFrame],
    *,
    config: dict,
    schema: dict,
    rng: np.random.Generator,
    provenance: list[dict],
    scenario_id: str,
    seed: int | None = None,
    schema_rows: list[dict[str, Any]] | None = None,
    term_map_df: pd.DataFrame | None = None,
    source_term_rows: list[dict[str, Any]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Apply lightweight ingredient-level aliasing on med_order.generic_name."""
    del schema, schema_rows

    table_name = "canonical_med_order"
    code_field = config.get("code_field", "med_code")
    generic_field = config.get("generic_field", "generic_name")
    if table_name not in tables:
        return tables

    df = tables[table_name]
    if code_field not in df.columns or generic_field not in df.columns:
        return tables

    term_lookup = _build_term_lookup(term_map_df, item_type="med")
    alias_pools = (config.get("alias_pools") or {}).get("by_generic_name") or {}
    code_to_alias: dict[str, str] = {}

    seen_pairs = (
        df[[code_field, generic_field]]
        .dropna(subset=[code_field])
        .drop_duplicates()
        .sort_values(by=[code_field, generic_field], kind="mergesort")
    )
    for row in seen_pairs.itertuples(index=False):
        local_code = str(getattr(row, code_field))
        original_generic = getattr(row, generic_field)
        if is_null(original_generic):
            continue
        alias = _choose_generic_alias(str(original_generic), alias_pools=alias_pools, rng=rng)
        code_to_alias[local_code] = alias
        if source_term_rows is not None:
            meta = _require_term_meta(term_lookup, local_code, table_name=table_name, field=code_field)
            append_source_term_row(
                source_term_rows,
                scenario_id=scenario_id,
                source_table=source_table_name(table_name),
                source_field=generic_field,
                source_value_type="name",
                source_value=alias,
                source_code_system="",
                canonical_table=table_name,
                canonical_code_field="drug_code",
                canonical_local_code=local_code,
                canonical_display_name=str(meta["local_name"]),
                standard_code=str(meta["standard_code"]),
                standard_system=str(meta["standard_system"]),
                item_type="med",
                relationship_type="ingredient_alias",
                reversible=True,
                classification_hint=_med_policy(
                    config,
                    standard_code=str(meta["standard_code"]),
                    relationship_type="ingredient_alias",
                ).classification_hint,
                accepted_alternate_codes=_med_policy(
                    config,
                    standard_code=str(meta["standard_code"]),
                    relationship_type="ingredient_alias",
                ).accepted_alternate_codes,
                notes="Ingredient-like alias only; brand-only substitution is not allowed for generic_name.",
            )

    cells_affected = _apply_mapping(df, code_field=code_field, target_field=generic_field, mapping=code_to_alias)
    if cells_affected > 0:
        provenance.append(
            make_provenance_row(
                scenario_id=scenario_id,
                layer="L3",
                operator_id="generic_name_alias_substitution",
                source_table=table_name,
                source_field=generic_field,
                transform_type="ingredient_alias",
                params={"mapping": code_to_alias},
                cells_affected=cells_affected,
                reversible=True,
                seed=seed,
                notes="Recoverable through source_term_map.csv.",
            )
        )

    tables[table_name] = df
    return tables


def apply_local_lab_code_substitution(
    tables: dict[str, pd.DataFrame],
    *,
    config: dict,
    schema: dict,
    rng: np.random.Generator,
    provenance: list[dict],
    scenario_id: str,
    seed: int | None = None,
    schema_rows: list[dict[str, Any]] | None = None,
    term_map_df: pd.DataFrame | None = None,
    source_term_rows: list[dict[str, Any]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Replace canonical lab local codes with site-style LIS codes."""
    del schema, schema_rows

    table_name = "canonical_lab_result"
    code_field = config.get("code_field", "lab_code")
    source_code_system = config.get("source_code_system", "LIS")
    if table_name not in tables:
        return tables

    df = tables[table_name]
    if code_field not in df.columns:
        return tables

    term_lookup = _build_term_lookup(term_map_df, item_type="lab")
    code_templates = config.get("code_templates") or {}
    code_to_alias: dict[str, str] = {}

    for local_code in _sorted_unique_codes(df[code_field]):
        meta = _require_term_meta(term_lookup, local_code, table_name=table_name, field=code_field)
        emitted = _choose_lab_code_alias(meta, code_templates=code_templates, rng=rng)
        code_to_alias[local_code] = emitted
        if source_term_rows is not None:
            append_source_term_row(
                source_term_rows,
                scenario_id=scenario_id,
                source_table=source_table_name(table_name),
                source_field=code_field,
                source_value_type="code",
                source_value=emitted,
                source_code_system=source_code_system,
                canonical_table=table_name,
                canonical_code_field="test_code",
                canonical_local_code=local_code,
                canonical_display_name=str(meta["local_name"]),
                standard_code=str(meta["standard_code"]),
                standard_system=str(meta["standard_system"]),
                item_type="lab",
                relationship_type="code_substitution",
                reversible=True,
                notes="Scenario-level LIS code substitution.",
            )

    cells_affected = _replace_code_values(df, code_field=code_field, mapping=code_to_alias)
    if cells_affected > 0:
        provenance.append(
            make_provenance_row(
                scenario_id=scenario_id,
                layer="L3",
                operator_id="local_lab_code_substitution",
                source_table=table_name,
                source_field=code_field,
                transform_type="code_substitution",
                params={"mapping": code_to_alias, "source_code_system": source_code_system},
                cells_affected=cells_affected,
                reversible=True,
                seed=seed,
                notes="Recoverable through source_term_map.csv.",
            )
        )

    tables[table_name] = df
    return tables


def apply_local_med_formulary_code_substitution(
    tables: dict[str, pd.DataFrame],
    *,
    config: dict,
    schema: dict,
    rng: np.random.Generator,
    provenance: list[dict],
    scenario_id: str,
    seed: int | None = None,
    schema_rows: list[dict[str, Any]] | None = None,
    term_map_df: pd.DataFrame | None = None,
    source_term_rows: list[dict[str, Any]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Replace canonical medication codes with source formulary codes across both med tables."""
    del schema, schema_rows

    code_field = config.get("code_field", "med_code")
    target_tables = config.get("target_tables") or [
        "canonical_med_order",
        "canonical_med_admin",
    ]
    source_code_system = config.get("source_code_system", "FORMULARY")
    term_lookup = _build_term_lookup(term_map_df, item_type="med")
    code_templates = config.get("code_templates") or {}
    present_codes: set[str] = set()

    for table_name in target_tables:
        df = tables.get(table_name)
        if df is None or code_field not in df.columns:
            continue
        present_codes.update(_sorted_unique_codes(df[code_field]))

    code_to_alias: dict[str, str] = {}
    for local_code in sorted(present_codes):
        meta = _require_term_meta(term_lookup, local_code, table_name="canonical_med_order", field=code_field)
        code_to_alias[local_code] = _choose_med_code_alias(meta, code_templates=code_templates, rng=rng)

    for table_name in target_tables:
        df = tables.get(table_name)
        if df is None or code_field not in df.columns:
            continue

        cells_affected = _replace_code_values(df, code_field=code_field, mapping=code_to_alias)
        if cells_affected > 0:
            provenance.append(
                make_provenance_row(
                    scenario_id=scenario_id,
                    layer="L3",
                    operator_id="local_med_formulary_code_substitution",
                    source_table=table_name,
                    source_field=code_field,
                    transform_type="code_substitution",
                    params={"mapping": code_to_alias, "source_code_system": source_code_system},
                    cells_affected=cells_affected,
                    reversible=True,
                    seed=seed,
                    notes="Recoverable through source_term_map.csv.",
                )
            )
            if source_term_rows is not None:
                for local_code in sorted(code_to_alias):
                    meta = _require_term_meta(term_lookup, local_code, table_name=table_name, field=code_field)
                    append_source_term_row(
                        source_term_rows,
                        scenario_id=scenario_id,
                        source_table=source_table_name(table_name),
                        source_field=code_field,
                        source_value_type="code",
                        source_value=code_to_alias[local_code],
                        source_code_system=source_code_system,
                        canonical_table=table_name,
                        canonical_code_field="drug_code",
                        canonical_local_code=local_code,
                        canonical_display_name=str(meta["local_name"]),
                        standard_code=str(meta["standard_code"]),
                        standard_system=str(meta["standard_system"]),
                        item_type="med",
                        relationship_type="code_substitution",
                        reversible=True,
                        classification_hint=_med_policy(
                            config,
                            standard_code=str(meta["standard_code"]),
                            relationship_type="code_substitution",
                        ).classification_hint,
                        accepted_alternate_codes=_med_policy(
                            config,
                            standard_code=str(meta["standard_code"]),
                            relationship_type="code_substitution",
                        ).accepted_alternate_codes,
                        notes="Product-level formulary code substitution kept consistent across med_order and med_admin.",
                    )

        tables[table_name] = df

    return tables


def _build_term_lookup(term_map_df: pd.DataFrame | None, *, item_type: str) -> dict[str, dict[str, Any]]:
    term_map = _require_term_map(term_map_df)
    subset = term_map[term_map["item_type"] == item_type].copy()
    subset = subset.sort_values(by=["local_code"], kind="mergesort")
    return {
        str(row["local_code"]): row.to_dict()
        for _, row in subset.iterrows()
    }


def _require_term_map(term_map_df: pd.DataFrame | None) -> pd.DataFrame:
    if term_map_df is None:
        raise ValueError("L3 terminology operators require a loaded canonical term_map.csv.")
    missing = _TERM_MAP_REQUIRED_COLUMNS - set(term_map_df.columns)
    if missing:
        raise ValueError(
            "term_map.csv is missing required columns: "
            + ", ".join(sorted(missing))
        )
    return term_map_df.copy()


def _require_term_meta(
    lookup: dict[str, dict[str, Any]],
    local_code: str,
    *,
    table_name: str,
    field: str,
) -> dict[str, Any]:
    if local_code not in lookup:
        raise ValueError(
            f"Missing canonical terminology for {table_name}.{field} value '{local_code}'. "
            "L3 must run against canonical local codes with a matching term_map.csv."
        )
    return lookup[local_code]


def _sorted_unique_codes(values: pd.Series) -> list[str]:
    codes = []
    for value in values.dropna().tolist():
        if is_null(value):
            continue
        codes.append(str(value))
    return sorted(set(codes))


def _apply_mapping(
    df: pd.DataFrame,
    *,
    code_field: str,
    target_field: str,
    mapping: dict[str, str],
) -> int:
    cells_affected = 0
    for local_code, alias in mapping.items():
        mask = df[code_field].astype(str) == local_code
        if not mask.any():
            continue
        current = df.loc[mask, target_field].astype(str)
        cells_affected += int((current != alias).sum())
        df.loc[mask, target_field] = alias
    return cells_affected


def _replace_code_values(
    df: pd.DataFrame,
    *,
    code_field: str,
    mapping: dict[str, str],
) -> int:
    cells_affected = 0
    for local_code, emitted in mapping.items():
        mask = df[code_field].astype(str) == local_code
        if not mask.any():
            continue
        cells_affected += int(mask.sum())
        df.loc[mask, code_field] = emitted
    return cells_affected


def _med_policy(
    config: dict[str, Any],
    *,
    standard_code: str,
    relationship_type: str,
):
    policy_path = config.get("terminology_policy_path", "configs/eval/drug_terminology_policy.yaml")
    return resolve_medication_terminology_policy(
        standard_code=standard_code,
        relationship_type=relationship_type,
        path=policy_path,
    )


def _choose_lab_alias(
    meta: dict[str, Any],
    *,
    alias_pools: dict[str, list[str]],
    used_aliases: set[str],
    rng: np.random.Generator,
) -> str:
    standard_code = str(meta["standard_code"])
    candidates = list(alias_pools.get(standard_code) or [])
    if not candidates:
        candidates = [_fallback_lab_alias(meta)]
    return _choose_unique_candidate(candidates, used_aliases=used_aliases, rng=rng, fallback_suffix=standard_code)


def _choose_medication_alias(
    meta: dict[str, Any],
    *,
    alias_pools: dict[str, list[str]],
    used_aliases: set[str],
    rng: np.random.Generator,
) -> str:
    standard_code = str(meta["standard_code"])
    candidates = list(alias_pools.get(standard_code) or [])
    if not candidates:
        candidates = [_fallback_medication_alias(str(meta["local_name"]))]
    return _choose_unique_candidate(candidates, used_aliases=used_aliases, rng=rng, fallback_suffix=standard_code)


def _choose_generic_alias(
    original_generic: str,
    *,
    alias_pools: dict[str, list[str]],
    rng: np.random.Generator,
) -> str:
    normalized = original_generic.strip().lower()
    candidates = list(alias_pools.get(normalized) or [])
    if candidates:
        return str(candidates[int(rng.integers(0, len(candidates)))])

    if "/" in normalized:
        parts = [part.strip().title() for part in normalized.split("/") if part.strip()]
        return "/".join(parts) if parts else original_generic
    return normalized.title()


def _choose_lab_code_alias(
    meta: dict[str, Any],
    *,
    code_templates: dict[str, list[str]],
    rng: np.random.Generator,
) -> str:
    family = _lab_code_family(str(meta["local_name"]))
    template = _choose_template(code_templates, family=family, rng=rng)
    return _render_code(template, local_code=str(meta["local_code"]), offset=700)


def _choose_med_code_alias(
    meta: dict[str, Any],
    *,
    code_templates: dict[str, list[str]],
    rng: np.random.Generator,
) -> str:
    family = _med_code_family(str(meta["local_name"]))
    template = _choose_template(code_templates, family=family, rng=rng)
    return _render_code(template, local_code=str(meta["local_code"]), offset=2400)


def _choose_template(
    code_templates: dict[str, list[str]],
    *,
    family: str,
    rng: np.random.Generator,
) -> str:
    candidates = list(code_templates.get(family) or code_templates.get("general") or ["SRC-{number:04d}"])
    return str(candidates[int(rng.integers(0, len(candidates)))])


def _render_code(template: str, *, local_code: str, offset: int) -> str:
    number = _local_code_number(local_code) + offset
    return template.format(number=number)


def _local_code_number(local_code: str) -> int:
    match = re.search(r"(\d+)$", local_code)
    if match is None:
        raise ValueError(f"Could not extract numeric suffix from canonical local code '{local_code}'.")
    return int(match.group(1))


def _choose_unique_candidate(
    candidates: list[str],
    *,
    used_aliases: set[str],
    rng: np.random.Generator,
    fallback_suffix: str,
) -> str:
    if not candidates:
        raise ValueError("Expected at least one terminology alias candidate.")

    order = list(range(len(candidates)))
    if len(order) > 1:
        start = int(rng.integers(0, len(order)))
        order = order[start:] + order[:start]

    for idx in order:
        candidate = str(candidates[idx]).strip()
        if candidate and candidate not in used_aliases:
            return candidate

    candidate = str(candidates[0]).strip()
    return f"{candidate} [{fallback_suffix}]"


def _fallback_lab_alias(meta: dict[str, Any]) -> str:
    local_name = str(meta["local_name"])
    standard_code = str(meta["standard_code"])
    cleaned = _clean_lab_name(local_name)
    if standard_code == "33914-3":
        return "eGFR MDRD"
    if standard_code == "10230-1":
        return "LVEF"
    if "nyha" in local_name.lower() and "functional" in local_name.lower():
        return "NYHA functional class"
    if "nyha" in local_name.lower():
        return "NYHA objective assessment"

    specimen_cue = _specimen_cue(local_name)
    if specimen_cue:
        return f"{cleaned}, {specimen_cue}"
    return cleaned


def _clean_lab_name(local_name: str) -> str:
    name = local_name.strip()
    lower = name.lower()
    replacements = {
        "hemoglobin a1c/hemoglobin.total": "HbA1c",
        "hemoglobin a1c": "HbA1c",
        "hemoglobin.total": "Hgb",
        "hematocrit": "Hct",
        "leukocytes": "WBC",
        "erythrocytes": "RBC",
        "erythrocyte [distwidth]": "RDW",
        "platelets": "Plt",
        "platelet distribution width": "PDW",
        "platelet [entitic mean volume]": "MPV",
        "mcv [entitic mean volume]": "MCV",
        "glomerular filtration rate": "eGFR",
        "left ventricular ejection fraction": "LVEF",
        "thyrotropin": "TSH",
        "thyroxine": "Free T4",
        "natriuretic peptide.b prohormone n-terminal": "NT-proBNP",
        "troponin i.cardiac": "hs-TnI",
    }
    for needle, replacement in replacements.items():
        if needle in lower:
            return replacement

    name = re.sub(r"\[[^\]]+\]", "", name)
    name = re.sub(r"\bin (blood|serum or plasma)\b", "", name, flags=re.IGNORECASE)
    name = name.replace("/", " ")
    name = name.replace(".", " ")
    name = re.sub(r"\s+", " ", name).strip(" -_,")
    return name.title() if name else local_name


def _specimen_cue(local_name: str) -> str:
    lower = local_name.lower()
    if "serum or plasma" in lower:
        return "serum"
    if "blood" in lower:
        return "WB"
    return ""


def _fallback_medication_alias(local_name: str) -> str:
    alias = local_name.strip().lower()
    replacements = [
        (" mg/ml ", " mg/mL "),
        (" mcg/actuat ", " mcg/act "),
        (" mg ", " mg "),
        (" mcg ", " mcg "),
        (" oral tablet", " tab"),
        (" oral capsule", " cap"),
        (" extended release", " ER"),
        (" delayed release", " DR"),
        (" inhalation suspension", " inh susp"),
        (" inhalation solution", " neb sol"),
        (" inhalation aerosol", " inhaler"),
        (" injection solution", " inj"),
        (" injectable solution", " inj"),
        (" injectable", " inj"),
        (" suspension", " susp"),
        (" solution", " sol"),
    ]
    for old, new in replacements:
        alias = alias.replace(old, new)

    alias = re.sub(r"\s+", " ", alias).strip()
    if alias and alias[0].isalpha():
        alias = alias[0].lower() + alias[1:]
    return alias


def _lab_code_family(local_name: str) -> str:
    lower = local_name.lower()
    if any(token in lower for token in ["hemoglobin", "hematocrit", "platelet", "erythrocyte", "leukocyte", "mcv", "mch", "mchc", "rdw"]):
        return "hematology"
    if any(token in lower for token in ["troponin", "bnp", "nyha", "ejection fraction"]):
        return "cardio"
    if any(token in lower for token in ["thyrotropin", "thyroxine", "a1c"]):
        return "endocrine"
    if any(token in lower for token in ["score", "assessment"]):
        return "score"
    return "chemistry"


def _med_code_family(local_name: str) -> str:
    lower = local_name.lower()
    if "inhalation" in lower or "inhaler" in lower:
        return "inhalation"
    if "inject" in lower:
        return "injectable"
    if "tablet" in lower or "capsule" in lower:
        return "oral"
    return "general"


def _lab_alias_notes(standard_code: str, alias: str) -> str:
    protected_codes = {
        "49765-1",
        "17861-6",
        "20565-8",
        "2028-9",
        "2069-3",
        "2075-0",
        "38483-4",
        "2160-0",
        "2339-0",
        "2345-7",
        "6298-4",
        "2823-3",
        "2947-0",
        "2951-2",
        "6299-2",
        "3094-0",
    }
    if standard_code in protected_codes:
        return f"Specimen cue preserved in emitted alias '{alias}'."
    return ""
