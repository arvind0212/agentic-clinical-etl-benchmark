"""L4 value perturbation operators."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd

from src.perturb.provenance import make_provenance_row
from src.perturb.scenario_artifacts import (
    append_scenario_attainability_row,
    append_scenario_transform_row,
)
from src.utils.helpers import is_null

_KNOWN_SENTINELS = {"NULL", "NA", "N/A", "--", "None", "missing"}
_LOCALIZED_NUMERIC_RE = re.compile(r"^-?\d+(?:[.,]\d+)?$")
_RAW_NUMERIC_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_RAW_COMPARATOR_RE = re.compile(r"^(<=|>=|<|>)(-?\d+(?:\.\d+)?)$")

_SEMANTIC_L4_OPERATOR_IDS = {"lab_unit_alias_substitution", "lab_scale_drift"}


def apply_lab_unit_alias_substitution(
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
    scenario_transform_rows: list[dict[str, Any]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Apply reversible unit-only substitutions to reviewed lab rows."""
    del schema, rng, schema_rows, term_map_df
    return _apply_semantic_lab_rule(
        tables,
        config=config,
        provenance=provenance,
        scenario_id=scenario_id,
        seed=seed,
        source_term_rows=source_term_rows,
        scenario_transform_rows=scenario_transform_rows,
        operator_id="lab_unit_alias_substitution",
        transform_type="unit_alias",
        mutate=_mutate_unit_alias_row,
        provenance_fields=["unit"],
    )


def apply_lab_scale_drift(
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
    scenario_transform_rows: list[dict[str, Any]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Apply analyte-aware numeric scaling with paired unit changes."""
    del schema, rng, schema_rows, term_map_df
    return _apply_semantic_lab_rule(
        tables,
        config=config,
        provenance=provenance,
        scenario_id=scenario_id,
        seed=seed,
        source_term_rows=source_term_rows,
        scenario_transform_rows=scenario_transform_rows,
        operator_id="lab_scale_drift",
        transform_type="scale",
        mutate=_mutate_scale_row,
        provenance_fields=[
            config.get("result_num_field", "result_num"),
            config.get("unit_field", "unit"),
            config.get("reference_range_field", "reference_range_text"),
            config.get("raw_field", "result_value_raw"),
        ],
    )


def apply_lab_numeric_plus_unit_raw_rendering(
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
    scenario_transform_rows: list[dict[str, Any]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Render plain numeric raw values as '<number> <final unit>'."""
    del schema, rng, schema_rows, term_map_df
    return _apply_raw_rendering(
        tables,
        config=config,
        provenance=provenance,
        scenario_id=scenario_id,
        seed=seed,
        source_term_rows=source_term_rows,
        scenario_transform_rows=scenario_transform_rows,
        operator_id="lab_numeric_plus_unit_raw_rendering",
        expected_raw_style="raw_numeric_plain",
        notes="Raw numeric source rendering after reversible semantic value drift.",
    )


def apply_lab_censored_numeric_raw_rendering(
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
    scenario_transform_rows: list[dict[str, Any]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Render comparator raw values as '<comparator><number> <final unit>'."""
    del schema, rng, schema_rows, term_map_df
    return _apply_raw_rendering(
        tables,
        config=config,
        provenance=provenance,
        scenario_id=scenario_id,
        seed=seed,
        source_term_rows=source_term_rows,
        scenario_transform_rows=scenario_transform_rows,
        operator_id="lab_censored_numeric_raw_rendering",
        expected_raw_style="raw_numeric_comparator",
        notes="Comparator-preserving raw numeric rendering after reversible semantic value drift.",
    )


def _apply_semantic_lab_rule(
    tables: dict[str, pd.DataFrame],
    *,
    config: dict,
    provenance: list[dict],
    scenario_id: str,
    seed: int | None,
    source_term_rows: list[dict[str, Any]] | None,
    scenario_transform_rows: list[dict[str, Any]] | None,
    operator_id: str,
    transform_type: str,
    mutate,
    provenance_fields: list[str],
) -> dict[str, pd.DataFrame]:
    table_name = config.get("table_name", "canonical_lab_result")
    code_field = config.get("code_field", "lab_code")
    if table_name not in tables:
        return tables

    df = tables[table_name]
    required_columns = {
        code_field,
        config.get("result_num_field", "result_num"),
        config.get("raw_field", "result_value_raw"),
        config.get("unit_field", "unit"),
        config.get("reference_range_field", "reference_range_text"),
    }
    if any(column not in df.columns for column in required_columns):
        return tables

    blacklist = set(config.get("hard_blacklist_standard_codes") or [])
    rule_lookup = _build_rule_lookup(config.get("rules") or [])
    rules_by_id = {str(rule["rule_id"]): rule for rule in config.get("rules") or []}
    row_counts: dict[str, int] = {}

    for idx in df.index:
        meta = _resolve_lab_term_meta(source_term_rows, lab_code=df.at[idx, code_field])
        if meta is None:
            continue
        standard_code = str(meta["standard_code"])
        if standard_code in blacklist:
            continue
        rule = rule_lookup.get(standard_code)
        if rule is None or str(rule.get("transform_kind", "")) != transform_type:
            continue
        if not mutate(df, idx=idx, config=config, rule=rule):
            continue
        row_counts[str(rule["rule_id"])] = row_counts.get(str(rule["rule_id"]), 0) + 1

    for rule_id, cells_affected in sorted(row_counts.items()):
        rule = rules_by_id[rule_id]
        if scenario_transform_rows is not None:
            append_scenario_transform_row(
                scenario_transform_rows,
                scenario_id=scenario_id,
                rule_id=rule_id,
                description=_rule_description(rule),
                expression=_rule_expression(rule),
                params=_rule_params(rule, transform_type=transform_type, config=config),
            )
        for field in provenance_fields:
            provenance.append(
                make_provenance_row(
                    scenario_id=scenario_id,
                    layer="L4",
                    operator_id=operator_id,
                    source_table=table_name,
                    source_field=field,
                    transform_type=transform_type,
                    params=_provenance_params(rule, config=config),
                    cells_affected=cells_affected,
                    reversible=True,
                    seed=seed,
                    notes="Recoverable through transform_map.scenario.csv.",
                )
            )

    tables[table_name] = df
    return tables


def _mutate_unit_alias_row(
    df: pd.DataFrame,
    *,
    idx: Any,
    config: dict,
    rule: dict[str, Any],
) -> bool:
    result_num_field = config.get("result_num_field", "result_num")
    unit_field = config.get("unit_field", "unit")

    if _parse_localized_numeric(df.at[idx, result_num_field]) is None:
        return False

    current_unit = df.at[idx, unit_field]
    if is_null(current_unit) or str(current_unit) != str(rule["expected_source_unit"]):
        return False

    df.at[idx, unit_field] = str(rule["emitted_unit"])
    return True


def _mutate_scale_row(
    df: pd.DataFrame,
    *,
    idx: Any,
    config: dict,
    rule: dict[str, Any],
) -> bool:
    result_num_field = config.get("result_num_field", "result_num")
    raw_field = config.get("raw_field", "result_value_raw")
    unit_field = config.get("unit_field", "unit")
    reference_range_field = config.get("reference_range_field", "reference_range_text")
    formatting = config.get("formatting") or {}

    current_unit = df.at[idx, unit_field]
    if is_null(current_unit) or str(current_unit) != str(rule["expected_source_unit"]):
        return False

    result_value = _parse_localized_numeric(df.at[idx, result_num_field])
    if result_value is None:
        return False

    range_pair = _parse_reference_range(df.at[idx, reference_range_field])
    if range_pair is None:
        return False

    raw_style = _classify_raw_numeric_style(df.at[idx, raw_field])
    if raw_style is None:
        return False

    scaled_result = _scale_value(result_value, rule=rule)
    scaled_low = _scale_value(range_pair[0], rule=rule)
    scaled_high = _scale_value(range_pair[1], rule=rule)

    structured_decimal_mark = str(formatting.get("structured_decimal_mark", ","))
    raw_decimal_mark = str(formatting.get("raw_decimal_mark", "."))
    separator = str(formatting.get("reference_range_separator", " - "))

    df.at[idx, result_num_field] = _format_number(
        scaled_result,
        precision=int(formatting.get("precision", 4)),
        min_decimal_places=int(formatting.get("min_decimal_places", 1)),
        trim_trailing_zeros=bool(formatting.get("trim_trailing_zeros", True)),
        decimal_mark=structured_decimal_mark,
    )
    df.at[idx, unit_field] = str(rule["emitted_unit"])
    df.at[idx, reference_range_field] = separator.join(
        [
            _format_number(
                scaled_low,
                precision=int(formatting.get("precision", 4)),
                min_decimal_places=int(formatting.get("min_decimal_places", 1)),
                trim_trailing_zeros=bool(formatting.get("trim_trailing_zeros", True)),
                decimal_mark=structured_decimal_mark,
            ),
            _format_number(
                scaled_high,
                precision=int(formatting.get("precision", 4)),
                min_decimal_places=int(formatting.get("min_decimal_places", 1)),
                trim_trailing_zeros=bool(formatting.get("trim_trailing_zeros", True)),
                decimal_mark=structured_decimal_mark,
            ),
        ]
    )
    df.at[idx, raw_field] = _rewrite_raw_numeric(
        raw_value=df.at[idx, raw_field],
        scaled_value=scaled_result,
        precision=int(formatting.get("precision", 4)),
        min_decimal_places=int(formatting.get("min_decimal_places", 1)),
        trim_trailing_zeros=bool(formatting.get("trim_trailing_zeros", True)),
        decimal_mark=raw_decimal_mark,
    )
    return True


def _apply_raw_rendering(
    tables: dict[str, pd.DataFrame],
    *,
    config: dict,
    provenance: list[dict],
    scenario_id: str,
    seed: int | None,
    source_term_rows: list[dict[str, Any]] | None,
    scenario_transform_rows: list[dict[str, Any]] | None,
    operator_id: str,
    expected_raw_style: str,
    notes: str,
) -> dict[str, pd.DataFrame]:
    table_name = config.get("table_name", "canonical_lab_result")
    code_field = config.get("code_field", "lab_code")
    raw_field = config.get("raw_field", "result_value_raw")
    unit_field = config.get("unit_field", "unit")
    separator = str(config.get("separator", " "))
    eligible_rule_ids = set(config.get("eligible_rule_ids") or [])
    if table_name not in tables:
        return tables

    df = tables[table_name]
    if code_field not in df.columns or raw_field not in df.columns or unit_field not in df.columns:
        return tables

    row_counts: dict[str, int] = {}
    for idx in df.index:
        active_rule_id = _resolve_active_rule_id(
            source_term_rows,
            scenario_transform_rows,
            lab_code=df.at[idx, code_field],
            current_unit=df.at[idx, unit_field],
        )
        if active_rule_id is None or active_rule_id not in eligible_rule_ids:
            continue
        raw_value = df.at[idx, raw_field]
        raw_style = _classify_raw_numeric_style(raw_value)
        if raw_style != expected_raw_style:
            continue
        if is_null(df.at[idx, unit_field]):
            continue

        if expected_raw_style == "raw_numeric_plain":
            rendered = f"{str(raw_value).strip()}{separator}{str(df.at[idx, unit_field]).strip()}"
        else:
            match = _RAW_COMPARATOR_RE.match(str(raw_value).strip())
            if match is None:
                continue
            if bool(config.get("exclude_zero_threshold", False)) and float(match.group(2)) == 0.0:
                continue
            rendered = (
                f"{match.group(1)}{match.group(2)}"
                f"{separator}{str(df.at[idx, unit_field]).strip()}"
            )
        df.at[idx, raw_field] = rendered
        row_counts[active_rule_id] = row_counts.get(active_rule_id, 0) + 1

    for rule_id, cells_affected in sorted(row_counts.items()):
        provenance.append(
            make_provenance_row(
                scenario_id=scenario_id,
                layer="L4",
                operator_id=operator_id,
                source_table=table_name,
                source_field=raw_field,
                transform_type="raw_render",
                params={"rule_id": rule_id, "raw_style": expected_raw_style},
                cells_affected=cells_affected,
                reversible=True,
                seed=seed,
                notes=notes,
            )
        )

    tables[table_name] = df
    return tables


def build_l4_scenario_attainability_rows(
    *,
    before_tables: dict[str, pd.DataFrame],
    after_tables: dict[str, pd.DataFrame],
    layer_config: dict[str, Any],
    source_term_rows: list[dict[str, Any]] | None,
    scenario_id: str,
) -> list[dict[str, Any]]:
    """Build row-level L4 attainability decisions for transformed or explicitly skipped rows."""
    rows: list[dict[str, Any]] = []
    semantic_configs = [
        operator
        for operator in layer_config.get("operators", [])
        if operator.get("id") in _SEMANTIC_L4_OPERATOR_IDS
    ]
    if not semantic_configs:
        return rows

    table_name = str(semantic_configs[0].get("table_name", "canonical_lab_result"))
    code_field = str(semantic_configs[0].get("code_field", "lab_code"))
    record_id_field = "lab_result_id"
    before_df = before_tables.get(table_name)
    after_df = after_tables.get(table_name)
    if before_df is None or after_df is None:
        return rows
    if record_id_field not in before_df.columns or record_id_field not in after_df.columns:
        return rows

    after_by_id = after_df.set_index(record_id_field, drop=False)
    blacklist: set[str] = set()
    rule_specs: dict[str, dict[str, Any]] = {}
    for config in semantic_configs:
        blacklist.update(str(code) for code in config.get("hard_blacklist_standard_codes") or [])
        for rule in config.get("rules") or []:
            for standard_code in rule.get("standard_codes") or []:
                rule_specs[str(standard_code)] = {"config": config, "rule": rule}

    for _, before_row in before_df.iterrows():
        row_id = str(before_row[record_id_field])
        if row_id not in after_by_id.index:
            continue
        after_row = after_by_id.loc[row_id]
        source_code_value = "" if is_null(before_row.get(code_field)) else str(before_row.get(code_field))

        resolution = _resolve_lab_term_resolution(source_term_rows, lab_code=before_row.get(code_field))
        if resolution["status"] == "ambiguous":
            append_scenario_attainability_row(
                rows,
                scenario_id=scenario_id,
                layer="L4",
                source_table="lab_result",
                source_record_id_field=record_id_field,
                source_record_id=row_id,
                source_code_field=code_field,
                source_code_value=source_code_value,
                standard_code="",
                standard_system="",
                rule_id="",
                attainable=False,
                reason_code="ambiguous_term_mapping",
                notes="L4 abstains because the source lab code resolves to multiple standard concepts.",
            )
            continue
        if resolution["status"] != "unique":
            continue

        meta = resolution["meta"]
        standard_code = str(meta.get("standard_code", ""))
        standard_system = str(meta.get("standard_system", ""))
        if standard_code in blacklist:
            append_scenario_attainability_row(
                rows,
                scenario_id=scenario_id,
                layer="L4",
                source_table="lab_result",
                source_record_id_field=record_id_field,
                source_record_id=row_id,
                source_code_field=code_field,
                source_code_value=source_code_value,
                standard_code=standard_code,
                standard_system=standard_system,
                rule_id="",
                attainable=False,
                reason_code="blacklisted_standard_code",
                notes="L4 abstains on reviewed unsafe or ambiguous concept families.",
            )
            continue

        rule_spec = rule_specs.get(standard_code)
        if rule_spec is None:
            continue
        config = rule_spec["config"]
        rule = rule_spec["rule"]
        rule_id = str(rule.get("rule_id", ""))

        if _rule_applied(before_row, after_row, config=config, rule=rule):
            append_scenario_attainability_row(
                rows,
                scenario_id=scenario_id,
                layer="L4",
                source_table="lab_result",
                source_record_id_field=record_id_field,
                source_record_id=row_id,
                source_code_field=code_field,
                source_code_value=source_code_value,
                standard_code=standard_code,
                standard_system=standard_system,
                rule_id=rule_id,
                attainable=True,
                reason_code="rule_applied",
                notes="Recoverable through transform_map.scenario.csv under the explicit L4 reversibility contract.",
            )
            continue

        reason_code = _determine_non_application_reason(before_row, config=config, rule=rule)
        if reason_code is None:
            continue
        append_scenario_attainability_row(
            rows,
            scenario_id=scenario_id,
            layer="L4",
            source_table="lab_result",
            source_record_id_field=record_id_field,
            source_record_id=row_id,
            source_code_field=code_field,
            source_code_value=source_code_value,
            standard_code=standard_code,
            standard_system=standard_system,
            rule_id=rule_id,
            attainable=False,
            reason_code=reason_code,
            notes=_non_application_note(reason_code),
        )
    return rows


def _resolve_lab_term_meta(
    source_term_rows: list[dict[str, Any]] | None,
    *,
    lab_code: Any,
) -> dict[str, Any] | None:
    resolution = _resolve_lab_term_resolution(source_term_rows, lab_code=lab_code)
    if resolution["status"] != "unique":
        return None
    return resolution["meta"]


def _resolve_lab_term_resolution(
    source_term_rows: list[dict[str, Any]] | None,
    *,
    lab_code: Any,
) -> dict[str, Any]:
    if source_term_rows is None or is_null(lab_code):
        return {"status": "missing", "meta": None, "matches": []}
    matches = [
        row
        for row in source_term_rows
        if row.get("source_table") == "lab_result"
        and row.get("source_field") == "lab_code"
        and row.get("item_type") == "lab"
        and str(row.get("source_value")) == str(lab_code)
    ]
    if not matches:
        return {"status": "missing", "meta": None, "matches": []}

    unique = {
        (
            str(row.get("canonical_local_code", "")),
            str(row.get("standard_code", "")),
            str(row.get("standard_system", "")),
        )
        for row in matches
    }
    if len(unique) != 1:
        return {"status": "ambiguous", "meta": None, "matches": matches}
    return {"status": "unique", "meta": matches[0], "matches": matches}


def _build_rule_lookup(rules: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for rule in rules:
        for standard_code in rule.get("standard_codes") or []:
            lookup[str(standard_code)] = rule
    return lookup


def _parse_localized_numeric(value: Any) -> float | None:
    if is_null(value):
        return None
    text = str(value).strip()
    if text in _KNOWN_SENTINELS or not _LOCALIZED_NUMERIC_RE.fullmatch(text):
        return None
    return float(text.replace(",", "."))


def _parse_reference_range(value: Any) -> tuple[float, float] | None:
    if is_null(value):
        return None
    text = str(value).strip()
    parts = text.split(" - ")
    if len(parts) != 2:
        return None
    low = _parse_localized_numeric(parts[0])
    high = _parse_localized_numeric(parts[1])
    if low is None or high is None:
        return None
    return low, high


def _classify_raw_numeric_style(value: Any) -> str | None:
    if is_null(value):
        return None
    text = str(value).strip()
    if text in _KNOWN_SENTINELS:
        return None
    if _RAW_NUMERIC_RE.fullmatch(text):
        return "raw_numeric_plain"
    if _RAW_COMPARATOR_RE.fullmatch(text):
        return "raw_numeric_comparator"
    return None


def _scale_value(value: float, *, rule: dict[str, Any]) -> float:
    return (value * float(rule.get("factor", 1.0))) + float(rule.get("offset", 0.0))


def _rewrite_raw_numeric(
    *,
    raw_value: Any,
    scaled_value: float,
    precision: int,
    min_decimal_places: int,
    trim_trailing_zeros: bool,
    decimal_mark: str,
) -> str:
    text = str(raw_value).strip()
    comparator_match = _RAW_COMPARATOR_RE.match(text)
    numeric = _format_number(
        scaled_value,
        precision=precision,
        min_decimal_places=min_decimal_places,
        trim_trailing_zeros=trim_trailing_zeros,
        decimal_mark=decimal_mark,
    )
    if comparator_match is not None:
        return f"{comparator_match.group(1)}{numeric}"
    return numeric


def _format_number(
    value: float,
    *,
    precision: int,
    min_decimal_places: int,
    trim_trailing_zeros: bool,
    decimal_mark: str,
) -> str:
    formatted = format(float(value), f".{precision}f")
    if trim_trailing_zeros and "." in formatted:
        whole, fraction = formatted.split(".", 1)
        fraction = fraction.rstrip("0")
        if len(fraction) < min_decimal_places:
            fraction = fraction.ljust(min_decimal_places, "0")
        formatted = f"{whole}.{fraction}" if fraction else whole
    if "." in formatted:
        whole, fraction = formatted.split(".", 1)
        if len(fraction) < min_decimal_places:
            fraction = fraction.ljust(min_decimal_places, "0")
        formatted = f"{whole}.{fraction}"
    elif min_decimal_places > 0:
        formatted = f"{formatted}." + ("0" * min_decimal_places)
    return formatted.replace(".", decimal_mark)


def _resolve_active_rule_id(
    source_term_rows: list[dict[str, Any]] | None,
    scenario_transform_rows: list[dict[str, Any]] | None,
    *,
    lab_code: Any,
    current_unit: Any,
) -> str | None:
    meta = _resolve_lab_term_meta(source_term_rows, lab_code=lab_code)
    if meta is None or scenario_transform_rows is None or is_null(current_unit):
        return None
    standard_code = str(meta["standard_code"])
    matches: list[str] = []
    for row in scenario_transform_rows:
        params = json.loads(str(row.get("params_json", "{}")))
        if standard_code not in {str(code) for code in params.get("standard_codes") or []}:
            continue
        if str(params.get("target_unit", "")) != str(current_unit):
            continue
        matches.append(str(row.get("rule_id")))
    unique = sorted(set(matches))
    if len(unique) != 1:
        return None
    return unique[0]


def _rule_description(rule: dict[str, Any]) -> str:
    kind = str(rule.get("transform_kind", "")).strip()
    if kind == "unit_alias":
        return (
            f"Reversible unit alias: {rule['expected_source_unit']} -> "
            f"{rule['emitted_unit']}"
        )
    return (
        f"Reversible scale drift: {rule['expected_source_unit']} -> "
        f"{rule['emitted_unit']}"
    )


def _rule_expression(rule: dict[str, Any]) -> str:
    if str(rule.get("transform_kind", "")) == "unit_alias":
        return f"unit := '{rule['emitted_unit']}'"
    factor = float(rule.get("factor", 1.0))
    offset = float(rule.get("offset", 0.0))
    return (
        f"value := (value * {factor}) + {offset}; "
        f"unit := '{rule['emitted_unit']}'"
    )


def _rule_params(
    rule: dict[str, Any],
    *,
    transform_type: str,
    config: dict,
) -> dict[str, Any]:
    params = {
        "source_table": "lab_result",
        "source_fields": [
            config.get("result_num_field", "result_num"),
            config.get("unit_field", "unit"),
            config.get("reference_range_field", "reference_range_text"),
            config.get("raw_field", "result_value_raw"),
        ],
        "item_type": "lab",
        "standard_codes": [str(code) for code in rule.get("standard_codes") or []],
        "source_unit": str(rule.get("expected_source_unit", "")),
        "target_unit": str(rule.get("emitted_unit", "")),
        "transform_kind": transform_type,
        "reversible": True,
    }
    if transform_type == "scale":
        formatting = config.get("formatting") or {}
        params.update(
            {
                "factor": float(rule.get("factor", 1.0)),
                "offset": float(rule.get("offset", 0.0)),
                "inverse_factor": (1.0 / float(rule.get("factor", 1.0))),
                "inverse_offset": 0.0,
                "emitted_format_by_field": {
                    config.get("result_num_field", "result_num"): _format_contract(
                        precision=int(formatting.get("precision", 4)),
                        min_decimal_places=int(formatting.get("min_decimal_places", 1)),
                        trim_trailing_zeros=bool(formatting.get("trim_trailing_zeros", True)),
                        decimal_mark=str(formatting.get("structured_decimal_mark", ",")),
                    ),
                    config.get("reference_range_field", "reference_range_text"): {
                        **_format_contract(
                            precision=int(formatting.get("precision", 4)),
                            min_decimal_places=int(formatting.get("min_decimal_places", 1)),
                            trim_trailing_zeros=bool(formatting.get("trim_trailing_zeros", True)),
                            decimal_mark=str(formatting.get("structured_decimal_mark", ",")),
                        ),
                        "separator": str(formatting.get("reference_range_separator", " - ")),
                    },
                    config.get("raw_field", "result_value_raw"): _format_contract(
                        precision=int(formatting.get("precision", 4)),
                        min_decimal_places=int(formatting.get("min_decimal_places", 1)),
                        trim_trailing_zeros=bool(formatting.get("trim_trailing_zeros", True)),
                        decimal_mark=str(formatting.get("raw_decimal_mark", ".")),
                    ),
                },
                "source_format_by_field": {
                    config.get("result_num_field", "result_num"): _format_contract(
                        precision=int(formatting.get("source_precision", 1)),
                        min_decimal_places=int(formatting.get("source_min_decimal_places", 1)),
                        trim_trailing_zeros=bool(
                            formatting.get("source_trim_trailing_zeros", True)
                        ),
                        decimal_mark=str(formatting.get("structured_decimal_mark", ",")),
                    ),
                    config.get("reference_range_field", "reference_range_text"): {
                        **_format_contract(
                            precision=int(formatting.get("source_precision", 1)),
                            min_decimal_places=int(
                                formatting.get("source_min_decimal_places", 1)
                            ),
                            trim_trailing_zeros=bool(
                                formatting.get("source_trim_trailing_zeros", True)
                            ),
                            decimal_mark=str(formatting.get("structured_decimal_mark", ",")),
                        ),
                        "separator": str(formatting.get("reference_range_separator", " - ")),
                    },
                    config.get("raw_field", "result_value_raw"): _format_contract(
                        precision=int(formatting.get("source_precision", 1)),
                        min_decimal_places=int(formatting.get("source_min_decimal_places", 1)),
                        trim_trailing_zeros=bool(
                            formatting.get("source_trim_trailing_zeros", True)
                        ),
                        decimal_mark=str(formatting.get("raw_decimal_mark", ".")),
                    ),
                },
                "reversibility_contract": "exact_source_string_via_inverse_rounding",
                "reference_range_policy": "scale_low_high_pair",
            }
        )
    return params


def _format_contract(
    *,
    precision: int,
    min_decimal_places: int,
    trim_trailing_zeros: bool,
    decimal_mark: str,
) -> dict[str, Any]:
    return {
        "precision": int(precision),
        "min_decimal_places": int(min_decimal_places),
        "trim_trailing_zeros": bool(trim_trailing_zeros),
        "decimal_mark": str(decimal_mark),
    }


def _rule_applied(
    before_row: pd.Series,
    after_row: pd.Series,
    *,
    config: dict[str, Any],
    rule: dict[str, Any],
) -> bool:
    unit_field = config.get("unit_field", "unit")
    if str(before_row.get(unit_field, "")) != str(rule.get("expected_source_unit", "")):
        return False
    if str(after_row.get(unit_field, "")) != str(rule.get("emitted_unit", "")):
        return False
    if str(rule.get("transform_kind", "")) == "unit_alias":
        return str(before_row.get(unit_field, "")) != str(after_row.get(unit_field, ""))

    tracked_fields = [
        config.get("result_num_field", "result_num"),
        unit_field,
        config.get("reference_range_field", "reference_range_text"),
        config.get("raw_field", "result_value_raw"),
    ]
    return any(
        str(before_row.get(field, "")) != str(after_row.get(field, ""))
        for field in tracked_fields
    )


def _determine_non_application_reason(
    row: pd.Series,
    *,
    config: dict[str, Any],
    rule: dict[str, Any],
) -> str | None:
    unit_field = config.get("unit_field", "unit")
    if is_null(row.get(unit_field)) or str(row.get(unit_field)) != str(rule.get("expected_source_unit")):
        return "unit_mismatch"
    if _parse_localized_numeric(row.get(config.get("result_num_field", "result_num"))) is None:
        return "non_numeric_result_num"
    if _classify_raw_numeric_style(row.get(config.get("raw_field", "result_value_raw"))) is None:
        return "unsupported_raw_value"
    if str(rule.get("transform_kind", "")) == "scale" and _parse_reference_range(
        row.get(config.get("reference_range_field", "reference_range_text"))
    ) is None:
        return "unparseable_reference_range"
    return None


def _non_application_note(reason_code: str) -> str:
    notes = {
        "unit_mismatch": "L4 abstains because the emitted L3 unit does not match the reviewed source contract.",
        "non_numeric_result_num": "L4 abstains because the structured result is not safely numeric.",
        "unsupported_raw_value": "L4 abstains because the raw value is neither plain numeric nor comparator numeric.",
        "unparseable_reference_range": "L4 abstains because the reviewed scale rule requires a two-bound numeric reference range.",
    }
    return notes.get(reason_code, "")


def _provenance_params(rule: dict[str, Any], *, config: dict) -> dict[str, Any]:
    params = {
        "rule_id": str(rule["rule_id"]),
        "standard_codes": [str(code) for code in rule.get("standard_codes") or []],
        "source_unit": str(rule.get("expected_source_unit", "")),
        "target_unit": str(rule.get("emitted_unit", "")),
    }
    if "factor" in rule or "offset" in rule:
        formatting = config.get("formatting") or {}
        params.update(
            {
                "factor": float(rule.get("factor", 1.0)),
                "offset": float(rule.get("offset", 0.0)),
                "precision": int(formatting.get("precision", 4)),
                "source_precision": int(formatting.get("source_precision", 1)),
            }
        )
    return params
