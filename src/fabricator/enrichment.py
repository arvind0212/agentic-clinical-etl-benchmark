from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.fabricator.med_admin_generator import generate_med_admins, parse_frequency
from src.utils.helpers import (
    add_missing_schema_columns,
    format_dt,
    is_null,
    parse_dt,
    reorder_to_schema,
    weighted_choice,
)


def load_enrichment_rules(path: Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def enrich_dataset(
    tables: dict[str, Any],
    code_maps,
    *,
    rules: dict,
    schema: dict,
    seed: int | None = None,
) -> dict[str, Any]:
    import numpy as np

    rng_seed = seed if seed is not None else rules.get("seed", 0)
    rng = np.random.default_rng(rng_seed)

    enriched = {name: df.copy() for name, df in tables.items()}

    if "canonical_lab_result" in enriched:
        enriched["canonical_lab_result"] = enrich_labs(
            enriched["canonical_lab_result"],
            enriched.get("canonical_patient"),
            rules=rules,
            code_maps=code_maps,
            rng=rng,
        )

    if "canonical_med_order" in enriched:
        enriched["canonical_med_order"] = enrich_med_orders(
            enriched["canonical_med_order"],
            rules=rules,
            code_maps=code_maps,
            rng=rng,
        )

    if "canonical_med_order" in enriched and "canonical_encounter" in enriched:
        med_admins = generate_med_admins(
            enriched["canonical_med_order"],
            enriched["canonical_encounter"],
            rules=rules,
            rng=rng,
        )
        med_admins = add_missing_schema_columns(med_admins, table_name="canonical_med_admin", schema=schema)
        enriched["canonical_med_admin"] = reorder_to_schema(med_admins, table_name="canonical_med_admin", schema=schema)

    for name, df in enriched.items():
        enriched[name] = reorder_to_schema(df, table_name=name, schema=schema)

    return enriched


def enrich_labs(df, patient_df, *, rules: dict, code_maps, rng):
    import pandas as pd

    labs_rules = rules.get("labs") or {}
    defaults = labs_rules.get("defaults") or {}
    overrides = (labs_rules.get("by_standard_code") or {}).get("LOINC") or {}

    reverse_map = {local: original for original, local in (code_maps.lab_original_to_local or {}).items()}

    df = df.copy()
    _ensure_column(df, "specimen_type")
    _ensure_column(df, "collection_datetime")
    _ensure_column(df, "reference_range_low")
    _ensure_column(df, "reference_range_high")
    _ensure_column(df, "abnormal_flag")
    _ensure_column(df, "result_status")
    _ensure_column(df, "priority")
    _ensure_column(df, "result_text")
    _ensure_column(df, "result_value_raw")

    df["reference_range_low"] = pd.to_numeric(df["reference_range_low"], errors="coerce")
    df["reference_range_high"] = pd.to_numeric(df["reference_range_high"], errors="coerce")

    patient_sex = None
    if patient_df is not None and "patient_id" in patient_df.columns and "sex" in patient_df.columns:
        patient_sex = patient_df.set_index("patient_id")["sex"].to_dict()

    for idx, row in df.iterrows():
        local_code = row.get("test_code")
        std_code = reverse_map.get(str(local_code)) if local_code is not None else None
        rule = overrides.get(std_code) if std_code is not None else None

        specimen = _rule_value(rule, defaults, "specimen_type")
        if is_null(row.get("specimen_type")) and specimen:
            df.at[idx, "specimen_type"] = specimen

        result_unit = _rule_value(rule, defaults, "result_unit")
        if is_null(row.get("result_unit")) and result_unit:
            df.at[idx, "result_unit"] = result_unit

        result_dt = parse_dt(row.get("result_datetime"))
        if is_null(row.get("collection_datetime")) and result_dt is not None:
            offset_cfg = _rule_value(rule, defaults, "collection_offset_minutes") or {}
            offset_minutes = _rand_int(rng, offset_cfg.get("min", 15), offset_cfg.get("max", 240))
            collection_dt = result_dt - pd.Timedelta(minutes=offset_minutes)
            df.at[idx, "collection_datetime"] = format_dt(collection_dt)

        sex = None
        if patient_sex is not None:
            sex = patient_sex.get(str(row.get("patient_id")))
        range_cfg = _rule_value(rule, defaults, "reference_ranges") or {}
        low, high = _select_reference_range(range_cfg, sex)
        if is_null(row.get("reference_range_low")) and low is not None:
            df.at[idx, "reference_range_low"] = low
        if is_null(row.get("reference_range_high")) and high is not None:
            df.at[idx, "reference_range_high"] = high

        if is_null(row.get("abnormal_flag")):
            value = row.get("result_value")
            abnormal = _derive_abnormal_flag(value, low, high)
            if abnormal is not None:
                df.at[idx, "abnormal_flag"] = abnormal

        if is_null(row.get("result_status")):
            weights = _rule_value(rule, defaults, "result_status_weights") or {}
            choice = weighted_choice(rng, weights)
            if choice is not None:
                df.at[idx, "result_status"] = choice

        if is_null(row.get("priority")):
            weights = _rule_value(rule, defaults, "priority_weights") or {}
            choice = weighted_choice(rng, weights)
            if choice is not None:
                df.at[idx, "priority"] = choice

        if is_null(row.get("result_text")) and is_null(row.get("result_value")):
            raw = row.get("result_value_raw")
            if not is_null(raw):
                df.at[idx, "result_text"] = str(raw)

        value = row.get("result_value")
        if not is_null(value):
            raw_cfg = _rule_value(rule, defaults, "result_value_raw") or {}
            raw_text = _format_raw_result(value, raw_cfg, rng)
            df.at[idx, "result_value_raw"] = raw_text

        if is_null(row.get("comments")):
            templates = _rule_value(rule, defaults, "comments_templates") or []
            prob = float(_rule_value(rule, defaults, "comments_probability") or 0.0)
            if templates and prob > 0 and rng.random() < prob:
                df.at[idx, "comments"] = rng.choice(templates)

    return df


def enrich_med_orders(df, *, rules: dict, code_maps, rng):
    import pandas as pd

    med_rules = rules.get("med_orders") or {}
    defaults = med_rules.get("defaults") or {}
    overrides = (med_rules.get("by_standard_code") or {}).get("RxNorm") or {}

    reverse_map = {local: original for original, local in (code_maps.med_original_to_local or {}).items()}

    df = df.copy()
    for col in [
        "generic_name",
        "strength",
        "dose_value",
        "dose_unit",
        "route",
        "frequency",
        "form",
        "prn_flag",
        "order_datetime",
        "order_status",
        "quantity",
        "days_supply",
        "refills",
    ]:
        _ensure_column(df, col)

    for col in ["dose_value", "quantity", "days_supply", "refills"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["prn_flag"] = df["prn_flag"].astype("object")

    for idx, row in df.iterrows():
        local_code = row.get("drug_code")
        std_code = reverse_map.get(str(local_code)) if local_code is not None else None
        rule = overrides.get(std_code) if std_code is not None else None

        _maybe_set(df, idx, "generic_name", row.get("generic_name"), _rule_value(rule, defaults, "generic_name"))
        _maybe_set(df, idx, "strength", row.get("strength"), _rule_value(rule, defaults, "strength"))
        _maybe_set(df, idx, "dose_value", row.get("dose_value"), _rule_value(rule, defaults, "dose_value"))
        _maybe_set(df, idx, "dose_unit", row.get("dose_unit"), _rule_value(rule, defaults, "dose_unit"))
        _maybe_set(df, idx, "route", row.get("route"), _rule_value(rule, defaults, "route"))
        _maybe_set(df, idx, "frequency", row.get("frequency"), _rule_value(rule, defaults, "frequency"))
        _maybe_set(df, idx, "form", row.get("form"), _rule_value(rule, defaults, "form"))

        if is_null(row.get("prn_flag")):
            if rule and "prn_flag" in rule:
                df.at[idx, "prn_flag"] = bool(rule.get("prn_flag"))
            else:
                prob = float(_rule_value(rule, defaults, "prn_probability") or 0.0)
                df.at[idx, "prn_flag"] = bool(rng.random() < prob)

        if is_null(row.get("order_datetime")):
            start_dt = parse_dt(row.get("start_datetime"))
            if start_dt is not None:
                offset_cfg = _rule_value(rule, defaults, "order_offset_hours") or {}
                offset_hours = _rand_int(rng, offset_cfg.get("min", 0), offset_cfg.get("max", 24))
                order_dt = start_dt - pd.Timedelta(hours=offset_hours)
                df.at[idx, "order_datetime"] = format_dt(order_dt)

        if is_null(row.get("days_supply")):
            days = _derive_days_supply(
                row.get("start_datetime"),
                row.get("stop_datetime"),
                defaults.get("days_supply_range"),
                rng,
            )
            if days is not None:
                df.at[idx, "days_supply"] = days

        if is_null(row.get("order_status")):
            weights = _rule_value(rule, defaults, "order_status_weights") or {}
            status = weighted_choice(rng, weights)
            if status is None:
                stop_dt = parse_dt(row.get("stop_datetime"))
                status = "completed" if stop_dt is not None else "active"
            status = str(status).lower()
            if status not in {"active", "completed", "cancelled"}:
                status = "active"
            if status == "completed" and is_null(row.get("stop_datetime")):
                start_dt = parse_dt(row.get("start_datetime"))
                if start_dt is not None:
                    days_supply = df.at[idx, "days_supply"] if "days_supply" in df.columns else None
                    derived_stop = _derive_stop_from_days_supply(start_dt, days_supply)
                    df.at[idx, "stop_datetime"] = format_dt(derived_stop)
            df.at[idx, "order_status"] = status

        if is_null(row.get("quantity")):
            current_days_supply = df.at[idx, "days_supply"] if "days_supply" in df.columns else row.get("days_supply")
            quantity = _derive_quantity(df.loc[idx], current_days_supply)
            if quantity is not None:
                df.at[idx, "quantity"] = quantity

        if is_null(row.get("refills")):
            weights = _rule_value(rule, defaults, "refills_weights") or {}
            choice = weighted_choice(rng, weights)
            if choice is not None:
                df.at[idx, "refills"] = int(choice)

    return df


def _derive_quantity(row, days_supply):
    if is_null(row.get("dose_value")):
        return None
    freq = parse_frequency(row.get("frequency"))
    times_per_day = freq.times_per_day if freq else 1
    try:
        days = int(days_supply) if days_supply is not None else None
    except (TypeError, ValueError):
        days = None
    if days is None:
        return None
    try:
        dose = float(row.get("dose_value"))
    except (TypeError, ValueError):
        return None
    return dose * times_per_day * days


def _derive_days_supply(start, stop, range_cfg, rng):

    start_dt = parse_dt(start)
    stop_dt = parse_dt(stop)
    if start_dt is not None and stop_dt is not None and stop_dt >= start_dt:
        days = (stop_dt - start_dt).days
        return max(1, days)

    if not range_cfg:
        return None
    min_days = int(range_cfg.get("min", 1))
    max_days = int(range_cfg.get("max", min_days))
    return int(rng.integers(min_days, max_days + 1))


def _derive_stop_from_days_supply(start_dt, days_supply):
    import pandas as pd

    if days_supply is None or (isinstance(days_supply, float) and pd.isna(days_supply)):
        days_supply = 1
    try:
        days = int(days_supply)
    except (TypeError, ValueError):
        days = 1
    days = max(1, days)
    return start_dt + pd.Timedelta(days=days)


def _rule_value(rule: dict | None, defaults: dict, key: str):
    if rule and key in rule:
        return rule.get(key)
    return defaults.get(key)


def _weight_probability(weights: dict[str, float], key: str) -> float:
    if not weights:
        return 0.0
    total = sum(float(v) for v in weights.values())
    if total <= 0:
        return 0.0
    return float(weights.get(key, 0.0)) / total


def _select_reference_range(cfg: dict, sex: str | None):
    if not cfg:
        return None, None
    if sex:
        by_sex = cfg.get("by_sex") or {}
        entry = by_sex.get(str(sex).upper())
        if entry:
            return entry.get("low"), entry.get("high")
    default = cfg.get("default") or {}
    return default.get("low"), default.get("high")


def _derive_abnormal_flag(value, low, high):
    if is_null(value):
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    if low is not None and val < float(low):
        return "L"
    if high is not None and val > float(high):
        return "H"
    return None


def _format_raw_result(value, raw_cfg: dict, rng):
    try:
        val = float(value)
    except (TypeError, ValueError):
        return str(value)
    operator_prob = float(raw_cfg.get("operator_prob", 0.0) or 0.0)
    if operator_prob > 0 and rng.random() < operator_prob:
        choices = raw_cfg.get("operator_choices") or ["<", ">"]
        op = rng.choice(choices)
        return f"{op}{val}"
    return f"{val}"


def _rand_int(rng, low, high):
    low = int(low)
    high = int(high)
    if high < low:
        high = low
    return int(rng.integers(low, high + 1))


def _ensure_column(df, column: str):
    import pandas as pd

    if column not in df.columns:
        df[column] = pd.Series([pd.NA] * len(df), dtype="string")


def _maybe_set(df, idx: int, column: str, existing: Any, value: Any):
    if is_null(existing) and value is not None:
        df.at[idx, column] = value
