from __future__ import annotations

from typing import Any

from src.utils.helpers import format_dt, make_sequential_ids, parse_dt, weighted_choice
from src.utils.med_frequency import FrequencySpec, parse_frequency


def generate_admin_schedule(
    start_dt,
    stop_dt,
    *,
    freq: FrequencySpec,
    prn: bool,
    rng,
):
    if start_dt is None or stop_dt is None:
        return []

    if prn:
        return _generate_prn_schedule(start_dt, stop_dt, rng)

    interval_hours = max(1, int(freq.interval_hours))
    times = []
    current = start_dt
    while current < stop_dt:
        times.append(current)
        current = current + _hours(interval_hours)
    return times


def generate_med_admins(
    med_orders,
    encounters,
    *,
    rules: dict,
    rng,
):
    import pandas as pd

    rows: list[dict[str, Any]] = []
    med_admin_rules = rules.get("med_admin") or {}
    orphan_fraction = float(med_admin_rules.get("orphan_fraction", 0.0) or 0.0)
    dose_variance_pct = float(med_admin_rules.get("dose_variance_pct", 0.0) or 0.0)
    admin_type_weights = med_admin_rules.get("admin_type_weights") or {"bolus": 1.0}
    max_admin_days = med_admin_rules.get("max_admin_days")

    for _, row in med_orders.iterrows():
        order_status = str(row.get("order_status") or "").strip().lower()
        if order_status == "cancelled":
            continue

        start_dt = parse_dt(row.get("start_datetime"))
        if start_dt is None:
            continue

        stop_dt = parse_dt(row.get("stop_datetime"))
        if stop_dt is None:
            stop_dt = _derive_stop_from_days_supply(start_dt, row.get("days_supply"))

        if max_admin_days is not None:
            try:
                cap_days = int(max_admin_days)
            except (TypeError, ValueError):
                cap_days = None
            if cap_days and cap_days > 0:
                cap_stop = start_dt + _hours(24 * cap_days)
                if stop_dt > cap_stop:
                    stop_dt = cap_stop

        if stop_dt <= start_dt:
            continue

        freq_value = row.get("frequency") or "QD"
        freq = parse_frequency(freq_value) or FrequencySpec(times_per_day=1, interval_hours=24, label="QD")
        prn_flag = _truthy(row.get("prn_flag"))

        admin_times = generate_admin_schedule(start_dt, stop_dt, freq=freq, prn=prn_flag, rng=rng)
        if not admin_times:
            continue

        for admin_dt in admin_times:
            dose_value = row.get("dose_value")
            dose_unit = row.get("dose_unit")
            dose_given = _apply_variance(dose_value, dose_variance_pct, rng)
            dose_given_unit = dose_unit if dose_unit is not None else "unit"

            admin_type = weighted_choice(rng, admin_type_weights) or "bolus"
            admin_end = None
            if admin_type == "continuous":
                admin_end = admin_dt + _hours(freq.interval_hours)
                if admin_end > stop_dt:
                    admin_end = stop_dt

            rows.append(
                {
                    "med_admin_id": None,
                    "med_order_id": row.get("med_order_id"),
                    "patient_id": row.get("patient_id"),
                    "encounter_id": row.get("encounter_id"),
                    "drug_code": row.get("drug_code"),
                    "drug_name": row.get("drug_name"),
                    "admin_datetime": format_dt(admin_dt),
                    "admin_end_datetime": format_dt(admin_end) if admin_end is not None else None,
                    "dose_given": dose_given,
                    "dose_given_unit": dose_given_unit,
                    "route": row.get("route"),
                    "infusion_rate": None,
                    "infusion_rate_unit": None,
                    "admin_type": admin_type,
                }
            )

    admins = pd.DataFrame(rows)
    if admins.empty:
        return admins

    if orphan_fraction > 0:
        mask = rng.random(len(admins)) < orphan_fraction
        admins.loc[mask, "med_order_id"] = None

    admins = admins.sort_values(
        by=["patient_id", "encounter_id", "med_order_id", "admin_datetime", "drug_code"],
        kind="mergesort",
    ).reset_index(drop=True)
    admins["med_admin_id"] = make_sequential_ids("MEDA", len(admins))
    return admins


def _derive_stop_from_days_supply(start_dt, days_supply):
    import pandas as pd

    if days_supply is None or (isinstance(days_supply, float) and pd.isna(days_supply)):
        days_supply = 1
    try:
        days = int(days_supply)
    except (TypeError, ValueError):
        days = 1
    days = max(1, days)
    return start_dt + _hours(24 * days)


def _apply_variance(value, variance_pct: float, rng):
    import pandas as pd

    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    try:
        base = float(value)
    except (TypeError, ValueError):
        return None
    if variance_pct <= 0:
        return base
    factor = 1.0 + rng.uniform(-variance_pct, variance_pct)
    return base * factor


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y"}


def _hours(value: int):
    import pandas as pd

    return pd.Timedelta(hours=int(value))


def _generate_prn_schedule(start_dt, stop_dt, rng):
    times = []
    current = start_dt
    day_index = 0
    while current < stop_dt:
        count = int(rng.integers(1, 3))
        times.append(current)
        if count == 2:
            times.append(current + _hours(12))
        day_index += 1
        current = start_dt + _hours(24 * day_index)
    return [t for t in times if t < stop_dt]
