from __future__ import annotations

from datetime import datetime

import pandas as pd

from src.fabricator.med_admin_generator import FrequencySpec, generate_admin_schedule, generate_med_admins, parse_frequency


def test_parse_frequency_basic() -> None:
    assert parse_frequency("BID") == FrequencySpec(times_per_day=2, interval_hours=12, label="BID")
    assert parse_frequency("Q8H") == FrequencySpec(times_per_day=3, interval_hours=8, label="Q8H")


def test_admin_schedule_counts() -> None:
    start = datetime(2024, 1, 1, 0, 0, 0)
    stop = datetime(2024, 1, 2, 0, 0, 0)
    rng = __import__("numpy").random.default_rng(0)

    bid = FrequencySpec(times_per_day=2, interval_hours=12, label="BID")
    q8h = FrequencySpec(times_per_day=3, interval_hours=8, label="Q8H")

    assert len(generate_admin_schedule(start, stop, freq=bid, prn=False, rng=rng)) == 2
    assert len(generate_admin_schedule(start, stop, freq=q8h, prn=False, rng=rng)) == 3


def test_generate_med_admins_basic() -> None:
    rng = __import__("numpy").random.default_rng(1)

    med_orders = pd.DataFrame(
        [
            {
                "med_order_id": "MEDO-000001",
                "patient_id": "p1",
                "encounter_id": "e1",
                "drug_code": "MED-000001",
                "drug_name": "Test Drug",
                "start_datetime": "2024-01-01T00:00:00Z",
                "stop_datetime": "2024-01-02T00:00:00Z",
                "dose_value": 10.0,
                "dose_unit": "mg",
                "frequency": "BID",
                "prn_flag": False,
                "order_status": "active",
            }
        ]
    )
    encounters = pd.DataFrame([{"encounter_id": "e1", "patient_id": "p1"}])

    rules = {"med_admin": {"orphan_fraction": 0.0, "dose_variance_pct": 0.0, "admin_type_weights": {"bolus": 1.0}}}
    admins = generate_med_admins(med_orders, encounters, rules=rules, rng=rng)

    assert len(admins) == 2
    assert admins["med_admin_id"].isna().sum() == 0
    assert admins["dose_given"].isna().sum() == 0
    assert admins["dose_given_unit"].isna().sum() == 0


def test_max_admin_days_cap() -> None:
    rng = __import__("numpy").random.default_rng(2)
    med_orders = pd.DataFrame(
        [
            {
                "med_order_id": "MEDO-000002",
                "patient_id": "p2",
                "encounter_id": "e2",
                "drug_code": "MED-000002",
                "drug_name": "Long Drug",
                "start_datetime": "2024-01-01T00:00:00Z",
                "stop_datetime": "2024-03-01T00:00:00Z",
                "dose_value": 1.0,
                "dose_unit": "mg",
                "frequency": "BID",
                "prn_flag": False,
                "order_status": "active",
            }
        ]
    )
    encounters = pd.DataFrame([{"encounter_id": "e2", "patient_id": "p2"}])
    rules = {"med_admin": {"orphan_fraction": 0.0, "dose_variance_pct": 0.0, "admin_type_weights": {"bolus": 1.0}, "max_admin_days": 5}}

    admins = generate_med_admins(med_orders, encounters, rules=rules, rng=rng)
    assert len(admins) == 10
