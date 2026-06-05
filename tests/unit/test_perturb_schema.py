"""Unit tests for L2 schema/contract perturbation operators."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.perturb.builder import apply_layer, load_layer_recipes
from src.perturb.scenario_artifacts import (
    init_source_schema_rows,
    source_schema_map_to_dataframe,
)

SEED = 42
SCENARIO = "test-scenario"


def _rng(seed: int = SEED) -> np.random.Generator:
    return np.random.default_rng(seed)


def _recipe() -> dict:
    return load_layer_recipes("configs/perturbations/layer_recipes.yaml")


def _make_tables() -> dict[str, pd.DataFrame]:
    patient = pd.DataFrame(
        {
            "patient_id": ["P1"],
            "date_of_birth": ["1990-05-20"],
            "sex": ["M"],
            "race": ["White"],
        }
    )
    encounter = pd.DataFrame(
        {
            "encounter_id": ["E1"],
            "patient_id": ["P1"],
            "encounter_type": ["outpatient"],
            "admit_datetime": ["2024-03-15T10:30:00Z"],
            "discharge_datetime": [pd.NA],
            "department": ["Cardiology"],
        }
    )
    lab = pd.DataFrame(
        {
            "lab_result_id": ["R1"],
            "patient_id": ["P1"],
            "encounter_id": ["E1"],
            "test_code": ["LAB-000001"],
            "test_name": ["Glucose"],
            "result_datetime": ["2024-03-15T11:00:00Z"],
            "specimen_type": ["Blood"],
            "collection_datetime": ["2024-03-15T10:45:00Z"],
            "result_value": [100.5],
            "result_text": [pd.NA],
            "result_value_raw": ["100.5"],
            "value_code": [pd.NA],
            "value_code_system": [pd.NA],
            "result_unit": ["mg/dL"],
            "reference_range_low": [70.0],
            "reference_range_high": [110.0],
            "abnormal_flag": ["H"],
            "result_status": ["final"],
            "priority": ["routine"],
            "comments": [pd.NA],
        }
    )
    med_order = pd.DataFrame(
        {
            "med_order_id": ["MO1"],
            "patient_id": ["P1"],
            "encounter_id": ["E1"],
            "drug_code": ["MED-000001"],
            "drug_name": ["Metformin"],
            "start_datetime": ["2024-03-15T12:00:00Z"],
            "generic_name": ["metformin"],
            "strength": ["500 mg"],
            "dose_value": [500.0],
            "dose_unit": ["mg"],
            "route": ["oral"],
            "frequency": ["BID"],
            "form": ["tablet"],
            "prn_flag": [False],
            "order_datetime": ["2024-03-15T11:30:00Z"],
            "stop_datetime": ["2024-03-22T12:00:00Z"],
            "order_status": ["active"],
            "indication": ["diabetes"],
            "quantity": [14.0],
            "days_supply": [7],
            "refills": [1],
        }
    )
    med_admin = pd.DataFrame(
        {
            "med_admin_id": ["MA1"],
            "patient_id": ["P1"],
            "encounter_id": ["E1"],
            "drug_code": ["MED-000001"],
            "drug_name": ["Metformin"],
            "admin_datetime": ["2024-03-15T12:30:00Z"],
            "med_order_id": ["MO1"],
            "admin_end_datetime": [pd.NA],
            "dose_given": [500.0],
            "dose_given_unit": ["mg"],
            "route": ["oral"],
            "infusion_rate": [pd.NA],
            "infusion_rate_unit": [pd.NA],
            "admin_type": ["bolus"],
        }
    )
    return {
        "canonical_patient": patient,
        "canonical_encounter": encounter,
        "canonical_lab_result": lab,
        "canonical_med_order": med_order,
        "canonical_med_admin": med_admin,
    }


def test_l2_preserves_same_five_tables(canonical_schema: dict) -> None:
    tables = _make_tables()
    schema_rows = init_source_schema_rows(canonical_schema)

    perturbed, _ = apply_layer(
        tables,
        layer_id="L2",
        recipe=_recipe(),
        rng=_rng(),
        schema=canonical_schema,
        scenario_id=SCENARIO,
        seed=SEED,
        schema_rows=schema_rows,
    )

    assert set(perturbed) == set(tables)


def test_l2_renames_splits_and_merges_columns(canonical_schema: dict) -> None:
    tables = _make_tables()
    schema_rows = init_source_schema_rows(canonical_schema)

    perturbed, _ = apply_layer(
        tables,
        layer_id="L2",
        recipe=_recipe(),
        rng=_rng(),
        schema=canonical_schema,
        scenario_id=SCENARIO,
        seed=SEED,
        schema_rows=schema_rows,
    )

    assert list(perturbed["canonical_patient"].columns) == [
        "patient_id",
        "dob",
        "gender_code",
        "race_text",
    ]
    assert "admit_datetime" not in perturbed["canonical_encounter"].columns
    assert {"admit_date", "admit_time", "discharge_date", "discharge_time"} <= set(
        perturbed["canonical_encounter"].columns
    )
    assert "result_datetime" not in perturbed["canonical_lab_result"].columns
    assert "collection_datetime" not in perturbed["canonical_lab_result"].columns
    assert "reference_range_low" not in perturbed["canonical_lab_result"].columns
    assert "reference_range_high" not in perturbed["canonical_lab_result"].columns
    assert "reference_range_text" in perturbed["canonical_lab_result"].columns
    assert perturbed["canonical_lab_result"].at[0, "reference_range_text"] == "70.0 - 110.0"
    assert "dose_value" not in perturbed["canonical_med_order"].columns
    assert "dose_unit" not in perturbed["canonical_med_order"].columns
    assert "route" not in perturbed["canonical_med_order"].columns
    assert "frequency" not in perturbed["canonical_med_order"].columns
    assert "form" not in perturbed["canonical_med_order"].columns
    assert perturbed["canonical_med_order"].at[0, "sig"] == "500.0 mg oral BID tablet"
    assert "dose_given" not in perturbed["canonical_med_admin"].columns
    assert "dose_given_unit" not in perturbed["canonical_med_admin"].columns
    assert perturbed["canonical_med_admin"].at[0, "administered_dose"] == "500.0 mg"


def test_l2_source_schema_map_records_relationships(canonical_schema: dict) -> None:
    tables = _make_tables()
    schema_rows = init_source_schema_rows(canonical_schema)

    apply_layer(
        tables,
        layer_id="L2",
        recipe=_recipe(),
        rng=_rng(),
        schema=canonical_schema,
        scenario_id=SCENARIO,
        seed=SEED,
        schema_rows=schema_rows,
    )
    source_schema_map = source_schema_map_to_dataframe(schema_rows)

    dob_row = source_schema_map[
        (source_schema_map["source_table"] == "patient")
        & (source_schema_map["source_field"] == "dob")
        & (source_schema_map["canonical_field"] == "date_of_birth")
    ]
    assert len(dob_row) == 1
    assert dob_row.iloc[0]["relationship_type"] == "rename"

    admit_rows = source_schema_map[
        (source_schema_map["source_table"] == "encounter")
        & (source_schema_map["canonical_field"] == "admit_datetime")
    ]
    assert set(admit_rows["source_field"]) == {"admit_date", "admit_time"}
    assert set(admit_rows["relationship_type"]) == {"split"}

    ref_rows = source_schema_map[
        (source_schema_map["source_table"] == "lab_result")
        & (source_schema_map["source_field"] == "reference_range_text")
    ]
    assert set(ref_rows["canonical_field"]) == {
        "reference_range_low",
        "reference_range_high",
    }
    assert set(ref_rows["relationship_type"]) == {"merge"}

    assert "result_datetime" not in set(source_schema_map["source_field"])
    assert "dose_value" not in set(source_schema_map["source_field"])


def test_l2_can_follow_l1_date_format_drift(canonical_schema: dict) -> None:
    recipe = _recipe()
    schema_rows = init_source_schema_rows(canonical_schema)
    l1_tables, _ = apply_layer(
        _make_tables(),
        layer_id="L1",
        recipe=recipe,
        rng=_rng(SEED),
        schema=canonical_schema,
        scenario_id=SCENARIO,
        seed=SEED,
        schema_rows=schema_rows,
    )
    l1_l2_tables, _ = apply_layer(
        l1_tables,
        layer_id="L2",
        recipe=recipe,
        rng=_rng(SEED),
        schema=canonical_schema,
        scenario_id=SCENARIO,
        seed=SEED,
        schema_rows=schema_rows,
    )

    encounter = l1_l2_tables["canonical_encounter"]
    lab = l1_l2_tables["canonical_lab_result"]
    med_order = l1_l2_tables["canonical_med_order"]
    med_admin = l1_l2_tables["canonical_med_admin"]

    assert encounter.at[0, "admit_date"] == "2024-03-15"
    assert encounter.at[0, "admit_time"] == "10:30:00"
    assert lab.at[0, "result_date"] == "2024-03-15"
    assert lab.at[0, "result_time"] == "11:00:00"
    assert med_order.at[0, "start_date"] == "2024-03-15"
    assert med_order.at[0, "start_time"] == "12:00:00"
    assert med_admin.at[0, "admin_date"] == "2024-03-15"
    assert med_admin.at[0, "admin_time"] == "12:30:00"
