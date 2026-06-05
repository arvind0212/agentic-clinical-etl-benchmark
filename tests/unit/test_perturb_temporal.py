"""Unit tests for L5 temporal perturbation operators."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.perturb.builder import apply_layer, load_layer_recipes
from src.perturb.scenario_artifacts import (
    init_scenario_transform_rows,
    scenario_transform_map_to_dataframe,
)

SEED = 42
SCENARIO = "test-l5"


def _rng(seed: int = SEED) -> np.random.Generator:
    return np.random.default_rng(seed)


def _recipe() -> dict:
    return load_layer_recipes("configs/perturbations/layer_recipes.yaml")


def _make_l4_tables() -> dict[str, pd.DataFrame]:
    lab_result = pd.DataFrame(
        {
            "lab_result_id": ["LM1", "LM2", "LM3"],
            "patient_id": ["P1", "P1", "P1"],
            "encounter_id": ["E1", "E1", "E1"],
            "lab_code": ["CHEM-100", "CHEM-200", "CHEM-300"],
            "lab_name": ["Glucose, serum", "Creatinine, serum", "BUN, serum"],
            "result_date": ["2024-03-15", "2024-03-16", "2024-03-16"],
            "result_time": ["23:30:00", "08:20:00", "09:00:00"],
            "specimen_type": ["Blood", "Blood", "Blood"],
            "collection_date": ["2024-03-15", "2024-03-16", "NULL"],
            "collection_time": ["23:15:00", "08:00:00", "NULL"],
            "result_num": ["126,0", "1,2", "28,0"],
            "result_text": [pd.NA, pd.NA, pd.NA],
            "result_value_raw": ["126.0", "1.2", "28.0"],
            "value_code": [pd.NA, pd.NA, pd.NA],
            "value_code_system": [pd.NA, pd.NA, pd.NA],
            "unit": ["mg/dL", "mg/dL", "mg/dL"],
            "reference_range_text": ["70,0 - 100,0", "0,7 - 1,3", "7,0 - 20,0"],
            "abnormal_flag": [pd.NA, pd.NA, pd.NA],
            "result_status": ["Final", "Final", "Final"],
            "priority": ["Routine", "Routine", "Routine"],
            "comments": [pd.NA, pd.NA, pd.NA],
        }
    )
    med_order = pd.DataFrame(
        {
            "med_order_id": ["MO1", "MO2", "MO3"],
            "patient_id": ["P1", "P1", "P1"],
            "encounter_id": ["E1", "E1", "E1"],
            "med_code": ["FORM-0001", "FORM-0002", "FORM-0003"],
            "medication": ["amlodipine 2.5 mg tab", "HCTZ 25 mg tab", "lisinopril 10 mg tab"],
            "start_date": ["2024-03-15", "2024-03-15", "2024-03-15"],
            "start_time": ["00:30:00", "11:00:00", "09:00:00"],
            "generic_name": ["amlodipine", "HCTZ", "lisinopril"],
            "strength": ["2.5 mg", "25 mg", "10 mg"],
            "prn_flag": ["N", "N", "N"],
            "order_date": ["2024-03-15", "2024-03-15", "NULL"],
            "order_time": ["00:15:00", "10:45:00", "NULL"],
            "stop_date": ["NULL", "NULL", "NULL"],
            "stop_time": ["NULL", "NULL", "NULL"],
            "status_text": ["Active", "Active", "Active"],
            "indication": ["NULL", "NULL", "NULL"],
            "quantity": ["30", "30", "30"],
            "days_supply": ["30", "30", "30"],
            "refills": ["1", "1", "1"],
            "sig": ["2.5 mg oral daily tablet", "25 mg oral daily tablet", "10 mg oral daily tablet"],
        }
    )
    return {
        "canonical_lab_result": lab_result,
        "canonical_med_order": med_order,
    }


def _apply_l5(
    seed: int = SEED,
    *,
    table_null_sentinels: dict[str, str] | None = None,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    tables = _make_l4_tables()
    scenario_transform_rows = init_scenario_transform_rows()
    perturbed, provenance = apply_layer(
        tables,
        layer_id="L5",
        recipe=_recipe(),
        rng=_rng(seed),
        schema={},
        scenario_id=SCENARIO,
        seed=seed,
        scenario_transform_rows=scenario_transform_rows,
        table_null_sentinels=table_null_sentinels
        or {
            "canonical_lab_result": "NULL",
            "canonical_med_order": "NULL",
        },
    )
    return (
        perturbed,
        provenance,
        scenario_transform_map_to_dataframe(scenario_transform_rows),
    )


def test_l5_measurement_uses_shared_offset_then_redaction_without_touching_fallback_rows() -> None:
    perturbed, provenance, transforms = _apply_l5()

    lab = perturbed["canonical_lab_result"].set_index("lab_result_id")
    assert lab.at["LM1", "collection_date"] == "2024-03-15"
    assert lab.at["LM1", "collection_time"] == "23:15:00"
    assert lab.at["LM1", "result_date"] == "2024-03-16"
    assert lab.at["LM1", "result_time"] == "NULL"
    assert lab.at["LM2", "result_date"] == "2024-03-16"
    assert lab.at["LM2", "result_time"] == "NULL"
    assert lab.at["LM3", "result_date"] == "2024-03-16"
    assert lab.at["LM3", "result_time"] == "09:00:00"

    prov = provenance[
        (provenance["layer"] == "L5") & (provenance["source_table"] == "lab_result")
    ].set_index(["operator_id", "source_field"])
    assert prov.at[("secondary_timestamp_offset", "result_date"), "cells_affected"] == 1
    assert prov.at[("secondary_timestamp_offset", "result_time"), "cells_affected"] == 2
    assert prov.at[("secondary_time_redaction", "result_time"), "cells_affected"] == 2
    assert prov["reversible"].all()

    transform_ids = set(transforms["rule_id"])
    assert {
        "measurement_result_reporting_lag",
        "measurement_result_time_partial",
    } <= transform_ids
    offset_params = json.loads(
        transforms.loc[
            transforms["rule_id"] == "measurement_result_reporting_lag",
            "params_json",
        ].item()
    )
    redaction_params = json.loads(
        transforms.loc[
            transforms["rule_id"] == "measurement_result_time_partial",
            "params_json",
        ].item()
    )
    assert offset_params["operator_id"] == "secondary_timestamp_offset"
    assert offset_params["offset_minutes"] == 120
    assert offset_params["rows_affected"] == 2
    assert offset_params["source_table"] == "lab_result"
    assert redaction_params["operator_id"] == "secondary_time_redaction"
    assert redaction_params["rows_affected"] == 2
    assert redaction_params["redaction_value"] == "NULL"


def test_l5_drug_exposure_uses_shared_offset_then_redaction_without_touching_truth_fields() -> None:
    perturbed, provenance, transforms = _apply_l5()

    med = perturbed["canonical_med_order"].set_index("med_order_id")
    assert med.at["MO1", "start_date"] == "2024-03-15"
    assert med.at["MO1", "start_time"] == "00:30:00"
    assert med.at["MO1", "order_date"] == "2024-03-14"
    assert med.at["MO1", "order_time"] == "NULL"
    assert med.at["MO2", "order_date"] == "2024-03-15"
    assert med.at["MO2", "order_time"] == "NULL"
    assert med.at["MO3", "order_date"] == "NULL"
    assert med.at["MO3", "order_time"] == "NULL"
    assert med.at["MO2", "stop_date"] == "NULL"
    assert med.at["MO2", "stop_time"] == "NULL"
    assert med.at["MO2", "days_supply"] == "30"

    prov = provenance[
        (provenance["layer"] == "L5") & (provenance["source_table"] == "med_order")
    ].set_index(["operator_id", "source_field"])
    assert prov.at[("secondary_timestamp_offset", "order_date"), "cells_affected"] == 1
    assert prov.at[("secondary_timestamp_offset", "order_time"), "cells_affected"] == 2
    assert prov.at[("secondary_time_redaction", "order_time"), "cells_affected"] == 2

    transform_ids = set(transforms["rule_id"])
    assert {"drug_order_entry_lag", "drug_order_time_partial"} <= transform_ids
    offset_params = json.loads(
        transforms.loc[
            transforms["rule_id"] == "drug_order_entry_lag",
            "params_json",
        ].item()
    )
    redaction_params = json.loads(
        transforms.loc[
            transforms["rule_id"] == "drug_order_time_partial",
            "params_json",
        ].item()
    )
    assert offset_params["operator_id"] == "secondary_timestamp_offset"
    assert offset_params["offset_minutes"] == -90
    assert offset_params["rows_affected"] == 2
    assert offset_params["source_table"] == "med_order"
    assert redaction_params["operator_id"] == "secondary_time_redaction"
    assert redaction_params["rows_affected"] == 2
    assert redaction_params["redaction_value"] == "NULL"


def test_l5_is_deterministic_for_fixed_seed() -> None:
    first_tables, first_prov, first_transforms = _apply_l5(seed=SEED)
    second_tables, second_prov, second_transforms = _apply_l5(seed=SEED)

    pd.testing.assert_frame_equal(
        first_tables["canonical_lab_result"],
        second_tables["canonical_lab_result"],
    )
    pd.testing.assert_frame_equal(
        first_tables["canonical_med_order"],
        second_tables["canonical_med_order"],
    )
    pd.testing.assert_frame_equal(first_prov.reset_index(drop=True), second_prov.reset_index(drop=True))
    pd.testing.assert_frame_equal(
        first_transforms.reset_index(drop=True),
        second_transforms.reset_index(drop=True),
    )


def test_l5_redaction_uses_explicit_table_sentinel_not_earlier_business_literal() -> None:
    tables = _make_l4_tables()
    tables["canonical_lab_result"].loc[0, "lab_name"] = "None"
    tables["canonical_med_order"].loc[0, "medication"] = "NA"
    scenario_transform_rows = init_scenario_transform_rows()

    perturbed, _ = apply_layer(
        tables,
        layer_id="L5",
        recipe=_recipe(),
        rng=_rng(),
        schema={},
        scenario_id=SCENARIO,
        seed=SEED,
        scenario_transform_rows=scenario_transform_rows,
        table_null_sentinels={
            "canonical_lab_result": "N/A",
            "canonical_med_order": "--",
        },
    )

    lab = perturbed["canonical_lab_result"].set_index("lab_result_id")
    med = perturbed["canonical_med_order"].set_index("med_order_id")

    assert lab.at["LM1", "lab_name"] == "None"
    assert lab.at["LM1", "result_time"] == "N/A"
    assert lab.at["LM2", "result_time"] == "N/A"
    assert med.at["MO1", "medication"] == "NA"
    assert med.at["MO1", "order_time"] == "--"
    assert med.at["MO2", "order_time"] == "--"
