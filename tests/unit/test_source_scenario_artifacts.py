"""Unit tests for source-side scenario artifact helpers."""

from __future__ import annotations

import pandas as pd

from src.perturb.scenario_artifacts import (
    append_scenario_transform_row,
    build_scenario_manifest,
    init_scenario_attainability_rows,
    init_source_schema_rows,
    init_scenario_transform_rows,
    scenario_attainability_map_to_dataframe,
    scenario_transform_map_to_dataframe,
)
from src.perturb.builder import load_layer_recipes


def test_init_source_schema_rows_identity(canonical_schema: dict) -> None:
    rows = init_source_schema_rows(canonical_schema)

    assert len(rows) == 65
    assert {
        "source_table": "patient",
        "source_field": "date_of_birth",
        "canonical_table": "canonical_patient",
        "canonical_field": "date_of_birth",
        "transform_rule_id": "",
        "relationship_type": "identity",
        "attainable": True,
        "notes": "",
    } in rows


def test_build_scenario_manifest_uses_emitted_table_names() -> None:
    recipe = load_layer_recipes("configs/perturbations/layer_recipes.yaml")
    tables = {
        "canonical_patient": pd.DataFrame(columns=["patient_id", "dob", "gender_code"]),
        "canonical_encounter": pd.DataFrame(columns=["encounter_id", "admit_date", "admit_time"]),
    }

    manifest = build_scenario_manifest(
        run_id="test-run",
        scenario_id="test-run_L1+L2",
        layer_ids=["L1", "L2"],
        recipe=recipe,
        tables=tables,
        canonical_input_tables=["canonical_patient", "canonical_encounter"],
        seed=42,
        notes="test manifest",
    )

    assert manifest["track"] == "ad_hoc"
    assert manifest["layers_applied"] == ["L1", "L2"]
    assert manifest["operator_ids"][:2] == ["null_sentinel", "boolean_encoding_drift"]
    assert manifest["operator_ids"][-2:] == ["text_field_merge", "column_reorder"]
    assert manifest["source_tables"][0]["table"] == "patient"
    assert manifest["source_tables"][1]["table"] == "encounter"
    assert manifest["source_tables"][0]["columns"] == ["patient_id", "dob", "gender_code"]


def test_scenario_transform_map_helpers_emit_stable_sorted_deduplicated_rows() -> None:
    rows = init_scenario_transform_rows()
    append_scenario_transform_row(
        rows,
        scenario_id="run_L1+L2+L3+L4",
        rule_id="glucose_mgdl_to_mmoll",
        description="Scale glucose from mg/dL to mmol/L",
        expression="result_num * 0.0554994394556615",
        params={
            "source_table": "lab_result",
            "source_fields": ["result_num", "unit", "reference_range_text", "result_value_raw"],
            "standard_codes": ["2339-0", "2345-7"],
            "source_unit": "mg/dL",
            "target_unit": "mmol/L",
        },
    )
    append_scenario_transform_row(
        rows,
        scenario_id="run_L1+L2+L3+L4",
        rule_id="calcium_mgdl_to_mmoll",
        description="Scale calcium from mg/dL to mmol/L",
        expression="result_num * 0.2495",
        params={
            "source_table": "lab_result",
            "source_fields": ["result_num", "unit", "reference_range_text", "result_value_raw"],
            "standard_codes": ["17861-6", "49765-1"],
            "source_unit": "mg/dL",
            "target_unit": "mmol/L",
        },
    )
    append_scenario_transform_row(
        rows,
        scenario_id="run_L1+L2+L3+L4",
        rule_id="glucose_mgdl_to_mmoll",
        description="duplicate should be ignored",
        expression="ignored",
        params={"ignored": True},
    )

    df = scenario_transform_map_to_dataframe(rows)

    assert list(df.columns) == [
        "scenario_id",
        "rule_id",
        "description",
        "expression",
        "params_json",
    ]
    assert df["rule_id"].tolist() == [
        "calcium_mgdl_to_mmoll",
        "glucose_mgdl_to_mmoll",
    ]
    assert len(df) == 2
    assert "ignored" not in df.iloc[1]["description"]


def test_build_scenario_manifest_accepts_extra_summary_fields() -> None:
    recipe = load_layer_recipes("configs/perturbations/layer_recipes.yaml")
    tables = {
        "canonical_lab_result": pd.DataFrame(columns=["lab_code", "result_num", "unit"]),
    }

    manifest = build_scenario_manifest(
        run_id="test-run",
        scenario_id="test-run_L1+L2+L3+L4",
        layer_ids=["L1", "L2", "L3", "L4"],
        recipe=recipe,
        tables=tables,
        canonical_input_tables=["canonical_lab_result"],
        seed=42,
        notes="test manifest",
        extra_summary={
            "transform_map_rows": 9,
            "scenario_transform_rule_rows": 13,
            "value_rule_ids": ["bun_mgdl_to_mmoll", "glucose_mgdl_to_mmoll"],
            "attainability_rows": 12,
            "l4_attainable_rows": 8,
            "l4_unattainable_rows": 4,
            "l4_unattainable_reason_counts": {"blacklisted_standard_code": 4},
            "l4_eligible_lab_rows": 12,
            "l4_scale_rows": 8,
            "l4_unit_alias_rows": 4,
            "l4_raw_numeric_rows": 11,
            "l4_raw_comparator_rows": 1,
        },
    )

    assert manifest["transform_map_rows"] == 9
    assert manifest["scenario_transform_rule_rows"] == 13
    assert manifest["value_rule_ids"] == [
        "bun_mgdl_to_mmoll",
        "glucose_mgdl_to_mmoll",
    ]
    assert manifest["attainability_rows"] == 12
    assert manifest["l4_attainable_rows"] == 8
    assert manifest["l4_unattainable_rows"] == 4
    assert manifest["l4_unattainable_reason_counts"] == {"blacklisted_standard_code": 4}
    assert manifest["l4_eligible_lab_rows"] == 12
    assert manifest["l4_scale_rows"] == 8
    assert manifest["l4_unit_alias_rows"] == 4
    assert manifest["l4_raw_numeric_rows"] == 11
    assert manifest["l4_raw_comparator_rows"] == 1


def test_scenario_attainability_map_helpers_emit_stable_sorted_deduplicated_rows() -> None:
    rows = init_scenario_attainability_rows()
    rows.extend(
        [
            {
                "scenario_id": "run_L1+L2+L3+L4",
                "layer": "L4",
                "source_table": "lab_result",
                "source_record_id_field": "lab_result_id",
                "source_record_id": "LABR-0002",
                "source_code_field": "lab_code",
                "source_code_value": "CHEM-200",
                "standard_code": "2160-0",
                "standard_system": "LOINC",
                "rule_id": "creatinine_mgdl_to_umoll",
                "attainable": True,
                "reason_code": "rule_applied",
                "notes": "test row",
            },
            {
                "scenario_id": "run_L1+L2+L3+L4",
                "layer": "L4",
                "source_table": "lab_result",
                "source_record_id_field": "lab_result_id",
                "source_record_id": "LABR-0001",
                "source_code_field": "lab_code",
                "source_code_value": "HEM-100",
                "standard_code": "788-0",
                "standard_system": "LOINC",
                "rule_id": "",
                "attainable": False,
                "reason_code": "blacklisted_standard_code",
                "notes": "test row",
            },
            {
                "scenario_id": "run_L1+L2+L3+L4",
                "layer": "L4",
                "source_table": "lab_result",
                "source_record_id_field": "lab_result_id",
                "source_record_id": "LABR-0002",
                "source_code_field": "lab_code",
                "source_code_value": "CHEM-200",
                "standard_code": "2160-0",
                "standard_system": "LOINC",
                "rule_id": "creatinine_mgdl_to_umoll",
                "attainable": False,
                "reason_code": "ignored_duplicate",
                "notes": "should be ignored",
            },
        ]
    )

    df = scenario_attainability_map_to_dataframe(rows)

    assert list(df.columns) == [
        "scenario_id",
        "layer",
        "source_table",
        "source_record_id_field",
        "source_record_id",
        "source_code_field",
        "source_code_value",
        "standard_code",
        "standard_system",
        "rule_id",
        "attainable",
        "reason_code",
        "notes",
    ]
    assert df["source_record_id"].tolist() == ["LABR-0001", "LABR-0002"]
    assert len(df) == 2
    assert "ignored" not in df.iloc[1]["reason_code"]
