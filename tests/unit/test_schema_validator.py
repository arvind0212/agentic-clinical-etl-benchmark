from __future__ import annotations

import pandas as pd

from src.utils.schema_validator import validate_dataframe


def test_required_field_violation(canonical_schema: dict) -> None:
    df = pd.DataFrame({"patient_id": ["p1"], "date_of_birth": [pd.NA], "sex": ["M"], "race": [pd.NA]})
    violations = validate_dataframe(df, table_name="canonical_patient", schema=canonical_schema)
    assert any(v.rule == "required_field" and "date_of_birth" in (v.columns or []) for v in violations)


def test_allowed_values_violation(canonical_schema: dict) -> None:
    df = pd.DataFrame({"patient_id": ["p1"], "date_of_birth": ["2000-01-01"], "sex": ["X"], "race": [pd.NA]})
    violations = validate_dataframe(df, table_name="canonical_patient", schema=canonical_schema)
    assert any(v.rule == "allowed_values" and "sex" in (v.columns or []) for v in violations)


def test_type_violation_datetime(canonical_schema: dict) -> None:
    df = pd.DataFrame(
        {
            "encounter_id": ["e1"],
            "patient_id": ["p1"],
            "encounter_type": ["outpatient"],
            "admit_datetime": ["not-a-datetime"],
            "discharge_datetime": [pd.NA],
            "department": [pd.NA],
        }
    )
    violations = validate_dataframe(df, table_name="canonical_encounter", schema=canonical_schema)
    assert any(v.rule == "type" and "admit_datetime" in (v.columns or []) for v in violations)


def test_constraint_if_both_present_then(canonical_schema: dict) -> None:
    df = pd.DataFrame(
        {
            "encounter_id": ["e1"],
            "patient_id": ["p1"],
            "encounter_type": ["outpatient"],
            "admit_datetime": ["2020-01-02T00:00:00Z"],
            "discharge_datetime": ["2020-01-01T00:00:00Z"],
            "department": [pd.NA],
        }
    )
    violations = validate_dataframe(df, table_name="canonical_encounter", schema=canonical_schema)
    assert any(v.rule == "constraint_if_both_present_then" for v in violations)


def test_constraint_at_least_one_of(canonical_schema: dict) -> None:
    df = pd.DataFrame(
        {
            "lab_result_id": ["l1"],
            "patient_id": ["p1"],
            "encounter_id": ["e1"],
            "test_code": ["LAB-000001"],
            "test_name": ["HbA1c"],
            "result_datetime": ["2020-01-01T00:00:00Z"],
            "specimen_type": [pd.NA],
            "collection_datetime": [pd.NA],
            "result_value": [pd.NA],
            "result_text": [pd.NA],
            "result_value_raw": [pd.NA],
            "value_code": [pd.NA],
            "value_code_system": [pd.NA],
            "result_unit": [pd.NA],
            "reference_range_low": [pd.NA],
            "reference_range_high": [pd.NA],
            "abnormal_flag": [pd.NA],
            "result_status": [pd.NA],
            "priority": [pd.NA],
            "comments": [pd.NA],
        }
    )
    violations = validate_dataframe(df, table_name="canonical_lab_result", schema=canonical_schema)
    assert any(v.rule == "constraint_at_least_one_of" for v in violations)


def test_constraint_if_present_then_required(canonical_schema: dict) -> None:
    df = pd.DataFrame(
        {
            "lab_result_id": ["l1"],
            "patient_id": ["p1"],
            "encounter_id": ["e1"],
            "test_code": ["LAB-000001"],
            "test_name": ["Some lab"],
            "result_datetime": ["2020-01-01T00:00:00Z"],
            "specimen_type": [pd.NA],
            "collection_datetime": [pd.NA],
            "result_value": [1.0],
            "result_text": [pd.NA],
            "result_value_raw": [pd.NA],
            "value_code": ["123"],
            "value_code_system": [pd.NA],
            "result_unit": [pd.NA],
            "reference_range_low": [pd.NA],
            "reference_range_high": [pd.NA],
            "abnormal_flag": [pd.NA],
            "result_status": [pd.NA],
            "priority": [pd.NA],
            "comments": [pd.NA],
        }
    )
    violations = validate_dataframe(df, table_name="canonical_lab_result", schema=canonical_schema)
    assert any(v.rule == "constraint_if_present_then_required" for v in violations)

