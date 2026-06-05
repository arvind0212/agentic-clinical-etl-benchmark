from __future__ import annotations

import pandas as pd

from src.utils.referential_integrity import validate_referential_integrity


def test_pk_duplicate_detected(canonical_schema: dict) -> None:
    tables = {
        "canonical_patient": pd.DataFrame(
            {"patient_id": ["p1", "p1"], "date_of_birth": ["2000-01-01", "2000-01-01"], "sex": ["M", "M"], "race": [pd.NA, pd.NA]}
        )
    }
    violations = validate_referential_integrity(tables, schema=canonical_schema)
    assert any(v.rule == "pk_duplicate" and v.table == "canonical_patient" for v in violations)


def test_fk_missing_reference_detected(canonical_schema: dict) -> None:
    tables = {
        "canonical_patient": pd.DataFrame(
            {"patient_id": ["p1"], "date_of_birth": ["2000-01-01"], "sex": ["M"], "race": [pd.NA]}
        ),
        "canonical_encounter": pd.DataFrame(
            {
                "encounter_id": ["e1"],
                "patient_id": ["p-missing"],
                "encounter_type": ["outpatient"],
                "admit_datetime": ["2020-01-01T00:00:00Z"],
                "discharge_datetime": [pd.NA],
                "department": [pd.NA],
            }
        ),
    }
    violations = validate_referential_integrity(tables, schema=canonical_schema)
    assert any(v.rule == "fk_not_found" and v.table == "canonical_encounter" for v in violations)


def test_optional_fk_allows_null(canonical_schema: dict) -> None:
    # canonical_med_admin.med_order_id is optional by schema
    tables = {
        "canonical_patient": pd.DataFrame(
            {"patient_id": ["p1"], "date_of_birth": ["2000-01-01"], "sex": ["M"], "race": [pd.NA]}
        ),
        "canonical_encounter": pd.DataFrame(
            {
                "encounter_id": ["e1"],
                "patient_id": ["p1"],
                "encounter_type": ["outpatient"],
                "admit_datetime": ["2020-01-01T00:00:00Z"],
                "discharge_datetime": [pd.NA],
                "department": [pd.NA],
            }
        ),
        "canonical_med_order": pd.DataFrame(
            {
                "med_order_id": ["o1"],
                "patient_id": ["p1"],
                "encounter_id": ["e1"],
                "drug_code": ["MED-000001"],
                "drug_name": ["drug"],
                "start_datetime": ["2020-01-01T00:00:00Z"],
            }
        ),
        "canonical_med_admin": pd.DataFrame(
            {
                "med_admin_id": ["a1"],
                "med_order_id": [pd.NA],
                "patient_id": ["p1"],
                "encounter_id": ["e1"],
                "drug_code": ["MED-000001"],
                "drug_name": ["drug"],
                "admin_datetime": ["2020-01-01T01:00:00Z"],
            }
        ),
    }
    violations = validate_referential_integrity(tables, schema=canonical_schema)
    assert not any(v.rule == "fk_null" and v.table == "canonical_med_admin" and v.column == "med_order_id" for v in violations)

