from __future__ import annotations

import pandas as pd
import pytest

from src.export.omop_exporter import export_omop

from pathlib import Path

import yaml

# Minimal config matching target_schemas.yaml omop.value_sets
_VS = {
    "gender_concept_id": {"M": 8507, "F": 8532, "U": 8551},
    "visit_concept_id": {"inpatient": 9201, "outpatient": 9202, "emergency": 9203},
    "visit_type_concept_id": 32827,
    "measurement_type_concept_id": 32817,
    "drug_type_concept_id": 32838,
}
_CONFIG = {"value_sets": _VS}


def _make_patient(**overrides) -> pd.DataFrame:
    row = {"patient_id": "PAT-000001", "date_of_birth": "1990-05-15", "sex": "M", "race": "white"}
    row.update(overrides)
    return pd.DataFrame([row])


def _make_encounter(**overrides) -> pd.DataFrame:
    row = {
        "encounter_id": "ENC-000001",
        "patient_id": "PAT-000001",
        "encounter_type": "outpatient",
        "admit_datetime": "2023-01-15T10:00:00Z",
        "discharge_datetime": "2023-01-15T11:00:00Z",
        "department": pd.NA,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def _make_lab(**overrides) -> pd.DataFrame:
    row = {
        "lab_result_id": "LABR-000001",
        "patient_id": "PAT-000001",
        "encounter_id": "ENC-000001",
        "test_code": "LAB-000001",
        "test_name": "Hemoglobin A1c",
        "result_datetime": "2023-01-15T10:30:00Z",
        "collection_datetime": "2023-01-15T10:00:00Z",
        "specimen_type": "Blood",
        "result_value": 6.5,
        "result_text": pd.NA,
        "result_value_raw": "6.5",
        "value_code": pd.NA,
        "value_code_system": pd.NA,
        "result_unit": "%",
        "reference_range_low": 4.0,
        "reference_range_high": 6.0,
        "abnormal_flag": "H",
        "result_status": "final",
        "priority": "routine",
        "comments": pd.NA,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def _make_med_order(**overrides) -> pd.DataFrame:
    row = {
        "med_order_id": "MEDO-000001",
        "patient_id": "PAT-000001",
        "encounter_id": "ENC-000001",
        "drug_code": "MED-000001",
        "drug_name": "Lisinopril 10mg Tab",
        "start_datetime": "2023-01-15T10:00:00Z",
        "stop_datetime": "2023-02-14T10:00:00Z",
        "generic_name": "lisinopril",
        "strength": "10mg",
        "dose_value": 10.0,
        "dose_unit": "mg",
        "route": "oral",
        "frequency": "QD",
        "form": "tablet",
        "prn_flag": False,
        "order_datetime": "2023-01-15T09:00:00Z",
        "order_status": "active",
        "indication": "Hypertension",
        "quantity": 30.0,
        "days_supply": 30,
        "refills": 2,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def _empty_tables():
    return {
        "canonical_patient": _make_patient(),
        "canonical_encounter": _make_encounter(),
        "canonical_lab_result": _make_lab(),
        "canonical_med_order": _make_med_order(),
    }


class TestPersonMapping:
    @pytest.mark.parametrize("sex,expected", [("M", 8507), ("F", 8532), ("U", 8551)])
    def test_gender_concept_id(self, sex, expected):
        tables = _empty_tables()
        tables["canonical_patient"] = _make_patient(sex=sex)
        result = export_omop(tables, _CONFIG)
        assert result["person"]["gender_concept_id"].iloc[0] == expected

    def test_birth_fields(self):
        tables = _empty_tables()
        tables["canonical_patient"] = _make_patient(date_of_birth="1990-05-15")
        person = export_omop(tables, _CONFIG)["person"]
        assert person["year_of_birth"].iloc[0] == 1990
        assert person["month_of_birth"].iloc[0] == 5
        assert person["day_of_birth"].iloc[0] == 15

    def test_person_id_is_int(self):
        tables = _empty_tables()
        person = export_omop(tables, _CONFIG)["person"]
        assert person["person_id"].iloc[0] == 1

    def test_source_values(self):
        tables = _empty_tables()
        person = export_omop(tables, _CONFIG)["person"]
        assert person["person_source_value"].iloc[0] == "PAT-000001"
        assert person["gender_source_value"].iloc[0] == "M"
        assert person["race_source_value"].iloc[0] == "white"


class TestVisitOccurrenceMapping:
    @pytest.mark.parametrize(
        "enc_type,expected",
        [("inpatient", 9201), ("outpatient", 9202), ("emergency", 9203)],
    )
    def test_visit_concept_id(self, enc_type, expected):
        tables = _empty_tables()
        tables["canonical_encounter"] = _make_encounter(encounter_type=enc_type)
        result = export_omop(tables, _CONFIG)
        assert result["visit_occurrence"]["visit_concept_id"].iloc[0] == expected

    def test_visit_type_constant(self):
        tables = _empty_tables()
        vo = export_omop(tables, _CONFIG)["visit_occurrence"]
        assert vo["visit_type_concept_id"].iloc[0] == 32827

    def test_visit_end_date_fallback(self):
        """When discharge_datetime is null, visit_end_date falls back to admit date."""
        tables = _empty_tables()
        tables["canonical_encounter"] = _make_encounter(discharge_datetime=pd.NA)
        vo = export_omop(tables, _CONFIG)["visit_occurrence"]
        assert vo["visit_end_date"].iloc[0] == "2023-01-15"

    def test_visit_dates(self):
        tables = _empty_tables()
        vo = export_omop(tables, _CONFIG)["visit_occurrence"]
        assert vo["visit_start_date"].iloc[0] == "2023-01-15"
        assert vo["visit_end_date"].iloc[0] == "2023-01-15"


class TestMeasurementMapping:
    def test_measurement_datetime_prefers_collection(self):
        tables = _empty_tables()
        tables["canonical_lab_result"] = _make_lab(
            collection_datetime="2023-01-15T10:00:00Z",
            result_datetime="2023-01-15T10:30:00Z",
        )
        meas = export_omop(tables, _CONFIG)["measurement"]
        assert meas["measurement_datetime"].iloc[0] == "2023-01-15T10:00:00Z"

    def test_measurement_datetime_falls_back_to_result(self):
        tables = _empty_tables()
        tables["canonical_lab_result"] = _make_lab(collection_datetime=pd.NA)
        meas = export_omop(tables, _CONFIG)["measurement"]
        assert meas["measurement_datetime"].iloc[0] == "2023-01-15T10:30:00Z"

    def test_measurement_datetime_falls_back_when_empty_string(self):
        """Empty string collection_datetime (CSV null) should fall back to result_datetime."""
        tables = _empty_tables()
        tables["canonical_lab_result"] = _make_lab(collection_datetime="")
        meas = export_omop(tables, _CONFIG)["measurement"]
        assert meas["measurement_datetime"].iloc[0] == "2023-01-15T10:30:00Z"

    def test_measurement_fields(self):
        tables = _empty_tables()
        meas = export_omop(tables, _CONFIG)["measurement"]
        assert meas["measurement_id"].iloc[0] == 1
        assert meas["measurement_concept_id"].iloc[0] == 0
        assert meas["measurement_type_concept_id"].iloc[0] == 32817
        assert meas["value_as_number"].iloc[0] == 6.5
        assert meas["unit_source_value"].iloc[0] == "%"
        assert meas["range_low"].iloc[0] == 4.0
        assert meas["range_high"].iloc[0] == 6.0
        assert meas["measurement_source_value"].iloc[0] == "Hemoglobin A1c"


class TestDrugExposureMapping:
    def test_drug_exposure_fields(self):
        tables = _empty_tables()
        de = export_omop(tables, _CONFIG)["drug_exposure"]
        assert de["drug_exposure_id"].iloc[0] == 1
        assert de["drug_concept_id"].iloc[0] == 0
        assert de["drug_type_concept_id"].iloc[0] == 32838
        assert de["drug_source_value"].iloc[0] == "Lisinopril 10mg Tab"
        assert de["visit_occurrence_id"].iloc[0] == 1

    def test_drug_end_date_from_stop(self):
        tables = _empty_tables()
        de = export_omop(tables, _CONFIG)["drug_exposure"]
        assert de["drug_exposure_end_date"].iloc[0] == "2023-02-14"

    def test_drug_end_date_fallback_to_days_supply(self):
        tables = _empty_tables()
        tables["canonical_med_order"] = _make_med_order(stop_datetime=pd.NA, days_supply=30)
        de = export_omop(tables, _CONFIG)["drug_exposure"]
        assert de["drug_exposure_end_date"].iloc[0] == "2023-02-14"

    def test_drug_end_date_fallback_to_start(self):
        tables = _empty_tables()
        tables["canonical_med_order"] = _make_med_order(stop_datetime=pd.NA, days_supply=pd.NA)
        de = export_omop(tables, _CONFIG)["drug_exposure"]
        assert de["drug_exposure_end_date"].iloc[0] == "2023-01-15"

    def test_sig_format(self):
        tables = _empty_tables()
        de = export_omop(tables, _CONFIG)["drug_exposure"]
        assert de["sig"].iloc[0] == "10.0 mg QD"

    def test_days_supply_int(self):
        tables = _empty_tables()
        de = export_omop(tables, _CONFIG)["drug_exposure"]
        assert de["days_supply"].iloc[0] == 30

    def test_refills_int(self):
        tables = _empty_tables()
        de = export_omop(tables, _CONFIG)["drug_exposure"]
        assert de["refills"].iloc[0] == 2


def _load_real_config():
    path = Path("configs/generator/target_schemas.yaml")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)["omop"]


class TestRealConfigAlignment:
    """Tests that use the real target_schemas.yaml to catch config drift."""

    def test_gender_mapping_with_real_config(self):
        tables = _empty_tables()
        tables["canonical_patient"] = _make_patient(sex="M")
        real_config = _load_real_config()
        person = export_omop(tables, real_config)["person"]
        assert person["gender_concept_id"].iloc[0] == 8507

    def test_visit_concept_with_real_config(self):
        real_config = _load_real_config()
        for enc_type, expected in [("inpatient", 9201), ("outpatient", 9202), ("emergency", 9203), ("icu", 9201)]:
            tables = _empty_tables()
            tables["canonical_encounter"] = _make_encounter(encounter_type=enc_type)
            vo = export_omop(tables, real_config)["visit_occurrence"]
            assert vo["visit_concept_id"].iloc[0] == expected, f"Failed for {enc_type}"

    def test_type_constants_with_real_config(self):
        tables = _empty_tables()
        real_config = _load_real_config()
        result = export_omop(tables, real_config)
        assert result["visit_occurrence"]["visit_type_concept_id"].iloc[0] == 32827
        assert result["measurement"]["measurement_type_concept_id"].iloc[0] == 32817
        assert result["drug_exposure"]["drug_type_concept_id"].iloc[0] == 32838
