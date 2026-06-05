from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.export.pcornet_exporter import export_pcornet

_VS = {
    "SEX": {"M": "M", "F": "F", "U": "NI"},
    "ENC_TYPE": {"inpatient": "IP", "outpatient": "AV", "emergency": "ED"},
    "ABN_IND": {"H": "AH", "L": "AL", "null": "NI"},
    "RX_PRN_FLAG": {"true": "Y", "false": "N"},
}
_CONFIG = {"value_sets": _VS}

_TERM_MAP = pd.DataFrame(
    [
        {"local_code": "LAB-000001", "standard_code": "4548-4", "standard_system": "LOINC", "item_type": "lab"},
        {"local_code": "MED-000001", "standard_code": "314076", "standard_system": "RxNorm", "item_type": "med"},
    ]
)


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


def _make_med_admin(**overrides) -> pd.DataFrame:
    row = {
        "med_admin_id": "MEDA-000001",
        "patient_id": "PAT-000001",
        "encounter_id": "ENC-000001",
        "drug_code": "MED-000001",
        "drug_name": "Lisinopril 10mg Tab",
        "admin_datetime": "2023-01-15T10:00:00Z",
        "admin_end_datetime": pd.NA,
        "med_order_id": "MEDO-000001",
        "dose_given": 10.0,
        "dose_given_unit": "mg",
        "route": "oral",
        "infusion_rate": pd.NA,
        "infusion_rate_unit": pd.NA,
        "admin_type": "bolus",
    }
    row.update(overrides)
    return pd.DataFrame([row])


def _tables_with_admin():
    return {
        "canonical_patient": _make_patient(),
        "canonical_encounter": _make_encounter(),
        "canonical_lab_result": _make_lab(),
        "canonical_med_order": _make_med_order(),
        "canonical_med_admin": _make_med_admin(),
    }


class TestDemographicMapping:
    @pytest.mark.parametrize("sex,expected", [("M", "M"), ("F", "F"), ("U", "NI")])
    def test_sex_mapping(self, sex, expected):
        tables = _tables_with_admin()
        tables["canonical_patient"] = _make_patient(sex=sex)
        result = export_pcornet(tables, _TERM_MAP, _CONFIG)
        assert result["demographic"]["SEX"].iloc[0] == expected

    def test_patid(self):
        tables = _tables_with_admin()
        demo = export_pcornet(tables, _TERM_MAP, _CONFIG)["demographic"]
        assert demo["PATID"].iloc[0] == "PAT-000001"

    def test_hispanic_default(self):
        tables = _tables_with_admin()
        demo = export_pcornet(tables, _TERM_MAP, _CONFIG)["demographic"]
        assert demo["HISPANIC"].iloc[0] == "NI"


class TestEncounterMapping:
    @pytest.mark.parametrize(
        "enc_type,expected",
        [("inpatient", "IP"), ("outpatient", "AV"), ("emergency", "ED")],
    )
    def test_enc_type(self, enc_type, expected):
        tables = _tables_with_admin()
        tables["canonical_encounter"] = _make_encounter(encounter_type=enc_type)
        result = export_pcornet(tables, _TERM_MAP, _CONFIG)
        assert result["encounter"]["ENC_TYPE"].iloc[0] == expected

    def test_datetime_split(self):
        tables = _tables_with_admin()
        enc = export_pcornet(tables, _TERM_MAP, _CONFIG)["encounter"]
        assert enc["ADMIT_DATE"].iloc[0] == "2023-01-15"
        assert enc["ADMIT_TIME"].iloc[0] == "10:00"
        assert enc["DISCHARGE_DATE"].iloc[0] == "2023-01-15"
        assert enc["DISCHARGE_TIME"].iloc[0] == "11:00"


class TestLabResultCmMapping:
    def test_lab_loinc_uses_standard_code(self):
        tables = _tables_with_admin()
        lab = export_pcornet(tables, _TERM_MAP, _CONFIG)["lab_result_cm"]
        assert lab["LAB_LOINC"].iloc[0] == "4548-4"

    def test_raw_lab_code_uses_local_code(self):
        tables = _tables_with_admin()
        lab = export_pcornet(tables, _TERM_MAP, _CONFIG)["lab_result_cm"]
        assert lab["RAW_LAB_CODE"].iloc[0] == "LAB-000001"

    @pytest.mark.parametrize("flag,expected", [("H", "AH"), ("L", "AL")])
    def test_abn_ind(self, flag, expected):
        tables = _tables_with_admin()
        tables["canonical_lab_result"] = _make_lab(abnormal_flag=flag)
        lab = export_pcornet(tables, _TERM_MAP, _CONFIG)["lab_result_cm"]
        assert lab["ABN_IND"].iloc[0] == expected

    def test_abn_ind_null_default(self):
        tables = _tables_with_admin()
        tables["canonical_lab_result"] = _make_lab(abnormal_flag=pd.NA)
        lab = export_pcornet(tables, _TERM_MAP, _CONFIG)["lab_result_cm"]
        assert lab["ABN_IND"].iloc[0] == "NI"

    def test_datetime_split(self):
        """LAB_RESULT_DATE/TIME from coalesce(collection, result)."""
        tables = _tables_with_admin()
        lab = export_pcornet(tables, _TERM_MAP, _CONFIG)["lab_result_cm"]
        assert lab["LAB_RESULT_DATE"].iloc[0] == "2023-01-15"
        assert lab["LAB_RESULT_TIME"].iloc[0] == "10:00"

    def test_result_fields(self):
        tables = _tables_with_admin()
        lab = export_pcornet(tables, _TERM_MAP, _CONFIG)["lab_result_cm"]
        assert lab["RESULT_NUM"].iloc[0] == 6.5
        assert lab["RESULT_UNIT"].iloc[0] == "%"
        assert lab["RAW_RESULT"].iloc[0] == "6.5"


class TestPrescribingMapping:
    def test_rxnorm_cui_uses_standard_code(self):
        tables = _tables_with_admin()
        rx = export_pcornet(tables, _TERM_MAP, _CONFIG)["prescribing"]
        assert rx["RXNORM_CUI"].iloc[0] == "314076"

    def test_prn_flag_false(self):
        tables = _tables_with_admin()
        rx = export_pcornet(tables, _TERM_MAP, _CONFIG)["prescribing"]
        assert rx["RX_PRN_FLAG"].iloc[0] == "N"

    def test_prn_flag_true(self):
        tables = _tables_with_admin()
        tables["canonical_med_order"] = _make_med_order(prn_flag=True)
        rx = export_pcornet(tables, _TERM_MAP, _CONFIG)["prescribing"]
        assert rx["RX_PRN_FLAG"].iloc[0] == "Y"

    def test_datetime_splits(self):
        tables = _tables_with_admin()
        rx = export_pcornet(tables, _TERM_MAP, _CONFIG)["prescribing"]
        assert rx["RX_ORDER_DATE"].iloc[0] == "2023-01-15"
        assert rx["RX_ORDER_TIME"].iloc[0] == "09:00"
        assert rx["RX_START_DATE"].iloc[0] == "2023-01-15"
        assert rx["RX_END_DATE"].iloc[0] == "2023-02-14"

    def test_dose_fields(self):
        tables = _tables_with_admin()
        rx = export_pcornet(tables, _TERM_MAP, _CONFIG)["prescribing"]
        assert rx["RX_DOSE_ORDERED"].iloc[0] == 10.0
        assert rx["RX_DOSE_ORDERED_UNIT"].iloc[0] == "mg"
        assert rx["RX_ROUTE"].iloc[0] == "oral"
        assert rx["RX_FREQUENCY"].iloc[0] == "QD"
        assert rx["RAW_RX_MED_NAME"].iloc[0] == "Lisinopril 10mg Tab"


class TestMedAdminMapping:
    def test_medadmin_code_uses_standard_code(self):
        tables = _tables_with_admin()
        ma = export_pcornet(tables, _TERM_MAP, _CONFIG)["med_admin"]
        assert ma["MEDADMIN_CODE"].iloc[0] == "314076"

    def test_datetime_split(self):
        tables = _tables_with_admin()
        ma = export_pcornet(tables, _TERM_MAP, _CONFIG)["med_admin"]
        assert ma["MEDADMIN_START_DATE"].iloc[0] == "2023-01-15"
        assert ma["MEDADMIN_START_TIME"].iloc[0] == "10:00"

    def test_dose_fields(self):
        tables = _tables_with_admin()
        ma = export_pcornet(tables, _TERM_MAP, _CONFIG)["med_admin"]
        assert ma["MEDADMIN_DOSE_ADMIN"].iloc[0] == 10.0
        assert ma["MEDADMIN_DOSE_ADMIN_UNIT"].iloc[0] == "mg"
        assert ma["MEDADMIN_ROUTE"].iloc[0] == "oral"
        assert ma["MEDADMIN_TYPE"].iloc[0] == "bolus"

    def test_raw_med_name(self):
        tables = _tables_with_admin()
        ma = export_pcornet(tables, _TERM_MAP, _CONFIG)["med_admin"]
        assert ma["RAW_MEDADMIN_MED_NAME"].iloc[0] == "Lisinopril 10mg Tab"


def _load_real_config():
    path = Path("configs/generator/target_schemas.yaml")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)["pcornet"]


class TestRealConfigAlignment:
    """Tests that use the real target_schemas.yaml to catch config drift."""

    def test_sex_mapping_with_real_config(self):
        real_config = _load_real_config()
        for sex, expected in [("M", "M"), ("F", "F"), ("U", "NI")]:
            tables = _tables_with_admin()
            tables["canonical_patient"] = _make_patient(sex=sex)
            demo = export_pcornet(tables, _TERM_MAP, real_config)["demographic"]
            assert demo["SEX"].iloc[0] == expected, f"Failed for sex={sex}"

    def test_enc_type_with_real_config(self):
        real_config = _load_real_config()
        for enc_type, expected in [("inpatient", "IP"), ("outpatient", "AV"), ("emergency", "ED"), ("icu", "IP")]:
            tables = _tables_with_admin()
            tables["canonical_encounter"] = _make_encounter(encounter_type=enc_type)
            enc = export_pcornet(tables, _TERM_MAP, real_config)["encounter"]
            assert enc["ENC_TYPE"].iloc[0] == expected, f"Failed for {enc_type}"

    def test_prn_flag_boolean_with_real_config(self):
        """Ensures Python booleans map correctly with the real YAML config."""
        real_config = _load_real_config()
        tables = _tables_with_admin()
        tables["canonical_med_order"] = _make_med_order(prn_flag=True)
        rx = export_pcornet(tables, _TERM_MAP, real_config)["prescribing"]
        assert rx["RX_PRN_FLAG"].iloc[0] == "Y"

        tables["canonical_med_order"] = _make_med_order(prn_flag=False)
        rx = export_pcornet(tables, _TERM_MAP, real_config)["prescribing"]
        assert rx["RX_PRN_FLAG"].iloc[0] == "N"

    def test_abn_ind_with_real_config(self):
        real_config = _load_real_config()
        for flag, expected in [("H", "AH"), ("L", "AL")]:
            tables = _tables_with_admin()
            tables["canonical_lab_result"] = _make_lab(abnormal_flag=flag)
            lab = export_pcornet(tables, _TERM_MAP, real_config)["lab_result_cm"]
            assert lab["ABN_IND"].iloc[0] == expected, f"Failed for {flag}"
