from __future__ import annotations

from typing import Any


def build_schema_map(schema: dict) -> Any:
    import pandas as pd

    targets = ["OMOP", "PCORnet"]
    fields = _canonical_fields(schema)

    rows: list[dict[str, Any]] = []
    for table_name, field_name in fields:
        for target in targets:
            mapping = _mapping_lookup(table_name, field_name, target)
            if mapping is None:
                rows.append(
                    {
                        "canonical_table": table_name,
                        "canonical_field": field_name,
                        "target_model": target,
                        "target_table": "",
                        "target_field": "",
                        "transform_rule_id": "",
                        "notes": "no_direct_mapping",
                    }
                )
            else:
                rows.append(
                    {
                        "canonical_table": table_name,
                        "canonical_field": field_name,
                        "target_model": target,
                        "target_table": mapping.get("target_table", ""),
                        "target_field": mapping.get("target_field", ""),
                        "transform_rule_id": mapping.get("transform_rule_id", ""),
                        "notes": mapping.get("notes", ""),
                    }
                )

    df = pd.DataFrame(rows)
    return df.sort_values(
        by=["canonical_table", "canonical_field", "target_model"],
        kind="mergesort",
    ).reset_index(drop=True)


def _canonical_fields(schema: dict) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for table_name, table in (schema.get("tables") or {}).items():
        for field in table.get("fields") or []:
            name = field.get("name")
            if name:
                out.append((table_name, name))
    return out


def _mapping_lookup(table: str, field: str, target: str) -> dict[str, str] | None:
    return _MAPPINGS.get((table, field, target))


_MAPPINGS: dict[tuple[str, str, str], dict[str, str]] = {
    # canonical_patient
    ("canonical_patient", "patient_id", "OMOP"): {
        "target_table": "person",
        "target_field": "person_source_value",
        "notes": "local patient identifier",
    },
    ("canonical_patient", "patient_id", "PCORnet"): {
        "target_table": "demographic",
        "target_field": "PATID",
    },
    ("canonical_patient", "date_of_birth", "OMOP"): {
        "target_table": "person",
        "target_field": "birth_datetime",
    },
    ("canonical_patient", "date_of_birth", "PCORnet"): {
        "target_table": "demographic",
        "target_field": "BIRTH_DATE",
    },
    ("canonical_patient", "sex", "OMOP"): {
        "target_table": "person",
        "target_field": "gender_source_value",
    },
    ("canonical_patient", "sex", "PCORnet"): {
        "target_table": "demographic",
        "target_field": "SEX",
    },
    ("canonical_patient", "race", "OMOP"): {
        "target_table": "person",
        "target_field": "race_source_value",
    },
    ("canonical_patient", "race", "PCORnet"): {
        "target_table": "demographic",
        "target_field": "RACE",
    },

    # canonical_encounter
    ("canonical_encounter", "encounter_id", "OMOP"): {
        "target_table": "visit_occurrence",
        "target_field": "visit_source_value",
    },
    ("canonical_encounter", "encounter_id", "PCORnet"): {
        "target_table": "encounter",
        "target_field": "ENCOUNTERID",
    },
    ("canonical_encounter", "patient_id", "OMOP"): {
        "target_table": "visit_occurrence",
        "target_field": "person_id",
    },
    ("canonical_encounter", "patient_id", "PCORnet"): {
        "target_table": "encounter",
        "target_field": "PATID",
    },
    ("canonical_encounter", "encounter_type", "OMOP"): {
        "target_table": "visit_occurrence",
        "target_field": "visit_source_value",
        "notes": "mapped via visit concept lookup later",
    },
    ("canonical_encounter", "encounter_type", "PCORnet"): {
        "target_table": "encounter",
        "target_field": "ENC_TYPE",
    },
    ("canonical_encounter", "admit_datetime", "OMOP"): {
        "target_table": "visit_occurrence",
        "target_field": "visit_start_datetime",
    },
    ("canonical_encounter", "admit_datetime", "PCORnet"): {
        "target_table": "encounter",
        "target_field": "ADMIT_DATE+TIME",
    },
    ("canonical_encounter", "discharge_datetime", "OMOP"): {
        "target_table": "visit_occurrence",
        "target_field": "visit_end_datetime",
    },
    ("canonical_encounter", "discharge_datetime", "PCORnet"): {
        "target_table": "encounter",
        "target_field": "DISCHARGE_DATE+TIME",
    },

    # canonical_lab_result
    ("canonical_lab_result", "lab_result_id", "OMOP"): {
        "target_table": "measurement",
        "target_field": "measurement_id",
    },
    ("canonical_lab_result", "lab_result_id", "PCORnet"): {
        "target_table": "lab_result_cm",
        "target_field": "LAB_RESULT_CM_ID",
    },
    ("canonical_lab_result", "patient_id", "OMOP"): {
        "target_table": "measurement",
        "target_field": "person_id",
    },
    ("canonical_lab_result", "patient_id", "PCORnet"): {
        "target_table": "lab_result_cm",
        "target_field": "PATID",
    },
    ("canonical_lab_result", "encounter_id", "OMOP"): {
        "target_table": "measurement",
        "target_field": "visit_occurrence_id",
    },
    ("canonical_lab_result", "encounter_id", "PCORnet"): {
        "target_table": "lab_result_cm",
        "target_field": "ENCOUNTERID",
    },
    ("canonical_lab_result", "test_code", "OMOP"): {
        "target_table": "measurement",
        "target_field": "measurement_concept_id",
        "notes": "hardcoded to 0 (no OMOP vocabulary pinned); source preserved in measurement_source_value",
    },
    ("canonical_lab_result", "test_code", "PCORnet"): {
        "target_table": "lab_result_cm",
        "target_field": "LAB_LOINC",
    },
    ("canonical_lab_result", "test_name", "OMOP"): {
        "target_table": "measurement",
        "target_field": "measurement_source_value",
    },
    ("canonical_lab_result", "test_name", "PCORnet"): {
        "target_table": "lab_result_cm",
        "target_field": "LAB_NAME",
    },
    ("canonical_lab_result", "specimen_type", "PCORnet"): {
        "target_table": "lab_result_cm",
        "target_field": "SPECIMEN_SOURCE",
    },
    ("canonical_lab_result", "collection_datetime", "OMOP"): {
        "target_table": "measurement",
        "target_field": "measurement_datetime",
        "transform_rule_id": "measurement_datetime_preferred",
    },
    ("canonical_lab_result", "collection_datetime", "PCORnet"): {
        "target_table": "lab_result_cm",
        "target_field": "LAB_RESULT_DATE+TIME",
        "transform_rule_id": "measurement_datetime_preferred",
    },
    ("canonical_lab_result", "result_datetime", "OMOP"): {
        "target_table": "measurement",
        "target_field": "measurement_datetime",
        "transform_rule_id": "measurement_datetime_preferred",
        "notes": "fallback when collection_datetime missing",
    },
    ("canonical_lab_result", "result_datetime", "PCORnet"): {
        "target_table": "lab_result_cm",
        "target_field": "LAB_RESULT_DATE+TIME",
        "transform_rule_id": "measurement_datetime_preferred",
        "notes": "fallback when collection_datetime missing",
    },
    ("canonical_lab_result", "result_value", "OMOP"): {
        "target_table": "measurement",
        "target_field": "value_as_number",
    },
    ("canonical_lab_result", "result_value", "PCORnet"): {
        "target_table": "lab_result_cm",
        "target_field": "RESULT_NUM",
    },
    ("canonical_lab_result", "result_text", "OMOP"): {
        "target_table": "measurement",
        "target_field": "value_as_concept_id",
    },
    ("canonical_lab_result", "result_text", "PCORnet"): {
        "target_table": "lab_result_cm",
        "target_field": "RESULT_QUAL",
    },
    ("canonical_lab_result", "result_value_raw", "PCORnet"): {
        "target_table": "lab_result_cm",
        "target_field": "RAW_RESULT",
    },
    ("canonical_lab_result", "value_code", "OMOP"): {
        "target_table": "measurement",
        "target_field": "value_as_concept_id",
    },
    ("canonical_lab_result", "value_code", "PCORnet"): {
        "target_table": "lab_result_cm",
        "target_field": "RESULT_SNOMED",
    },
    ("canonical_lab_result", "result_unit", "OMOP"): {
        "target_table": "measurement",
        "target_field": "unit_source_value",
    },
    ("canonical_lab_result", "result_unit", "PCORnet"): {
        "target_table": "lab_result_cm",
        "target_field": "RESULT_UNIT",
    },
    ("canonical_lab_result", "reference_range_low", "OMOP"): {
        "target_table": "measurement",
        "target_field": "range_low",
    },
    ("canonical_lab_result", "reference_range_low", "PCORnet"): {
        "target_table": "lab_result_cm",
        "target_field": "NORM_RANGE_LOW",
    },
    ("canonical_lab_result", "reference_range_high", "OMOP"): {
        "target_table": "measurement",
        "target_field": "range_high",
    },
    ("canonical_lab_result", "reference_range_high", "PCORnet"): {
        "target_table": "lab_result_cm",
        "target_field": "NORM_RANGE_HIGH",
    },
    ("canonical_lab_result", "abnormal_flag", "PCORnet"): {
        "target_table": "lab_result_cm",
        "target_field": "ABN_IND",
    },

    # canonical_med_order
    ("canonical_med_order", "med_order_id", "OMOP"): {
        "target_table": "drug_exposure",
        "target_field": "drug_exposure_id",
    },
    ("canonical_med_order", "med_order_id", "PCORnet"): {
        "target_table": "prescribing",
        "target_field": "PRESCRIBINGID",
    },
    ("canonical_med_order", "patient_id", "OMOP"): {
        "target_table": "drug_exposure",
        "target_field": "person_id",
    },
    ("canonical_med_order", "patient_id", "PCORnet"): {
        "target_table": "prescribing",
        "target_field": "PATID",
    },
    ("canonical_med_order", "encounter_id", "OMOP"): {
        "target_table": "drug_exposure",
        "target_field": "visit_occurrence_id",
    },
    ("canonical_med_order", "encounter_id", "PCORnet"): {
        "target_table": "prescribing",
        "target_field": "ENCOUNTERID",
    },
    ("canonical_med_order", "drug_code", "OMOP"): {
        "target_table": "drug_exposure",
        "target_field": "drug_concept_id",
        "notes": "hardcoded to 0 (no OMOP vocabulary pinned); source preserved in drug_source_value",
    },
    ("canonical_med_order", "drug_code", "PCORnet"): {
        "target_table": "prescribing",
        "target_field": "RXNORM_CUI",
    },
    ("canonical_med_order", "drug_name", "OMOP"): {
        "target_table": "drug_exposure",
        "target_field": "drug_source_value",
    },
    ("canonical_med_order", "drug_name", "PCORnet"): {
        "target_table": "prescribing",
        "target_field": "RAW_RX_MED_NAME",
    },
    ("canonical_med_order", "dose_value", "OMOP"): {
        "target_table": "drug_exposure",
        "target_field": "sig",
        "notes": "dose captured in free-text sig",
    },
    ("canonical_med_order", "dose_value", "PCORnet"): {
        "target_table": "prescribing",
        "target_field": "RX_DOSE_ORDERED",
    },
    ("canonical_med_order", "dose_unit", "OMOP"): {
        "target_table": "drug_exposure",
        "target_field": "sig",
        "notes": "dose captured in free-text sig",
    },
    ("canonical_med_order", "dose_unit", "PCORnet"): {
        "target_table": "prescribing",
        "target_field": "RX_DOSE_ORDERED_UNIT",
    },
    ("canonical_med_order", "route", "OMOP"): {
        "target_table": "drug_exposure",
        "target_field": "route_source_value",
    },
    ("canonical_med_order", "route", "PCORnet"): {
        "target_table": "prescribing",
        "target_field": "RX_ROUTE",
    },
    ("canonical_med_order", "frequency", "OMOP"): {
        "target_table": "drug_exposure",
        "target_field": "sig",
    },
    ("canonical_med_order", "frequency", "PCORnet"): {
        "target_table": "prescribing",
        "target_field": "RX_FREQUENCY",
    },
    ("canonical_med_order", "form", "PCORnet"): {
        "target_table": "prescribing",
        "target_field": "RX_DOSE_FORM",
    },
    ("canonical_med_order", "prn_flag", "PCORnet"): {
        "target_table": "prescribing",
        "target_field": "RX_PRN_FLAG",
    },
    ("canonical_med_order", "order_datetime", "PCORnet"): {
        "target_table": "prescribing",
        "target_field": "RX_ORDER_DATE+TIME",
    },
    ("canonical_med_order", "start_datetime", "OMOP"): {
        "target_table": "drug_exposure",
        "target_field": "drug_exposure_start_datetime",
    },
    ("canonical_med_order", "start_datetime", "PCORnet"): {
        "target_table": "prescribing",
        "target_field": "RX_START_DATE+TIME",
    },
    ("canonical_med_order", "stop_datetime", "OMOP"): {
        "target_table": "drug_exposure",
        "target_field": "drug_exposure_end_datetime",
    },
    ("canonical_med_order", "stop_datetime", "PCORnet"): {
        "target_table": "prescribing",
        "target_field": "RX_END_DATE+TIME",
    },
    ("canonical_med_order", "quantity", "OMOP"): {
        "target_table": "drug_exposure",
        "target_field": "quantity",
    },
    ("canonical_med_order", "quantity", "PCORnet"): {
        "target_table": "prescribing",
        "target_field": "RX_QUANTITY",
    },
    ("canonical_med_order", "days_supply", "OMOP"): {
        "target_table": "drug_exposure",
        "target_field": "days_supply",
    },
    ("canonical_med_order", "days_supply", "PCORnet"): {
        "target_table": "prescribing",
        "target_field": "RX_DAYS_SUPPLY",
    },
    ("canonical_med_order", "refills", "OMOP"): {
        "target_table": "drug_exposure",
        "target_field": "refills",
    },
    ("canonical_med_order", "refills", "PCORnet"): {
        "target_table": "prescribing",
        "target_field": "RX_REFILLS",
    },

    # canonical_med_admin
    ("canonical_med_admin", "med_admin_id", "PCORnet"): {
        "target_table": "med_admin",
        "target_field": "MEDADMINID",
    },
    ("canonical_med_admin", "patient_id", "PCORnet"): {
        "target_table": "med_admin",
        "target_field": "PATID",
    },
    ("canonical_med_admin", "encounter_id", "PCORnet"): {
        "target_table": "med_admin",
        "target_field": "ENCOUNTERID",
    },
    ("canonical_med_admin", "drug_code", "PCORnet"): {
        "target_table": "med_admin",
        "target_field": "MEDADMIN_CODE",
    },
    ("canonical_med_admin", "drug_name", "PCORnet"): {
        "target_table": "med_admin",
        "target_field": "RAW_MEDADMIN_MED_NAME",
    },
    ("canonical_med_admin", "admin_datetime", "PCORnet"): {
        "target_table": "med_admin",
        "target_field": "MEDADMIN_START_DATE+TIME",
    },
    ("canonical_med_admin", "admin_end_datetime", "PCORnet"): {
        "target_table": "med_admin",
        "target_field": "MEDADMIN_STOP_DATE+TIME",
    },
    ("canonical_med_admin", "dose_given", "OMOP"): {
        "target_table": "drug_exposure",
        "target_field": "quantity",
        "notes": "if admin events are exported",
    },
    ("canonical_med_admin", "dose_given", "PCORnet"): {
        "target_table": "med_admin",
        "target_field": "MEDADMIN_DOSE_ADMIN",
    },
    ("canonical_med_admin", "dose_given_unit", "PCORnet"): {
        "target_table": "med_admin",
        "target_field": "MEDADMIN_DOSE_ADMIN_UNIT",
    },
    ("canonical_med_admin", "route", "PCORnet"): {
        "target_table": "med_admin",
        "target_field": "MEDADMIN_ROUTE",
    },
    ("canonical_med_admin", "admin_type", "PCORnet"): {
        "target_table": "med_admin",
        "target_field": "MEDADMIN_TYPE",
    },
}
