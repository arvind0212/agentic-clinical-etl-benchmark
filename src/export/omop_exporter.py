from __future__ import annotations

import pandas as pd

from src.export.export_helpers import (
    build_surrogate_map,
    coalesce,
    extract_date,
    lookup_value_set,
    map_to_surrogate,
)


def export_omop(
    tables: dict[str, pd.DataFrame],
    config: dict,
) -> dict[str, pd.DataFrame]:
    """Export enriched canonical tables to OMOP CDM v5.4 DataFrames.

    Args:
        tables: Enriched canonical tables dict.
        config: Target schema config (omop section from target_schemas.yaml).

    Returns:
        Dict of OMOP table name -> DataFrame.
    """
    vs = config.get("value_sets", {})

    # Build surrogate key maps for shared FK columns
    patient_map = build_surrogate_map(tables["canonical_patient"]["patient_id"])
    encounter_map = build_surrogate_map(tables["canonical_encounter"]["encounter_id"])

    result: dict[str, pd.DataFrame] = {}
    result["person"] = _export_person(tables["canonical_patient"], vs, patient_map)
    result["visit_occurrence"] = _export_visit_occurrence(
        tables["canonical_encounter"], vs, patient_map, encounter_map
    )
    result["measurement"] = _export_measurement(
        tables["canonical_lab_result"], vs, patient_map, encounter_map
    )
    result["drug_exposure"] = _export_drug_exposure(
        tables["canonical_med_order"], vs, patient_map, encounter_map
    )
    return result


def _export_person(df: pd.DataFrame, vs: dict, patient_map: dict[str, int]) -> pd.DataFrame:
    gender_map = vs.get("gender_concept_id", {})

    out = pd.DataFrame()
    out["person_id"] = map_to_surrogate(df["patient_id"], patient_map)
    out["gender_concept_id"] = df["sex"].map(lambda v: lookup_value_set(v, gender_map, default=0))
    out["year_of_birth"] = pd.to_datetime(df["date_of_birth"], errors="coerce").dt.year
    out["month_of_birth"] = pd.to_datetime(df["date_of_birth"], errors="coerce").dt.month
    out["day_of_birth"] = pd.to_datetime(df["date_of_birth"], errors="coerce").dt.day
    out["birth_datetime"] = df["date_of_birth"]
    out["race_concept_id"] = 0
    out["ethnicity_concept_id"] = 0
    out["person_source_value"] = df["patient_id"]
    out["gender_source_value"] = df["sex"]
    out["race_source_value"] = df["race"]
    out["ethnicity_source_value"] = ""
    return out


def _export_visit_occurrence(
    df: pd.DataFrame, vs: dict, patient_map: dict[str, int], encounter_map: dict[str, int]
) -> pd.DataFrame:
    visit_map = vs.get("visit_concept_id", {})
    visit_type = vs.get("visit_type_concept_id", 0)

    out = pd.DataFrame()
    out["visit_occurrence_id"] = map_to_surrogate(df["encounter_id"], encounter_map)
    out["person_id"] = map_to_surrogate(df["patient_id"], patient_map)
    out["visit_concept_id"] = df["encounter_type"].map(lambda v: lookup_value_set(v, visit_map, default=0))
    out["visit_start_date"] = df["admit_datetime"].map(extract_date)
    out["visit_start_datetime"] = df["admit_datetime"]
    out["visit_end_date"] = df.apply(
        lambda r: extract_date(r["discharge_datetime"]) or extract_date(r["admit_datetime"]),
        axis=1,
    )
    out["visit_end_datetime"] = df["discharge_datetime"]
    out["visit_type_concept_id"] = visit_type
    out["visit_source_value"] = df["encounter_id"]
    return out


def _export_measurement(
    df: pd.DataFrame, vs: dict, patient_map: dict[str, int], encounter_map: dict[str, int]
) -> pd.DataFrame:
    meas_type = vs.get("measurement_type_concept_id", 0)

    # Build surrogate map for lab_result_id (prefixed IDs like LABR-000001)
    lab_map = build_surrogate_map(df["lab_result_id"])

    out = pd.DataFrame()
    out["measurement_id"] = map_to_surrogate(df["lab_result_id"], lab_map)
    out["person_id"] = map_to_surrogate(df["patient_id"], patient_map)
    out["measurement_concept_id"] = 0

    # coalesce collection_datetime, result_datetime
    out["measurement_datetime"] = df.apply(
        lambda r: coalesce(r.get("collection_datetime"), r.get("result_datetime")),
        axis=1,
    )
    out["measurement_date"] = out["measurement_datetime"].map(extract_date)
    out["measurement_type_concept_id"] = meas_type
    out["value_as_number"] = df["result_value"]
    out["unit_source_value"] = df.get("result_unit")
    out["range_low"] = df.get("reference_range_low")
    out["range_high"] = df.get("reference_range_high")
    out["measurement_source_value"] = df["test_name"]
    out["value_source_value"] = df.get("result_value_raw")
    out["visit_occurrence_id"] = map_to_surrogate(df["encounter_id"], encounter_map)
    return out


def _export_drug_exposure(
    df: pd.DataFrame, vs: dict, patient_map: dict[str, int], encounter_map: dict[str, int]
) -> pd.DataFrame:
    drug_type = vs.get("drug_type_concept_id", 0)

    # Build surrogate map for med_order_id (prefixed IDs like MEDO-000001)
    order_map = build_surrogate_map(df["med_order_id"])

    out = pd.DataFrame()
    out["drug_exposure_id"] = map_to_surrogate(df["med_order_id"], order_map)
    out["person_id"] = map_to_surrogate(df["patient_id"], patient_map)
    out["drug_concept_id"] = 0
    out["drug_exposure_start_date"] = df["start_datetime"].map(extract_date)
    out["drug_exposure_start_datetime"] = df["start_datetime"]

    # End date: stop_datetime -> start_date + days_supply -> start_date
    out["drug_exposure_end_date"] = df.apply(_compute_drug_end_date, axis=1)
    out["drug_exposure_end_datetime"] = df["stop_datetime"]
    out["drug_type_concept_id"] = drug_type
    out["quantity"] = df.get("quantity")
    out["days_supply"] = _safe_int_series(df.get("days_supply"))
    out["refills"] = _safe_int_series(df.get("refills"))
    out["sig"] = df.apply(_build_sig, axis=1)
    out["route_source_value"] = df.get("route")
    out["drug_source_value"] = df["drug_name"]
    out["visit_occurrence_id"] = map_to_surrogate(df["encounter_id"], encounter_map)
    return out


def _compute_drug_end_date(row: pd.Series) -> str | None:
    """Compute drug_exposure_end_date with fallback chain."""
    end = extract_date(row.get("stop_datetime"))
    if end:
        return end

    start = extract_date(row.get("start_datetime"))
    if start:
        days = row.get("days_supply")
        if days is not None and not (isinstance(days, float) and pd.isna(days)):
            try:
                from datetime import timedelta

                start_dt = pd.to_datetime(start)
                end_dt = start_dt + timedelta(days=int(days))
                return end_dt.strftime("%Y-%m-%d")
            except (ValueError, TypeError):
                pass
        return start
    return None


def _build_sig(row: pd.Series) -> str | None:
    """Build sig string from dose_value, dose_unit, frequency."""
    parts = []
    dose_val = row.get("dose_value")
    dose_unit = row.get("dose_unit")
    freq = row.get("frequency")

    if dose_val is not None and not (isinstance(dose_val, float) and pd.isna(dose_val)):
        parts.append(str(dose_val))
    if dose_unit is not None and not pd.isna(dose_unit):
        parts.append(str(dose_unit))
    if freq is not None and not pd.isna(freq):
        parts.append(str(freq))

    return " ".join(parts) if parts else None


def _safe_int_series(series: pd.Series | None) -> pd.Series:
    """Convert series to nullable integer, handling NaN gracefully."""
    if series is None:
        return pd.Series(dtype="Int64")
    return pd.to_numeric(series, errors="coerce").astype("Int64")
