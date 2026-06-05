from __future__ import annotations

import pandas as pd

from src.export.export_helpers import coalesce, lookup_value_set, split_datetime


def export_pcornet(
    tables: dict[str, pd.DataFrame],
    term_map: pd.DataFrame,
    config: dict,
) -> dict[str, pd.DataFrame]:
    """Export enriched canonical tables to PCORnet CDM v7.0 DataFrames.

    Args:
        tables: Enriched canonical tables dict.
        term_map: Term map DataFrame with local_code -> standard_code mappings.
        config: Target schema config (pcornet section from target_schemas.yaml).

    Returns:
        Dict of PCORnet table name -> DataFrame.
    """
    vs = config.get("value_sets", {})
    code_lookup = _build_code_lookup(term_map)

    result: dict[str, pd.DataFrame] = {}
    result["demographic"] = _export_demographic(tables["canonical_patient"], vs)
    result["encounter"] = _export_encounter(tables["canonical_encounter"], vs)
    result["lab_result_cm"] = _export_lab_result_cm(tables["canonical_lab_result"], vs, code_lookup)
    result["prescribing"] = _export_prescribing(tables["canonical_med_order"], vs, code_lookup)
    if "canonical_med_admin" in tables:
        result["med_admin"] = _export_med_admin(tables["canonical_med_admin"], code_lookup)
    return result


def _build_code_lookup(term_map: pd.DataFrame) -> dict[str, str]:
    """Build local_code -> standard_code lookup from term_map."""
    if term_map is None or term_map.empty:
        return {}
    return dict(zip(term_map["local_code"].astype(str), term_map["standard_code"].astype(str)))


def _export_demographic(df: pd.DataFrame, vs: dict) -> pd.DataFrame:
    sex_map = vs.get("SEX", {})

    out = pd.DataFrame()
    out["PATID"] = df["patient_id"]
    out["BIRTH_DATE"] = pd.to_datetime(df["date_of_birth"], errors="coerce").dt.strftime("%Y-%m-%d")
    out["SEX"] = df["sex"].map(lambda v: lookup_value_set(v, sex_map, default="NI"))
    out["RACE"] = df["race"].fillna("NI")
    out["HISPANIC"] = "NI"
    return out


def _export_encounter(df: pd.DataFrame, vs: dict) -> pd.DataFrame:
    enc_map = vs.get("ENC_TYPE", {})

    out = pd.DataFrame()
    out["ENCOUNTERID"] = df["encounter_id"]
    out["PATID"] = df["patient_id"]
    out["ENC_TYPE"] = df["encounter_type"].map(lambda v: lookup_value_set(v, enc_map, default="OT"))

    admit_split = df["admit_datetime"].apply(split_datetime)
    out["ADMIT_DATE"] = admit_split.apply(lambda x: x[0])
    out["ADMIT_TIME"] = admit_split.apply(lambda x: x[1])

    discharge_split = df["discharge_datetime"].apply(split_datetime)
    out["DISCHARGE_DATE"] = discharge_split.apply(lambda x: x[0])
    out["DISCHARGE_TIME"] = discharge_split.apply(lambda x: x[1])
    return out


def _export_lab_result_cm(df: pd.DataFrame, vs: dict, code_lookup: dict) -> pd.DataFrame:
    abn_map = vs.get("ABN_IND", {})

    out = pd.DataFrame()
    out["LAB_RESULT_CM_ID"] = df["lab_result_id"]
    out["PATID"] = df["patient_id"]
    out["ENCOUNTERID"] = df["encounter_id"]
    out["LAB_NAME"] = df["test_name"]
    out["SPECIMEN_SOURCE"] = df.get("specimen_type")
    out["LAB_LOINC"] = df["test_code"].map(lambda v: code_lookup.get(str(v), "") if pd.notna(v) else "")

    # coalesce collection_datetime, result_datetime then split
    dt_col = df.apply(
        lambda r: coalesce(r.get("collection_datetime"), r.get("result_datetime")),
        axis=1,
    )
    dt_split = dt_col.apply(split_datetime)
    out["LAB_RESULT_DATE"] = dt_split.apply(lambda x: x[0])
    out["LAB_RESULT_TIME"] = dt_split.apply(lambda x: x[1])

    out["RESULT_NUM"] = df["result_value"]
    out["RESULT_QUAL"] = df.get("result_text", pd.Series(dtype="object")).fillna("NI")
    out["RESULT_UNIT"] = df.get("result_unit")
    out["NORM_RANGE_LOW"] = df.get("reference_range_low")
    out["NORM_RANGE_HIGH"] = df.get("reference_range_high")
    out["ABN_IND"] = df.get("abnormal_flag", pd.Series(dtype="object")).map(
        lambda v: lookup_value_set(v, abn_map, default="NI")
    )
    out["RAW_RESULT"] = df.get("result_value_raw")
    out["RAW_LAB_NAME"] = df["test_name"]
    out["RAW_LAB_CODE"] = df["test_code"]
    out["RAW_UNIT"] = df.get("result_unit")
    return out


def _export_prescribing(df: pd.DataFrame, vs: dict, code_lookup: dict) -> pd.DataFrame:
    prn_map = vs.get("RX_PRN_FLAG", {})

    out = pd.DataFrame()
    out["PRESCRIBINGID"] = df["med_order_id"]
    out["PATID"] = df["patient_id"]
    out["ENCOUNTERID"] = df["encounter_id"]

    # Order datetime split
    order_dt = df.get("order_datetime", pd.Series(dtype="object"))
    order_split = order_dt.apply(split_datetime)
    out["RX_ORDER_DATE"] = order_split.apply(lambda x: x[0])
    out["RX_ORDER_TIME"] = order_split.apply(lambda x: x[1])

    # Start datetime split
    start_split = df["start_datetime"].apply(split_datetime)
    out["RX_START_DATE"] = start_split.apply(lambda x: x[0])
    out["RX_START_TIME"] = start_split.apply(lambda x: x[1])

    # Stop datetime split
    stop_dt = df.get("stop_datetime", pd.Series(dtype="object"))
    stop_split = stop_dt.apply(split_datetime)
    out["RX_END_DATE"] = stop_split.apply(lambda x: x[0])
    out["RX_END_TIME"] = stop_split.apply(lambda x: x[1])

    out["RXNORM_CUI"] = df["drug_code"].map(lambda v: code_lookup.get(str(v), "") if pd.notna(v) else "")
    out["RX_DOSE_ORDERED"] = df.get("dose_value")
    out["RX_DOSE_ORDERED_UNIT"] = df.get("dose_unit")
    out["RX_ROUTE"] = df.get("route")
    out["RX_FREQUENCY"] = df.get("frequency")
    out["RX_PRN_FLAG"] = df.get("prn_flag", pd.Series(dtype="object")).map(
        lambda v: lookup_value_set(v, prn_map, default="NI") if pd.notna(v) else "NI"
    )
    out["RX_REFILLS"] = df.get("refills")
    out["RX_DAYS_SUPPLY"] = df.get("days_supply")
    out["RX_QUANTITY"] = df.get("quantity")
    out["RX_DOSE_FORM"] = df.get("form")
    out["RAW_RX_MED_NAME"] = df["drug_name"]
    return out


def _export_med_admin(df: pd.DataFrame, code_lookup: dict) -> pd.DataFrame:
    out = pd.DataFrame()
    out["MEDADMINID"] = df["med_admin_id"]
    out["PATID"] = df["patient_id"]
    out["ENCOUNTERID"] = df["encounter_id"]

    start_split = df["admin_datetime"].apply(split_datetime)
    out["MEDADMIN_START_DATE"] = start_split.apply(lambda x: x[0])
    out["MEDADMIN_START_TIME"] = start_split.apply(lambda x: x[1])

    stop_dt = df.get("admin_end_datetime", pd.Series(dtype="object"))
    stop_split = stop_dt.apply(split_datetime)
    out["MEDADMIN_STOP_DATE"] = stop_split.apply(lambda x: x[0])
    out["MEDADMIN_STOP_TIME"] = stop_split.apply(lambda x: x[1])

    out["MEDADMIN_TYPE"] = df.get("admin_type")
    out["MEDADMIN_CODE"] = df["drug_code"].map(lambda v: code_lookup.get(str(v), "") if pd.notna(v) else "")
    out["MEDADMIN_DOSE_ADMIN"] = df.get("dose_given")
    out["MEDADMIN_DOSE_ADMIN_UNIT"] = df.get("dose_given_unit")
    out["MEDADMIN_ROUTE"] = df.get("route")
    out["RAW_MEDADMIN_MED_NAME"] = df["drug_name"]
    return out
