from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.utils.helpers import add_missing_schema_columns, make_sequential_ids, reorder_to_schema


@dataclass(frozen=True)
class CodeMaps:
    lab_original_to_local: dict[str, str]
    med_original_to_local: dict[str, str]


@dataclass(frozen=True)
class CanonicalDataset:
    tables: dict[str, Any]
    code_maps: CodeMaps
    report: dict[str, Any]


def convert_synthea_csv_dir(csv_dir: Path, *, schema: dict, strict: bool = True) -> CanonicalDataset:
    import pandas as pd

    csv_dir = Path(csv_dir)
    patients = pd.read_csv(csv_dir / "patients.csv")
    encounters = pd.read_csv(csv_dir / "encounters.csv")
    observations = pd.read_csv(csv_dir / "observations.csv")
    medications = pd.read_csv(csv_dir / "medications.csv")

    report: dict[str, Any] = {"dropped_rows": {"lab_result": 0, "med_order": 0}}

    canonical_patient = _convert_patient(patients, schema=schema)
    canonical_encounter = _convert_encounter(encounters, schema=schema)

    # Lab rows: CATEGORY == "laboratory"
    lab_obs = observations[observations.get("CATEGORY").fillna("") == "laboratory"].copy()
    lab_code_map = _make_local_code_map(lab_obs.get("CODE"), prefix="LAB")
    canonical_lab_result = _convert_lab_result(lab_obs, lab_code_map, schema=schema)

    med_code_map = _make_local_code_map(medications.get("CODE"), prefix="MED")
    canonical_med_order = _convert_med_order(medications, med_code_map, schema=schema)

    tables: dict[str, pd.DataFrame] = {
        "canonical_patient": canonical_patient,
        "canonical_encounter": canonical_encounter,
        "canonical_lab_result": canonical_lab_result,
        "canonical_med_order": canonical_med_order,
    }

    # Drop rows with unresolved FKs (by design for Phase 2). Fixtures should yield 0 drops.
    patient_ids = set(tables["canonical_patient"]["patient_id"].astype(str))
    encounter_ids = set(tables["canonical_encounter"]["encounter_id"].astype(str))

    before = len(tables["canonical_lab_result"])
    tables["canonical_lab_result"] = tables["canonical_lab_result"][
        tables["canonical_lab_result"]["patient_id"].astype(str).isin(patient_ids)
        & tables["canonical_lab_result"]["encounter_id"].astype(str).isin(encounter_ids)
    ].reset_index(drop=True)
    dropped = before - len(tables["canonical_lab_result"])
    report["dropped_rows"]["lab_result"] = dropped

    before = len(tables["canonical_med_order"])
    tables["canonical_med_order"] = tables["canonical_med_order"][
        tables["canonical_med_order"]["patient_id"].astype(str).isin(patient_ids)
        & tables["canonical_med_order"]["encounter_id"].astype(str).isin(encounter_ids)
    ].reset_index(drop=True)
    dropped = before - len(tables["canonical_med_order"])
    report["dropped_rows"]["med_order"] = dropped

    if strict and (report["dropped_rows"]["lab_result"] or report["dropped_rows"]["med_order"]):
        raise ValueError(f"Unresolved FK rows were dropped: {report['dropped_rows']}")

    # Re-assign sequential IDs after dropping to keep IDs contiguous/deterministic.
    tables["canonical_lab_result"]["lab_result_id"] = make_sequential_ids(
        "LABR", len(tables["canonical_lab_result"])
    )
    tables["canonical_med_order"]["med_order_id"] = make_sequential_ids(
        "MEDO", len(tables["canonical_med_order"])
    )

    # Ensure column order matches schema for nicer diffs and stable CSV output.
    for name, df in tables.items():
        tables[name] = reorder_to_schema(df, table_name=name, schema=schema)

    return CanonicalDataset(
        tables=tables,
        code_maps=CodeMaps(lab_original_to_local=lab_code_map, med_original_to_local=med_code_map),
        report=report,
    )


def _convert_patient(patients, *, schema: dict):
    import pandas as pd

    out = pd.DataFrame()
    out["patient_id"] = patients["Id"].astype(str)
    out["date_of_birth"] = pd.to_datetime(patients["BIRTHDATE"], errors="coerce").dt.date.astype("string")

    def _norm_sex(v: Any) -> str:
        s = "" if v is None else str(v).strip().upper()
        if s in {"M", "MALE"}:
            return "M"
        if s in {"F", "FEMALE"}:
            return "F"
        return "U"

    out["sex"] = patients.get("GENDER", "").map(_norm_sex).astype("string")
    race = patients.get("RACE")
    out["race"] = race.astype("string") if race is not None else pd.Series([pd.NA] * len(out), dtype="string")

    return add_missing_schema_columns(out, table_name="canonical_patient", schema=schema)


def _convert_encounter(encounters, *, schema: dict):
    import pandas as pd

    out = pd.DataFrame()
    out["encounter_id"] = encounters["Id"].astype(str)
    out["patient_id"] = encounters["PATIENT"].astype(str)

    def _map_type(v: Any) -> str:
        s = "" if v is None else str(v).strip().lower()
        if s == "emergency":
            return "emergency"
        if s in {"wellness", "ambulatory", "outpatient"}:
            return "outpatient"
        return "outpatient"

    out["encounter_type"] = encounters.get("ENCOUNTERCLASS", "").map(_map_type).astype("string")
    out["admit_datetime"] = encounters["START"].astype("string")
    stop = encounters.get("STOP")
    out["discharge_datetime"] = stop.astype("string") if stop is not None else pd.Series([pd.NA] * len(out))
    out["department"] = pd.Series([pd.NA] * len(out), dtype="string")

    return add_missing_schema_columns(out, table_name="canonical_encounter", schema=schema)


def _convert_lab_result(observations, lab_code_map: dict[str, str], *, schema: dict):
    import pandas as pd

    df = observations.copy()

    # Stable sort prior to ID assignment.
    sort_cols = ["PATIENT", "ENCOUNTER", "DATE", "CODE", "DESCRIPTION", "VALUE", "UNITS"]
    for col in sort_cols:
        if col not in df.columns:
            df[col] = pd.NA
    df = df.sort_values(by=sort_cols, kind="mergesort").reset_index(drop=True)

    out = pd.DataFrame()
    out["lab_result_id"] = make_sequential_ids("LABR", len(df))
    out["patient_id"] = df["PATIENT"].astype(str)
    out["encounter_id"] = df["ENCOUNTER"].astype(str)
    out["test_code"] = df["CODE"].astype(str).map(lab_code_map).astype("string")
    out["test_name"] = df["DESCRIPTION"].astype("string")
    out["result_datetime"] = df["DATE"].astype("string")
    out["result_value"] = pd.to_numeric(df["VALUE"], errors="coerce")
    out["result_value_raw"] = df["VALUE"].astype("string")
    units = df.get("UNITS")
    out["result_unit"] = units.astype("string") if units is not None else pd.Series([pd.NA] * len(out))

    return add_missing_schema_columns(out, table_name="canonical_lab_result", schema=schema)


def _convert_med_order(medications, med_code_map: dict[str, str], *, schema: dict):
    import pandas as pd

    df = medications.copy()
    sort_cols = ["PATIENT", "ENCOUNTER", "START", "CODE", "DESCRIPTION", "STOP", "REASONCODE", "REASONDESCRIPTION"]
    for col in sort_cols:
        if col not in df.columns:
            df[col] = pd.NA
    df = df.sort_values(by=sort_cols, kind="mergesort").reset_index(drop=True)

    out = pd.DataFrame()
    out["med_order_id"] = make_sequential_ids("MEDO", len(df))
    out["patient_id"] = df["PATIENT"].astype(str)
    out["encounter_id"] = df["ENCOUNTER"].astype(str)
    out["drug_code"] = df["CODE"].astype(str).map(med_code_map).astype("string")
    out["drug_name"] = df["DESCRIPTION"].astype("string")
    out["start_datetime"] = df["START"].astype("string")
    stop = df.get("STOP")
    out["stop_datetime"] = stop.astype("string") if stop is not None else pd.Series([pd.NA] * len(out))
    indication = df.get("REASONDESCRIPTION")
    out["indication"] = (
        indication.astype("string") if indication is not None else pd.Series([pd.NA] * len(out), dtype="string")
    )

    return add_missing_schema_columns(out, table_name="canonical_med_order", schema=schema)


def _make_local_code_map(series, *, prefix: str) -> dict[str, str]:
    values = []
    if series is not None:
        values = [str(v) for v in series.dropna().unique().tolist() if str(v).strip() != ""]
    unique = sorted(set(values))
    return {code: f"{prefix}-{i:06d}" for i, code in enumerate(unique, start=1)}

