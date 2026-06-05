from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.fabricator.enrichment import enrich_dataset, enrich_labs, load_enrichment_rules
from src.fabricator.synthea_converter import CodeMaps, convert_synthea_csv_dir

RULES = load_enrichment_rules(Path("configs/generator/enrichment_rules.yaml"))


def _make_lab_row(loinc_code: str, patient_id: str = "p1") -> pd.DataFrame:
    """Create a single-row lab DataFrame for enrichment testing."""
    return pd.DataFrame(
        {
            "lab_result_id": ["LABR-000001"],
            "patient_id": [patient_id],
            "encounter_id": ["e1"],
            "test_code": ["LAB-000001"],
            "test_name": ["Test"],
            "result_datetime": ["2024-01-01T00:00:00Z"],
            "result_value": [5.0],
            "result_value_raw": pd.array([pd.NA], dtype="string"),
        }
    )


def _enrich_single_lab(loinc_code: str, sex: str = "F") -> pd.Series:
    """Enrich a single lab row and return the enriched row."""
    df = _make_lab_row(loinc_code)
    patients = pd.DataFrame({"patient_id": ["p1"], "sex": [sex]})
    code_maps = CodeMaps(
        lab_original_to_local={loinc_code: "LAB-000001"},
        med_original_to_local={},
    )
    enriched = enrich_labs(df, patients, rules=RULES, code_maps=code_maps, rng=np.random.default_rng(1))
    return enriched.iloc[0]


def test_lab_enrichment_defaults_and_flags(synthea_fixture_dir: Path, canonical_schema: dict) -> None:
    csv_dir = synthea_fixture_dir / "csv"
    ds = convert_synthea_csv_dir(csv_dir, schema=canonical_schema, strict=True)
    rules = load_enrichment_rules(Path("configs/generator/enrichment_rules.yaml"))
    enriched = enrich_dataset(ds.tables, ds.code_maps, rules=rules, schema=canonical_schema, seed=42)

    labs = enriched["canonical_lab_result"]
    assert labs["specimen_type"].isna().sum() == 0

    result_dt = pd.to_datetime(labs["result_datetime"], errors="coerce", utc=True)
    collection_dt = pd.to_datetime(labs["collection_datetime"], errors="coerce", utc=True)
    mask = ~collection_dt.isna() & ~result_dt.isna()
    assert (collection_dt[mask] <= result_dt[mask]).all()

    high_mask = labs["reference_range_high"].notna() & labs["result_value"].notna()
    high_rows = labs[high_mask & (labs["result_value"] > labs["reference_range_high"])]
    if not high_rows.empty:
        assert set(high_rows["abnormal_flag"].dropna().unique()) == {"H"}


def test_lab_text_result_populated() -> None:
    df = pd.DataFrame(
        {
            "lab_result_id": ["LABR-000001"],
            "patient_id": ["p1"],
            "encounter_id": ["e1"],
            "test_code": ["LAB-000001"],
            "test_name": ["Test"],
            "result_datetime": ["2024-01-01T00:00:00Z"],
            "result_value": [np.nan],
            "result_value_raw": ["Positive"],
        }
    )
    patients = pd.DataFrame({"patient_id": ["p1"], "sex": ["F"]})
    code_maps = CodeMaps(lab_original_to_local={"1234-5": "LAB-000001"}, med_original_to_local={})

    enriched = enrich_labs(df, patients, rules=RULES, code_maps=code_maps, rng=np.random.default_rng(1))
    assert enriched.loc[0, "result_text"] == "Positive"


# --- 4a: Parameterized test for all 30 LOINC codes ---

ALL_LOINC_CODES = [
    # (loinc_code, expected_specimen_type, expected_unit)
    # Existing
    ("4548-4", "Blood", "%"),
    # BMP
    ("2339-0", "Blood", "mg/dL"),
    ("6299-2", "Blood", "mg/dL"),
    ("38483-4", "Blood", "mg/dL"),
    ("49765-1", "Blood", "mg/dL"),
    ("2947-0", "Blood", "mmol/L"),
    ("6298-4", "Blood", "mmol/L"),
    ("2069-3", "Blood", "mmol/L"),
    ("20565-8", "Blood", "mmol/L"),
    # CMP additions
    ("1742-6", "Serum or Plasma", "U/L"),
    ("1920-8", "Serum or Plasma", "U/L"),
    ("42719-5", "Blood", "mg/dL"),
    ("1975-2", "Serum or Plasma", "mg/dL"),
    ("1751-7", "Serum or Plasma", "g/dL"),
    ("2885-2", "Serum or Plasma", "g/dL"),
    ("10834-0", "Serum or Plasma", "g/dL"),
    ("6768-6", "Serum or Plasma", "U/L"),
    ("33037-3", "Serum or Plasma", "mmol/L"),
    # CBC
    ("26464-8", "Blood", "10*3/uL"),
    ("26453-1", "Blood", "10*6/uL"),
    ("718-7", "Blood", "g/dL"),
    ("20570-8", "Blood", "%"),
    ("30428-7", "Blood", "fL"),
    ("785-6", "Blood", "pg"),
    ("786-4", "Blood", "g/dL"),
    ("30385-9", "Blood", "%"),
    ("26515-7", "Blood", "10*3/uL"),
    # Thyroid
    ("3016-3", "Serum or Plasma", "mIU/L"),
    ("3024-7", "Serum or Plasma", "ng/dL"),
    # Cardiac
    ("10230-1", None, "%"),
    # Lipid
    ("18262-6", "Serum or Plasma", "mg/dL"),
    ("2093-3", "Serum or Plasma", "mg/dL"),
    ("2571-8", "Serum or Plasma", "mg/dL"),
    ("2085-9", "Serum or Plasma", "mg/dL"),
    # BMP serum variants
    ("17861-6", "Serum or Plasma", "mg/dL"),
    ("2345-7", "Serum or Plasma", "mg/dL"),
    ("3094-0", "Serum or Plasma", "mg/dL"),
    ("2160-0", "Serum or Plasma", "mg/dL"),
    ("2951-2", "Serum or Plasma", "mmol/L"),
    ("2823-3", "Serum or Plasma", "mmol/L"),
    ("2075-0", "Serum or Plasma", "mmol/L"),
    ("2028-9", "Serum or Plasma", "mmol/L"),
    ("33914-3", "Serum or Plasma", "mL/min"),
    # Iron studies and magnesium
    ("19123-9", "Serum or Plasma", "mg/dL"),
    ("2276-4", "Serum or Plasma", "ug/L"),
    ("2498-4", "Serum or Plasma", "ug/dL"),
    ("2500-7", "Serum or Plasma", "ug/dL"),
    ("2502-3", "Serum or Plasma", "%"),
    # CBC automated-count alternate LOINCs
    ("6690-2", "Blood", "10*3/uL"),
    ("789-8", "Blood", "10*6/uL"),
    ("4544-3", "Blood", "%"),
    ("787-2", "Blood", "fL"),
    ("788-0", "Blood", "%"),
    ("777-3", "Blood", "10*3/uL"),
    # CBC morphology
    ("32207-3", "Blood", "fL"),
    ("32623-1", "Blood", "fL"),
    # Cardiac markers
    ("33762-6", "Serum or Plasma", "pg/mL"),
    ("89579-7", "Serum or Plasma", "pg/mL"),
    # NYHA (null specimen)
    ("88020-3", None, "{score}"),
    ("88021-1", None, "{score}"),
]


@pytest.mark.parametrize("loinc_code,expected_specimen,expected_unit", ALL_LOINC_CODES)
def test_lab_enrichment_by_loinc_code(loinc_code: str, expected_specimen: str | None, expected_unit: str) -> None:
    row = _enrich_single_lab(loinc_code)
    if expected_specimen is None:
        assert pd.isna(row["specimen_type"]) or row["specimen_type"] is None
    else:
        assert row["specimen_type"] == expected_specimen
    assert row["result_unit"] == expected_unit


# --- 4b: Sex-specific reference range tests ---

SEX_SPECIFIC_CODES = [
    # (loinc_code, sex, expected_low, expected_high)
    ("38483-4", "M", 0.7, 1.3),
    ("38483-4", "F", 0.6, 1.1),
    ("1742-6", "M", 7, 56),
    ("1742-6", "F", 7, 45),
    ("1920-8", "M", 10, 40),
    ("1920-8", "F", 9, 32),
    ("6768-6", "M", 44, 147),
    ("6768-6", "F", 35, 104),
    ("26453-1", "M", 4.7, 6.1),
    ("26453-1", "F", 4.2, 5.4),
    ("718-7", "M", 13.5, 17.5),
    ("718-7", "F", 12.0, 16.0),
    ("20570-8", "M", 38.3, 48.6),
    ("20570-8", "F", 35.5, 44.9),
    ("2085-9", "M", 40, 60),
    ("2085-9", "F", 50, 60),
    # Creatinine serum
    ("2160-0", "M", 0.7, 1.3),
    ("2160-0", "F", 0.6, 1.1),
    # Ferritin
    ("2276-4", "M", 24, 336),
    ("2276-4", "F", 11, 307),
    # Iron
    ("2498-4", "M", 65, 176),
    ("2498-4", "F", 50, 170),
    # Iron saturation
    ("2502-3", "M", 20, 50),
    ("2502-3", "F", 15, 50),
    # Hematocrit automated
    ("4544-3", "M", 38.3, 48.6),
    ("4544-3", "F", 35.5, 44.9),
    # RBC automated
    ("789-8", "M", 4.7, 6.1),
    ("789-8", "F", 4.2, 5.4),
]


@pytest.mark.parametrize("loinc_code,sex,expected_low,expected_high", SEX_SPECIFIC_CODES)
def test_lab_sex_specific_ranges(loinc_code: str, sex: str, expected_low: float, expected_high: float) -> None:
    row = _enrich_single_lab(loinc_code, sex=sex)
    assert float(row["reference_range_low"]) == pytest.approx(expected_low)
    assert float(row["reference_range_high"]) == pytest.approx(expected_high)


# --- 4c: LVEF specimen_type should remain null ---

def test_lab_lvef_specimen_null() -> None:
    row = _enrich_single_lab("10230-1")
    assert pd.isna(row["specimen_type"]) or row["specimen_type"] is None
