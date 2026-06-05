from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.fabricator.enrichment import enrich_dataset, enrich_med_orders, load_enrichment_rules
from src.fabricator.synthea_converter import CodeMaps, convert_synthea_csv_dir

RULES = load_enrichment_rules(Path("configs/generator/enrichment_rules.yaml"))


def _make_med_row(rxnorm_code: str) -> pd.DataFrame:
    """Create a single-row med order DataFrame for enrichment testing."""
    return pd.DataFrame(
        {
            "med_order_id": ["MEDO-000001"],
            "patient_id": ["p1"],
            "encounter_id": ["e1"],
            "drug_code": ["MED-000001"],
            "drug_name": ["Test Drug"],
            "start_datetime": ["2024-01-01T08:00:00Z"],
            "stop_datetime": ["2024-01-15T08:00:00Z"],
        }
    )


def _enrich_single_med(rxnorm_code: str) -> pd.Series:
    """Enrich a single med order row and return the enriched row."""
    df = _make_med_row(rxnorm_code)
    code_maps = CodeMaps(
        lab_original_to_local={},
        med_original_to_local={rxnorm_code: "MED-000001"},
    )
    enriched = enrich_med_orders(df, rules=RULES, code_maps=code_maps, rng=np.random.default_rng(1))
    return enriched.iloc[0]


def test_med_enrichment_fields_populated(synthea_fixture_dir: Path, canonical_schema: dict) -> None:
    csv_dir = synthea_fixture_dir / "csv"
    ds = convert_synthea_csv_dir(csv_dir, schema=canonical_schema, strict=True)
    rules = load_enrichment_rules(Path("configs/generator/enrichment_rules.yaml"))
    enriched = enrich_dataset(ds.tables, ds.code_maps, rules=rules, schema=canonical_schema, seed=42)

    meds = enriched["canonical_med_order"]
    for col in ["route", "frequency", "form", "dose_value", "dose_unit", "order_datetime", "order_status", "days_supply"]:
        assert meds[col].isna().sum() == 0

    start_dt = pd.to_datetime(meds["start_datetime"], errors="coerce", utc=True)
    order_dt = pd.to_datetime(meds["order_datetime"], errors="coerce", utc=True)
    mask = ~start_dt.isna() & ~order_dt.isna()
    assert (order_dt[mask] <= start_dt[mask]).all()

    albuterol = meds[meds["drug_name"].str.contains("albuterol", case=False, na=False)]
    if not albuterol.empty:
        assert albuterol["prn_flag"].astype(bool).all()


# --- 5a: Parameterized test for all 21 RxNorm codes ---

ALL_RXNORM_CODES = [
    # (rxnorm_code, expected_generic_name, expected_route, expected_form, expected_dose_unit)
    # Existing oral antihypertensives
    ("310798", "hydrochlorothiazide", "oral", "tablet", "mg"),
    ("308136", "amlodipine", "oral", "tablet", "mg"),
    ("314076", "lisinopril", "oral", "tablet", "mg"),
    # Existing inhalers
    ("351109", "budesonide", "inhalation", "suspension", "mg"),
    ("351137", "albuterol", "inhalation", "solution", "mg"),
    # IV Injectables
    ("313002", "sodium chloride 0.9%", "intravenous", "solution", "mL"),
    ("1740467", "ondansetron", "intravenous", "injection", "mg"),
    ("1732136", "morphine sulfate", "intravenous", "injection", "mg"),
    ("1659149", "piperacillin/tazobactam", "intravenous", "injection", "mg"),
    ("1656318", "cefotaxime", "intravenous", "injection", "mg"),
    ("1659263", "heparin", "subcutaneous", "injection", "UNT"),
    ("1719286", "furosemide", "intravenous", "injection", "mg"),
    # Oral medications
    ("198014", "naproxen", "oral", "tablet", "mg"),
    ("197541", "colchicine", "oral", "tablet", "mg"),
    ("197319", "allopurinol", "oral", "tablet", "mg"),
    ("966222", "levothyroxine", "oral", "tablet", "mg"),
    ("308971", "carbamazepine", "oral", "suspension", "mg"),
    ("197591", "diazepam", "oral", "tablet", "mg"),
    ("204892", "clonazepam", "oral", "tablet", "mg"),
    # New inhalers
    ("896209", "fluticasone/salmeterol", "inhalation", "dry powder inhaler", "mg"),
    ("245314", "albuterol", "inhalation", "solution", "mg"),
    # New oral medications
    ("313988", "furosemide", "oral", "tablet", "mg"),
    ("860975", "metformin", "oral", "tablet", "mg"),
    ("310325", "ferrous sulfate", "oral", "tablet", "mg"),
    # Albuterol inhaler variants
    ("630208", "albuterol", "inhalation", "solution", "mg"),
    ("745752", "albuterol", "inhalation", "inhaler", "mg"),
    ("859088", "albuterol", "inhalation", "inhaler", "mg"),
    # ICS MDI inhalers
    ("895996", "fluticasone", "inhalation", "inhaler", "mg"),
    ("896001", "fluticasone", "inhalation", "inhaler", "mg"),
    ("1998774", "beclomethasone", "inhalation", "inhaler", "mg"),
    # Injectable supplement
    ("2001499", "cyanocobalamin", "intramuscular", "injection", "mg"),
]


@pytest.mark.parametrize(
    "rxnorm_code,expected_generic_name,expected_route,expected_form,expected_dose_unit",
    ALL_RXNORM_CODES,
)
def test_med_enrichment_by_rxnorm_code(
    rxnorm_code: str,
    expected_generic_name: str,
    expected_route: str,
    expected_form: str,
    expected_dose_unit: str,
) -> None:
    row = _enrich_single_med(rxnorm_code)
    assert row["generic_name"] == expected_generic_name
    assert row["route"] == expected_route
    assert row["form"] == expected_form
    assert row["dose_unit"] == expected_dose_unit


# --- 5b: IV meds route test (excluding heparin which is subcutaneous) ---

IV_CODES = ["313002", "1740467", "1732136", "1659149", "1656318", "1719286"]


@pytest.mark.parametrize("rxnorm_code", IV_CODES)
def test_iv_meds_route(rxnorm_code: str) -> None:
    row = _enrich_single_med(rxnorm_code)
    assert row["route"] == "intravenous"


# --- 5c: PRN morphine ---

def test_prn_morphine() -> None:
    row = _enrich_single_med("1732136")
    assert row["prn_flag"] is True or row["prn_flag"] == True  # noqa: E712


# --- 5d: Heparin UNT dose_unit ---

def test_heparin_unt_dose_unit() -> None:
    row = _enrich_single_med("1659263")
    assert row["dose_unit"] == "UNT"


# --- 5e: PRN albuterol variants ---

@pytest.mark.parametrize("rxnorm_code", ["630208", "745752", "859088"])
def test_prn_albuterol_variants(rxnorm_code: str) -> None:
    row = _enrich_single_med(rxnorm_code)
    assert row["prn_flag"] is True or row["prn_flag"] == True  # noqa: E712
