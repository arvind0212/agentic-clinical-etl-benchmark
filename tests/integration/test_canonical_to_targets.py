from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.export.omop_exporter import export_omop
from src.export.pcornet_exporter import export_pcornet
from src.fabricator.enrichment import enrich_dataset, load_enrichment_rules
from src.fabricator.synthea_converter import convert_synthea_csv_dir
from src.ground_truth.term_map import build_term_map

import yaml


def _load_target_config() -> dict:
    path = Path("configs/generator/target_schemas.yaml")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_full_pipeline_omop_and_pcornet(synthea_fixture_dir: Path, canonical_schema: dict) -> None:
    """Full pipeline: fixtures -> canonical -> enrich -> export OMOP + PCORnet."""
    csv_dir = synthea_fixture_dir / "csv"
    ds = convert_synthea_csv_dir(csv_dir, schema=canonical_schema, strict=True)

    rules = load_enrichment_rules(Path("configs/generator/enrichment_rules.yaml"))
    enriched = enrich_dataset(ds.tables, ds.code_maps, rules=rules, schema=canonical_schema, seed=42)

    term_map = build_term_map(enriched, ds.code_maps)
    config = _load_target_config()

    # OMOP export
    omop = export_omop(enriched, config["omop"])

    assert set(omop.keys()) == {"person", "visit_occurrence", "measurement", "drug_exposure"}
    for name, df in omop.items():
        assert len(df) > 0, f"OMOP {name} is empty"

    # Row count assertions (from progress.md enriched dataset stats)
    assert len(omop["person"]) == 20
    assert len(omop["measurement"]) == 34
    assert len(omop["drug_exposure"]) == 77

    # OMOP required fields must not be null
    _assert_no_nulls(omop["person"], ["person_id", "gender_concept_id", "year_of_birth", "race_concept_id", "ethnicity_concept_id"])
    _assert_no_nulls(omop["visit_occurrence"], ["visit_occurrence_id", "person_id", "visit_concept_id", "visit_start_date", "visit_end_date", "visit_type_concept_id"])
    _assert_no_nulls(omop["measurement"], ["measurement_id", "person_id", "measurement_concept_id", "measurement_date", "measurement_type_concept_id"])
    _assert_no_nulls(omop["drug_exposure"], ["drug_exposure_id", "person_id", "drug_concept_id", "drug_exposure_start_date", "drug_exposure_end_date", "drug_type_concept_id"])

    # PCORnet export
    pcornet = export_pcornet(enriched, term_map, config["pcornet"])

    assert set(pcornet.keys()) == {"demographic", "encounter", "lab_result_cm", "prescribing", "med_admin"}
    for name, df in pcornet.items():
        assert len(df) > 0, f"PCORnet {name} is empty"

    # PCORnet IDs must be present
    _assert_no_nulls(pcornet["demographic"], ["PATID"])
    _assert_no_nulls(pcornet["encounter"], ["ENCOUNTERID", "PATID"])
    _assert_no_nulls(pcornet["lab_result_cm"], ["LAB_RESULT_CM_ID", "PATID"])
    _assert_no_nulls(pcornet["prescribing"], ["PRESCRIBINGID", "PATID"])
    _assert_no_nulls(pcornet["med_admin"], ["MEDADMINID", "PATID"])

    # PCORnet row counts match canonical
    assert len(pcornet["demographic"]) == 20
    assert len(pcornet["lab_result_cm"]) == 34
    assert len(pcornet["prescribing"]) == 77

    # LAB_LOINC should be populated (standard code, not empty)
    loinc_vals = pcornet["lab_result_cm"]["LAB_LOINC"]
    assert all(v != "" for v in loinc_vals), "LAB_LOINC should have standard codes"

    # RXNORM_CUI should be populated
    rxnorm_vals = pcornet["prescribing"]["RXNORM_CUI"]
    assert all(v != "" for v in rxnorm_vals), "RXNORM_CUI should have standard codes"


def _assert_no_nulls(df: pd.DataFrame, columns: list[str]) -> None:
    for col in columns:
        assert col in df.columns, f"Missing column: {col}"
        nulls = df[col].isna().sum()
        assert nulls == 0, f"{col} has {nulls} null values"
