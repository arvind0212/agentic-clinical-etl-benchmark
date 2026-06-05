from __future__ import annotations

from pathlib import Path

import pytest

from src.fabricator.enrichment import enrich_dataset, load_enrichment_rules
from src.fabricator.synthea_converter import convert_synthea_csv_dir
from src.utils.referential_integrity import validate_referential_integrity
from src.utils.schema_validator import validate_dataset

EXPANDED_DIR = Path("tests/fixtures/synthea-expanded")


def test_fixtures_convert_enrich_and_validate(synthea_fixture_dir: Path, canonical_schema: dict) -> None:
    csv_dir = synthea_fixture_dir / "csv"
    ds = convert_synthea_csv_dir(csv_dir, schema=canonical_schema, strict=True)

    rules = load_enrichment_rules(Path("configs/generator/enrichment_rules.yaml"))
    enriched = enrich_dataset(ds.tables, ds.code_maps, rules=rules, schema=canonical_schema, seed=42)

    schema_violations = validate_dataset(enriched, schema=canonical_schema)
    assert schema_violations == []

    integrity_violations = validate_referential_integrity(enriched, schema=canonical_schema)
    assert integrity_violations == []

    assert "canonical_med_admin" in enriched
    assert len(enriched["canonical_med_admin"]) > 0


@pytest.mark.skipif(
    not (EXPANDED_DIR / "csv").exists(),
    reason="Expanded Synthea fixtures not generated locally",
)
def test_expanded_fixtures_convert_enrich_and_validate(canonical_schema: dict) -> None:
    csv_dir = EXPANDED_DIR / "csv"
    ds = convert_synthea_csv_dir(csv_dir, schema=canonical_schema, strict=True)

    rules = load_enrichment_rules(Path("configs/generator/enrichment_rules.yaml"))
    enriched = enrich_dataset(ds.tables, ds.code_maps, rules=rules, schema=canonical_schema, seed=42)

    schema_violations = validate_dataset(enriched, schema=canonical_schema)
    assert schema_violations == []

    integrity_violations = validate_referential_integrity(enriched, schema=canonical_schema)
    assert integrity_violations == []

    assert "canonical_med_admin" in enriched
    assert len(enriched["canonical_med_admin"]) > 0

    labs = enriched["canonical_lab_result"]
    meds = enriched["canonical_med_order"]
    assert labs["test_code"].nunique() >= 10, f"Expected >= 10 unique lab codes, got {labs['test_code'].nunique()}"
    assert meds["drug_code"].nunique() >= 10, f"Expected >= 10 unique med codes, got {meds['drug_code'].nunique()}"
