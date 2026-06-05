from __future__ import annotations

from pathlib import Path

from src.fabricator.synthea_converter import convert_synthea_csv_dir
from src.ground_truth.term_map import build_term_map


def test_term_map_bijective(synthea_fixture_dir: Path, canonical_schema: dict) -> None:
    csv_dir = synthea_fixture_dir / "csv"
    ds = convert_synthea_csv_dir(csv_dir, schema=canonical_schema, strict=True)
    term_map = build_term_map(ds.tables, ds.code_maps)

    for system in ["LOINC", "RxNorm"]:
        subset = term_map[term_map["standard_system"] == system]
        assert subset["local_code"].is_unique
        assert subset["standard_code"].is_unique

    lab_codes = set(ds.tables["canonical_lab_result"]["test_code"].astype(str).unique())
    med_codes = set(ds.tables["canonical_med_order"]["drug_code"].astype(str).unique())
    mapped = set(term_map["local_code"].astype(str).unique())
    assert lab_codes.issubset(mapped)
    assert med_codes.issubset(mapped)
