from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from src.fabricator.synthea_converter import convert_synthea_csv_dir


def _count_lab_rows(csv_dir: Path) -> int:
    with (csv_dir / "observations.csv").open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return sum(1 for row in reader if (row.get("CATEGORY") or "") == "laboratory")


def test_converter_shapes_and_determinism(synthea_fixture_dir: Path, canonical_schema: dict) -> None:
    csv_dir = synthea_fixture_dir / "csv"
    ds1 = convert_synthea_csv_dir(csv_dir, schema=canonical_schema, strict=True)
    ds2 = convert_synthea_csv_dir(csv_dir, schema=canonical_schema, strict=True)

    for table in ["canonical_patient", "canonical_encounter", "canonical_lab_result", "canonical_med_order"]:
        assert table in ds1.tables
        assert list(ds1.tables[table].columns) == list(ds2.tables[table].columns)
        pd.testing.assert_frame_equal(ds1.tables[table], ds2.tables[table], check_dtype=False)


def test_lab_filter_row_count(synthea_fixture_dir: Path, canonical_schema: dict) -> None:
    csv_dir = synthea_fixture_dir / "csv"
    ds = convert_synthea_csv_dir(csv_dir, schema=canonical_schema, strict=True)
    assert len(ds.tables["canonical_lab_result"]) == _count_lab_rows(csv_dir)


def test_encounter_types_allowed(synthea_fixture_dir: Path, canonical_schema: dict) -> None:
    csv_dir = synthea_fixture_dir / "csv"
    ds = convert_synthea_csv_dir(csv_dir, schema=canonical_schema, strict=True)
    allowed = {"inpatient", "outpatient", "emergency", "icu"}
    assert set(ds.tables["canonical_encounter"]["encounter_type"].astype(str).unique()).issubset(allowed)

