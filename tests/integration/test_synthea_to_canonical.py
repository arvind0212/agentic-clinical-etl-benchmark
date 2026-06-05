from __future__ import annotations

from src.fabricator.synthea_converter import convert_synthea_csv_dir
from src.utils.referential_integrity import validate_referential_integrity
from src.utils.schema_validator import validate_dataset


def test_fixtures_convert_and_validate(synthea_fixture_dir, canonical_schema: dict) -> None:
    csv_dir = synthea_fixture_dir / "csv"
    ds = convert_synthea_csv_dir(csv_dir, schema=canonical_schema, strict=True)

    schema_violations = validate_dataset(ds.tables, schema=canonical_schema)
    assert schema_violations == []

    integrity_violations = validate_referential_integrity(ds.tables, schema=canonical_schema)
    assert integrity_violations == []

    assert ds.report["dropped_rows"]["lab_result"] == 0
    assert ds.report["dropped_rows"]["med_order"] == 0

