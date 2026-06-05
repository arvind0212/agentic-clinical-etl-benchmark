from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.agent.arch_c.validator import validate_output


def _write_measurement_reference(benchmark_dir: Path) -> None:
    pd.DataFrame({"patient_id": ["PAT-1"]}).to_csv(
        benchmark_dir / "canonical_patient.csv",
        index=False,
    )
    pd.DataFrame({"encounter_id": ["ENC-1"], "patient_id": ["PAT-1"]}).to_csv(
        benchmark_dir / "canonical_encounter.csv",
        index=False,
    )


def test_validator_passes_well_formed_measurement_output(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    benchmark_dir = tmp_path / "benchmark"
    (output_dir / "mapping_specs").mkdir(parents=True)
    benchmark_dir.mkdir()
    _write_measurement_reference(benchmark_dir)

    pd.DataFrame(
        [
            {
                "measurement_id": "1",
                "person_id": "1",
                "measurement_concept_id": "2000000000",
                "measurement_date": "2024-01-01",
                "measurement_datetime": "2024-01-01T10:00:00Z",
                "measurement_type_concept_id": "32817",
                "value_as_number": "7.1",
                "unit_source_value": "%",
                "range_low": "",
                "range_high": "",
                "measurement_source_value": "4548-4",
                "value_source_value": "7.1",
                "visit_occurrence_id": "1",
            }
        ]
    ).to_csv(output_dir / "measurement.csv", index=False)
    pd.DataFrame(
        [
            {
                "concept_id": "2000000000",
                "concept_name": "Hemoglobin A1c",
                "domain_id": "Measurement",
                "vocabulary_id": "LOINC",
                "concept_class_id": "Lab Test",
                "concept_code": "4548-4",
            }
        ]
    ).to_csv(output_dir / "concept.csv", index=False)
    (output_dir / "mapping_specs" / "measurement_spec.json").write_text(
        json.dumps(
            {
                "concept_entries": [
                    {
                        "concept_name": "Hemoglobin A1c",
                        "vocabulary_id": "LOINC",
                        "concept_code": "4548-4",
                        "domain_id": "Measurement",
                        "concept_class_id": "Lab Test",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    result = validate_output(
        target_table="measurement",
        output_dir=output_dir,
        benchmark_reference_dir=benchmark_dir,
    )

    assert result["status"] == "ok"
    assert result["findings"] == []


def test_validator_fails_for_missing_concept_reference(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    benchmark_dir = tmp_path / "benchmark"
    (output_dir / "mapping_specs").mkdir(parents=True)
    benchmark_dir.mkdir()
    _write_measurement_reference(benchmark_dir)

    pd.DataFrame(
        [
            {
                "measurement_id": "1",
                "person_id": "1",
                "measurement_concept_id": "2000000005",
                "measurement_date": "2024-01-01",
                "measurement_datetime": "2024-01-01T10:00:00Z",
                "measurement_type_concept_id": "32817",
                "value_as_number": "7.1",
                "unit_source_value": "%",
                "range_low": "",
                "range_high": "",
                "measurement_source_value": "4548-4",
                "value_source_value": "7.1",
                "visit_occurrence_id": "1",
            }
        ]
    ).to_csv(output_dir / "measurement.csv", index=False)
    pd.DataFrame(
        [
            {
                "concept_id": "2000000000",
                "concept_name": "Hemoglobin A1c",
                "domain_id": "Measurement",
                "vocabulary_id": "LOINC",
                "concept_class_id": "Lab Test",
                "concept_code": "4548-4",
            }
        ]
    ).to_csv(output_dir / "concept.csv", index=False)
    (output_dir / "mapping_specs" / "measurement_spec.json").write_text(
        json.dumps({"concept_entries": []}),
        encoding="utf-8",
    )

    result = validate_output(
        target_table="measurement",
        output_dir=output_dir,
        benchmark_reference_dir=benchmark_dir,
    )

    assert result["status"] == "error"
    assert any(
        finding["rule"] == "missing_local_concept_reference"
        for finding in result["findings"]
    )
