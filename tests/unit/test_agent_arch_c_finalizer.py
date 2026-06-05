from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.agent.arch_c.finalizer import (
    SemanticFinalizationError,
    build_table_contract,
    finalize_semantic_output,
)
from src.agent.runner import TABLE_PAIRS, _load_target_schema


def test_table_contract_marks_drug_exposure_surrogates_as_harness_owned() -> None:
    schema = _load_target_schema(None, "drug_exposure")

    contract = build_table_contract(target_table="drug_exposure", target_schema=schema)

    assert contract["source_row_key"] == "med_order_id"
    assert contract["source_patient_key"] == "patient_id"
    assert contract["source_encounter_key"] == "encounter_id"
    assert set(contract["auto_fields"]) >= {
        "drug_exposure_id",
        "person_id",
        "visit_occurrence_id",
        "drug_type_concept_id",
        "drug_concept_id",
    }
    assert {
        "drug_exposure_start_date",
        "drug_exposure_start_datetime",
        "drug_exposure_end_date",
        "drug_exposure_end_datetime",
        "quantity",
        "days_supply",
        "refills",
        "sig",
        "route_source_value",
        "drug_source_value",
    }.issubset(set(contract["semantic_fields"]))


def test_table_contract_source_keys_are_unique_for_all_configured_targets() -> None:
    for pair in TABLE_PAIRS:
        table = pair["target_table"]
        contract = build_table_contract(
            target_table=table,
            target_schema=_load_target_schema(None, table),
        )

        assert len(contract["required_source_keys"]) == len(set(contract["required_source_keys"]))
        assert contract["source_row_key"] in contract["required_source_keys"]
        assert set(contract["auto_fields"]).isdisjoint(set(contract["semantic_fields"]))


def test_finalize_semantic_output_overwrites_agent_surrogates(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    semantic_dir = output_dir / "semantic"
    spec_dir = output_dir / "mapping_specs"
    benchmark_dir = tmp_path / "benchmark"
    semantic_dir.mkdir(parents=True)
    spec_dir.mkdir(parents=True)
    benchmark_dir.mkdir()

    pd.DataFrame({"patient_id": ["PAT-1", "PAT-2"]}).to_csv(
        benchmark_dir / "canonical_patient.csv",
        index=False,
    )
    pd.DataFrame(
        {"encounter_id": ["ENC-1", "ENC-2"], "patient_id": ["PAT-1", "PAT-2"]}
    ).to_csv(benchmark_dir / "canonical_encounter.csv", index=False)
    pd.DataFrame(
        [
            {
                "med_order_id": "MEDO-20",
                "patient_id": "PAT-2",
                "encounter_id": "ENC-2",
                "drug_exposure_id": "999",
                "person_id": "999",
                "visit_occurrence_id": "999",
                "drug_type_concept_id": "999",
                "drug_concept_id": "999",
                "drug_exposure_start_date": "2024-02-01",
                "drug_exposure_start_datetime": "2024-02-01T08:00:00Z",
                "drug_exposure_end_date": "2024-02-07",
                "drug_exposure_end_datetime": "",
                "quantity": "14",
                "days_supply": "7",
                "refills": "0",
                "sig": "Take 1 tablet twice daily",
                "route_source_value": "oral",
                "drug_source_value": "860975",
            },
            {
                "med_order_id": "MEDO-10",
                "patient_id": "PAT-1",
                "encounter_id": "ENC-1",
                "drug_exposure_id": "999",
                "person_id": "999",
                "visit_occurrence_id": "999",
                "drug_type_concept_id": "999",
                "drug_concept_id": "999",
                "drug_exposure_start_date": "2024-01-01",
                "drug_exposure_start_datetime": "2024-01-01T08:00:00Z",
                "drug_exposure_end_date": "2024-01-07",
                "drug_exposure_end_datetime": "",
                "quantity": "14",
                "days_supply": "7",
                "refills": "0",
                "sig": "Take 1 tablet twice daily",
                "route_source_value": "oral",
                "drug_source_value": "860975",
            },
        ]
    ).to_csv(semantic_dir / "drug_exposure.csv", index=False)
    (spec_dir / "drug_exposure_spec.json").write_text(
        json.dumps(
            {
                "execution_source": "output/transform_script.py",
                "concept_entries": [
                    {
                        "concept_name": "Metformin 500 MG Oral Tablet",
                        "vocabulary_id": "RxNorm",
                        "concept_code": "860975",
                        "domain_id": "Drug",
                        "concept_class_id": "Clinical Drug",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    result = finalize_semantic_output(
        target_table="drug_exposure",
        output_dir=output_dir,
        benchmark_reference_dir=benchmark_dir,
        concept_id_offset=2_000_000_100,
    )

    target_df = pd.read_csv(output_dir / "drug_exposure.csv", dtype=str, keep_default_na=False)
    assert result["target_rows"] == 2
    assert target_df["drug_exposure_id"].tolist() == ["2", "1"]
    assert target_df["person_id"].tolist() == ["2", "1"]
    assert target_df["visit_occurrence_id"].tolist() == ["2", "1"]
    assert target_df["drug_type_concept_id"].tolist() == ["32838", "32838"]
    assert target_df["drug_concept_id"].tolist() == ["2000000100", "2000000100"]
    assert target_df["sig"].tolist() == [
        "Take 1 tablet twice daily",
        "Take 1 tablet twice daily",
    ]
    concept_df = pd.read_csv(output_dir / "concept.csv", dtype=str, keep_default_na=False)
    assert concept_df.loc[0, "concept_id"] == "2000000100"


def test_finalize_semantic_output_requires_source_keys(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    semantic_dir = output_dir / "semantic"
    spec_dir = output_dir / "mapping_specs"
    semantic_dir.mkdir(parents=True)
    spec_dir.mkdir(parents=True)
    pd.DataFrame([{"measurement_date": "2024-01-01"}]).to_csv(
        semantic_dir / "measurement.csv",
        index=False,
    )
    (spec_dir / "measurement_spec.json").write_text(
        json.dumps({"concept_entries": []}),
        encoding="utf-8",
    )

    try:
        finalize_semantic_output(target_table="measurement", output_dir=output_dir)
    except SemanticFinalizationError as exc:
        assert "missing required source keys" in str(exc)
    else:
        raise AssertionError("Expected missing source keys to fail finalization.")
