from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.eval.comparators import compare_values
from src.eval.core import write_score_artifacts
from src.eval.registry import resolve as resolve_spec
from src.eval.runner import score_with_spec
from src.eval.scoring_exceptions import ScoringException, load_scoring_exceptions

_MEASUREMENT_SPEC = resolve_spec("measurement")


def score_measurement(
    agent_df,
    truth_df,
    canonical_lab_result_df,
    person_truth_df,
    visit_truth_df,
    *,
    target_schema_path=None,
    exceptions_path=None,
):
    return score_with_spec(
        _MEASUREMENT_SPEC,
        agent_df=agent_df,
        truth_df=truth_df,
        canonical_df=canonical_lab_result_df,
        fk_reference_dfs={
            "person_id": person_truth_df,
            "visit_occurrence_id": visit_truth_df,
        },
        target_schema_path=target_schema_path,
        exceptions_path=exceptions_path,
    )


def test_compare_values_normalizes_datetime() -> None:
    result = compare_values(
        "2023-01-15T10:00:00Z",
        "2023-01-15 11:00:00+01:00",
        "datetime_exact",
    )

    assert result.exact_match is True
    assert result.truth_value == "2023-01-15T10:00:00Z"
    assert result.agent_value == "2023-01-15T10:00:00Z"


def test_compare_values_normalizes_decimal_and_string() -> None:
    decimal_result = compare_values("1.0", "1.000", "decimal_exact_nullable")
    string_result = compare_values("  MG / DL ", "mg   / dl", "string_normalized")

    assert decimal_result.exact_match is True
    assert decimal_result.truth_value == "1"
    assert decimal_result.agent_value == "1"
    assert string_result.exact_match is True
    assert string_result.truth_value == "mg / dl"
    assert string_result.agent_value == "mg / dl"


def test_compare_values_supports_terminology_equivalence() -> None:
    result = compare_values(
        "Hemoglobin A1c",
        "4548-4",
        "terminology_equivalent",
        equivalents={"Hemoglobin A1c", "4548-4", "HbA1c"},
    )

    assert result.exact_match is True


def test_load_scoring_exceptions_filters_table_and_disabled(tmp_path: Path) -> None:
    config_path = tmp_path / "scoring_exceptions.yaml"
    config_path.write_text(
        """
version: 1
exceptions:
  - table: measurement
    field: measurement_datetime
    rule_id: measurement_datetime_from_result_datetime
    enabled: true
    rationale: allow result datetime
  - table: drug_exposure
    field: drug_exposure_end_date
    rule_id: drug_exposure_end_date_from_start_date_when_stop_missing
    enabled: false
    rationale: future rule
""".strip()
        + "\n",
        encoding="utf-8",
    )

    loaded = load_scoring_exceptions(config_path, table="measurement")

    assert loaded == [
        ScoringException(
            table="measurement",
            field="measurement_datetime",
            rule_id="measurement_datetime_from_result_datetime",
            enabled=True,
            rationale="allow result datetime",
        )
    ]


def test_load_scoring_exceptions_rejects_unknown_rule(tmp_path: Path) -> None:
    config_path = tmp_path / "scoring_exceptions.yaml"
    config_path.write_text(
        """
version: 1
exceptions:
  - table: measurement
    field: measurement_datetime
    rule_id: not_a_real_rule
    enabled: true
    rationale: invalid
""".strip()
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unsupported scoring exception rule_id"):
        load_scoring_exceptions(config_path)


def test_score_measurement_applies_result_datetime_exception(tmp_path: Path) -> None:
    agent_df = pd.DataFrame(
        [
            {
                "measurement_id": "1",
                "person_id": "1",
                "measurement_concept_id": "12345",
                "measurement_date": "2023-01-15",
                "measurement_datetime": "2023-01-15T10:30:00Z",
                "measurement_type_concept_id": "32817",
                "value_as_number": "6.500",
                "unit_source_value": "  % ",
                "range_low": "4.0",
                "range_high": "6.0",
                "measurement_source_value": "4548-4",
                "value_source_value": "6.5",
                "visit_occurrence_id": "1",
            }
        ]
    )
    truth_df = pd.DataFrame(
        [
            {
                "measurement_id": "1",
                "person_id": "1",
                "measurement_concept_id": "0",
                "measurement_date": "2023-01-15",
                "measurement_datetime": "2023-01-15T10:00:00Z",
                "measurement_type_concept_id": "32817",
                "value_as_number": "6.5",
                "unit_source_value": "%",
                "range_low": "4.0",
                "range_high": "6.0",
                "measurement_source_value": "Hemoglobin A1c",
                "value_source_value": "6.5",
                "visit_occurrence_id": "1",
            }
        ]
    )
    person_df = pd.DataFrame([{"person_id": "1"}])
    visit_df = pd.DataFrame([{"visit_occurrence_id": "1"}])
    canonical_df = pd.DataFrame(
        [
            {
                "lab_result_id": "LABR-000001",
                "patient_id": "PAT-000001",
                "encounter_id": "ENC-000001",
                "result_datetime": "2023-01-15T10:30:00Z",
                "collection_datetime": "2023-01-15T10:00:00Z",
                "test_code": "LAB-000001",
                "test_name": "Hemoglobin A1c",
            }
        ]
    )
    exceptions = [
        ScoringException(
            table="measurement",
            field="measurement_datetime",
            rule_id="measurement_datetime_from_result_datetime",
            enabled=True,
            rationale="allow result datetime",
        )
    ]

    exceptions_path = tmp_path / "scoring_exceptions.yaml"
    exceptions_path.write_text(
        yaml.safe_dump(
            {
                "exceptions": [
                    {
                        "table": exception.table,
                        "field": exception.field,
                        "rule_id": exception.rule_id,
                        "enabled": exception.enabled,
                        "rationale": exception.rationale,
                    }
                    for exception in exceptions
                ]
            }
        ),
        encoding="utf-8",
    )
    result = score_measurement(
        agent_df,
        truth_df,
        canonical_df,
        person_df,
        visit_df,
        target_schema_path=Path("configs/generator/target_schemas.yaml"),
        exceptions_path=exceptions_path,
    )
    metrics = result["metrics"]
    write_score_artifacts(result, tmp_path / "evaluation")

    assert metrics["fields"]["measurement_datetime"]["exception_matches"] == 1
    assert metrics["fields"]["measurement_datetime"]["accepted_match_rate"] == 1.0
    assert metrics["fields"]["measurement_source_value"]["status"] == "review_only"
    assert metrics["accepted_match_rate"] == 1.0
    assert metrics["exact_match_rate"] < 1.0

    with (tmp_path / "evaluation" / "metrics.json").open("r", encoding="utf-8") as handle:
        persisted = json.load(handle)
    assert persisted["fields"]["measurement_datetime"]["exception_matches"] == 1

    diffs = pd.read_csv(tmp_path / "evaluation" / "field_diffs.csv", keep_default_na=False)
    exception_rows = diffs[
        (diffs["field"] == "measurement_datetime")
        & (diffs["outcome"] == "exception_match")
    ]
    assert len(exception_rows) == 1

    exceptions_applied = pd.read_csv(
        tmp_path / "evaluation" / "exceptions_applied.csv",
        keep_default_na=False,
    )
    assert list(exceptions_applied["rule_id"]) == [
        "measurement_datetime_from_result_datetime"
    ]


def test_score_measurement_records_missing_and_unexpected_rows_once_per_pk() -> None:
    truth_df = pd.DataFrame(
        [
            {
                "measurement_id": "1",
                "person_id": "1",
                "measurement_concept_id": "0",
                "measurement_date": "2023-01-15",
                "measurement_datetime": "2023-01-15T10:00:00Z",
                "measurement_type_concept_id": "32817",
                "value_as_number": "6.5",
                "unit_source_value": "%",
                "range_low": "4.0",
                "range_high": "6.0",
                "measurement_source_value": "Hemoglobin A1c",
                "value_source_value": "6.5",
                "visit_occurrence_id": "1",
            },
            {
                "measurement_id": "2",
                "person_id": "1",
                "measurement_concept_id": "0",
                "measurement_date": "2023-01-16",
                "measurement_datetime": "2023-01-16T10:00:00Z",
                "measurement_type_concept_id": "32817",
                "value_as_number": "6.6",
                "unit_source_value": "%",
                "range_low": "4.0",
                "range_high": "6.0",
                "measurement_source_value": "Hemoglobin A1c",
                "value_source_value": "6.6",
                "visit_occurrence_id": "2",
            },
        ]
    )
    agent_df = pd.DataFrame(
        [
            truth_df.iloc[0].to_dict(),
            {
                **truth_df.iloc[0].to_dict(),
                "measurement_id": "3",
                "visit_occurrence_id": "3",
            },
        ]
    )
    canonical_df = pd.DataFrame(
        [
            {
                "lab_result_id": "LABR-000001",
                "patient_id": "PAT-000001",
                "encounter_id": "ENC-000001",
                "result_datetime": "2023-01-15T10:00:00Z",
                "collection_datetime": "2023-01-15T10:00:00Z",
                "test_code": "LAB-000001",
                "test_name": "Hemoglobin A1c",
            },
            {
                "lab_result_id": "LABR-000002",
                "patient_id": "PAT-000001",
                "encounter_id": "ENC-000002",
                "result_datetime": "2023-01-16T10:00:00Z",
                "collection_datetime": "2023-01-16T10:00:00Z",
                "test_code": "LAB-000001",
                "test_name": "Hemoglobin A1c",
            },
        ]
    )
    person_df = pd.DataFrame([{"person_id": "1"}])
    visit_df = pd.DataFrame([{"visit_occurrence_id": "1"}, {"visit_occurrence_id": "2"}])

    result = score_measurement(
        agent_df,
        truth_df,
        canonical_df,
        person_df,
        visit_df,
    )

    metrics = result["metrics"]
    assert metrics["missing_pk_count"] == 1
    assert metrics["unexpected_pk_count"] == 1
    assert metrics["fk_invalid_counts"]["visit_occurrence_id"] == 1

    diffs = result["field_diffs"]
    outcomes = diffs["outcome"].value_counts().to_dict()
    assert outcomes["missing_truth_row"] == 1
    assert outcomes["unexpected_row"] == 1
    assert set(diffs.loc[diffs["outcome"] == "missing_truth_row", "field"]) == {"measurement_id"}
    assert set(diffs.loc[diffs["outcome"] == "unexpected_row", "field"]) == {"measurement_id"}
