from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.eval.axes.drug_exposure.dose_quantity import build_drug_dose_quantity_axis
from src.eval.axes.drug_exposure.route import build_drug_route_axis
from src.eval.registry import resolve as resolve_spec
from src.eval.runner import score_with_spec
from src.eval.scoring_exceptions import load_scoring_exceptions

_DRUG_EXPOSURE_SPEC = resolve_spec("drug_exposure")


def score_drug_exposure(
    agent_df,
    truth_df,
    canonical_med_order_df,
    person_truth_df,
    visit_truth_df,
    *,
    target_schema_path=None,
    exceptions_path=None,
):
    return score_with_spec(
        _DRUG_EXPOSURE_SPEC,
        agent_df=agent_df,
        truth_df=truth_df,
        canonical_df=canonical_med_order_df,
        fk_reference_dfs={
            "person_id": person_truth_df,
            "visit_occurrence_id": visit_truth_df,
        },
        target_schema_path=target_schema_path,
        exceptions_path=exceptions_path,
    )


def _truth_row(**overrides) -> dict[str, str]:
    row = {
        "drug_exposure_id": "1",
        "person_id": "1",
        "drug_concept_id": "0",
        "drug_exposure_start_date": "2023-01-15",
        "drug_exposure_start_datetime": "2023-01-15T10:00:00Z",
        "drug_exposure_end_date": "2023-02-14",
        "drug_exposure_end_datetime": "",
        "drug_type_concept_id": "32838",
        "quantity": "30.0",
        "days_supply": "30",
        "refills": "2",
        "sig": "10.0 mg QD",
        "route_source_value": "oral",
        "drug_source_value": "Lisinopril 10mg Tab",
        "visit_occurrence_id": "1",
    }
    row.update(overrides)
    return row


def _canonical_row(**overrides) -> dict[str, str]:
    row = {
        "med_order_id": "MEDO-000001",
        "patient_id": "PAT-000001",
        "encounter_id": "ENC-000001",
        "start_datetime": "2023-01-15T10:00:00Z",
        "stop_datetime": "",
        "days_supply": "30",
        "quantity": "30.0",
        "refills": "2",
        "dose_value": "10.0",
        "dose_unit": "mg",
        "frequency": "QD",
        "route": "oral",
        "drug_name": "Lisinopril 10mg Tab",
    }
    row.update(overrides)
    return row


def _reference_df(column: str, values: list[str]) -> pd.DataFrame:
    return pd.DataFrame([{column: value} for value in values])


def test_load_scoring_exceptions_rejects_unknown_rule(tmp_path: Path) -> None:
    config_path = tmp_path / "bad_scoring_exceptions.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "exceptions": [
                    {
                        "table": "drug_exposure",
                        "field": "drug_exposure_end_date",
                        "rule_id": "unknown_rule",
                        "enabled": True,
                        "rationale": "bad",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unsupported scoring exception rule_id"):
        load_scoring_exceptions(config_path)


def test_score_drug_exposure_applies_start_date_exception() -> None:
    truth_df = pd.DataFrame([_truth_row()])
    agent_df = pd.DataFrame([_truth_row(drug_exposure_end_date="2023-01-15")])
    canonical_df = pd.DataFrame([_canonical_row()])
    person_df = _reference_df("person_id", ["1"])
    visit_df = _reference_df("visit_occurrence_id", ["1"])

    result = score_drug_exposure(agent_df, truth_df, canonical_df, person_df, visit_df)

    metrics = result["metrics"]
    field_metrics = metrics["fields"]["drug_exposure_end_date"]

    assert metrics["row_count_expected"] == 1
    assert metrics["row_count_actual"] == 1
    assert metrics["missing_pk_count"] == 0
    assert metrics["unexpected_pk_count"] == 0
    assert field_metrics["eligible_rows"] == 1
    assert field_metrics["exact_matches"] == 0
    assert field_metrics["exception_matches"] == 1
    assert field_metrics["mismatches"] == 0
    assert field_metrics["accepted_match_rate"] == 1.0
    assert field_metrics["exact_match_rate"] == 0.0
    assert metrics["accepted_match_rate"] == 1.0
    assert metrics["exact_match_rate"] == pytest.approx(12 / 13)

    applied = result["exceptions_applied"]
    assert len(applied) == 1
    assert applied.loc[0, "rule_id"] == "drug_exposure_end_date_from_start_date_when_stop_missing"
    assert applied.loc[0, "accepted_value"] == "2023-01-15"

    diffs = result["field_diffs"]
    diff_row = diffs.loc[diffs["field"] == "drug_exposure_end_date"].iloc[0]
    assert diff_row["outcome"] == "exception_match"
    assert diff_row["exception_rule_id"] == "drug_exposure_end_date_from_start_date_when_stop_missing"


def test_score_drug_exposure_emits_row_level_metrics_for_missing_and_unexpected_rows() -> None:
    truth_df = pd.DataFrame(
        [
            _truth_row(drug_exposure_id="1"),
            _truth_row(drug_exposure_id="2", visit_occurrence_id="2"),
        ]
    )
    agent_df = pd.DataFrame(
        [
            _truth_row(drug_exposure_id="1"),
            _truth_row(drug_exposure_id="3", visit_occurrence_id="3"),
        ]
    )
    canonical_df = pd.DataFrame(
        [
            _canonical_row(med_order_id="MEDO-000001"),
            _canonical_row(med_order_id="MEDO-000002", encounter_id="ENC-000002"),
        ]
    )
    person_df = _reference_df("person_id", ["1"])
    visit_df = _reference_df("visit_occurrence_id", ["1", "2"])

    result = score_drug_exposure(agent_df, truth_df, canonical_df, person_df, visit_df)

    metrics = result["metrics"]
    assert metrics["missing_pk_count"] == 1
    assert metrics["unexpected_pk_count"] == 1
    assert metrics["fk_invalid_counts"]["visit_occurrence_id"] == 1

    diffs = result["field_diffs"]
    outcomes = diffs["outcome"].value_counts().to_dict()
    assert outcomes["missing_truth_row"] == 1
    assert outcomes["unexpected_row"] == 1
    assert set(diffs.loc[diffs["outcome"] == "missing_truth_row", "field"]) == {"drug_exposure_id"}
    assert set(diffs.loc[diffs["outcome"] == "unexpected_row", "field"]) == {"drug_exposure_id"}


def test_metrics_json_shape_is_serializable() -> None:
    truth_df = pd.DataFrame([_truth_row()])
    canonical_df = pd.DataFrame([_canonical_row()])
    person_df = _reference_df("person_id", ["1"])
    visit_df = _reference_df("visit_occurrence_id", ["1"])

    result = score_drug_exposure(truth_df.copy(), truth_df, canonical_df, person_df, visit_df)

    payload = json.dumps(result["metrics"])
    assert '"target_table": "drug_exposure"' in payload
    assert '"fields"' in payload
    assert result["metrics"]["fields"]["drug_source_value"]["status"] == "review_only"


def test_invalid_non_null_values_do_not_score_as_null_matches() -> None:
    truth_df = pd.DataFrame([_truth_row(drug_exposure_end_datetime="")])
    agent_df = pd.DataFrame([_truth_row(person_id="abc", drug_exposure_end_datetime="not-a-date")])
    canonical_df = pd.DataFrame([_canonical_row()])
    person_df = _reference_df("person_id", ["1"])
    visit_df = _reference_df("visit_occurrence_id", ["1"])

    result = score_drug_exposure(agent_df, truth_df, canonical_df, person_df, visit_df)

    assert result["metrics"]["fk_invalid_counts"]["person_id"] == 1
    assert result["metrics"]["fields"]["person_id"]["mismatches"] == 1
    assert result["metrics"]["fields"]["drug_exposure_end_datetime"]["mismatches"] == 1


def test_drug_dose_quantity_axis_accepts_frequency_alias_sig_equivalence() -> None:
    truth_df = pd.DataFrame([_truth_row(quantity="60.0", days_supply="30", sig="2.0 mg BID")])
    agent_df = pd.DataFrame([_truth_row(quantity="60.0", days_supply="30", sig="2.0 mg twice daily")])

    result = build_drug_dose_quantity_axis(agent_df=agent_df, truth_df=truth_df)

    axis = result["axis"]
    diffs = result["diffs"]

    assert axis["semantic_equivalent_rows"] == 1
    assert axis["accepted_row_match_rate"] == 1.0
    assert axis["fields"]["sig"]["semantic_equivalent_matches"] == 1
    assert axis["fields"]["quantity"]["exact_matches"] == 1
    assert set(diffs["outcome"]) == {"semantic_equivalent"}


def test_drug_dose_quantity_axis_reports_parse_failures_without_semantic_rescue() -> None:
    truth_df = pd.DataFrame([_truth_row(sig="10.0 mg QD")])
    agent_df = pd.DataFrame([_truth_row(sig="take as directed")])

    result = build_drug_dose_quantity_axis(agent_df=agent_df, truth_df=truth_df)

    axis = result["axis"]
    diffs = result["diffs"]

    assert axis["mismatched_rows"] == 1
    assert axis["parse_failure_rows"] == 1
    assert axis["fields"]["sig"]["mismatches"] == 1
    assert "failed the benchmark parser" in diffs.loc[diffs["field"] == "sig", "note"].iloc[0]


def test_drug_route_axis_accepts_reviewed_alias_equivalence() -> None:
    truth_df = pd.DataFrame([_truth_row(route_source_value="oral")])
    agent_df = pd.DataFrame([_truth_row(route_source_value="by mouth")])

    result = build_drug_route_axis(agent_df=agent_df, truth_df=truth_df)

    axis = result["axis"]
    diffs = result["diffs"]

    assert axis["semantic_equivalent_rows"] == 1
    assert axis["accepted_row_match_rate"] == 1.0
    assert axis["fields"]["route_source_value"]["semantic_equivalent_matches"] == 1
    assert diffs.loc[0, "outcome"] == "semantic_equivalent"
