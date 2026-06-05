from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.eval.judge_review import (
    SCHEMA_VERSION,
    JudgeReviewRequest,
    validate_judge_review,
)


def _build_request(tmp_path: Path) -> JudgeReviewRequest:
    agent_output_dir = tmp_path / "agent-output"
    evaluation_dir = agent_output_dir / "evaluation" / "measurement"
    metrics_path = evaluation_dir / "metrics.json"
    field_diffs_path = evaluation_dir / "field_diffs.csv"
    exceptions_path = evaluation_dir / "exceptions_applied.csv"
    run_metadata_path = agent_output_dir / "run_metadata.json"
    agent_table_path = agent_output_dir / "measurement.csv"
    source_path = tmp_path / "source.csv"
    mapping_spec_path = agent_output_dir / "mapping_specs" / "measurement_spec.json"

    return JudgeReviewRequest(
        system_prompt="system",
        user_prompt="user",
        benchmark_run_id="benchmark-1",
        target_table="measurement",
        agent_output_dir=agent_output_dir,
        evaluation_dir=evaluation_dir,
        run_metadata={
            "run_id": "agent-run-1",
            "source_file": str(source_path),
            "target_table": "measurement",
        },
        metrics={
            "row_count_expected": 2,
            "row_count_actual": 2,
            "missing_pk_count": 0,
            "unexpected_pk_count": 0,
            "exact_match_rate": 0.9,
            "accepted_match_rate": 1.0,
        },
        field_diffs=pd.DataFrame(
            [
                {
                    "pk": "1",
                    "field": "measurement_datetime",
                    "comparison_mode": "datetime_exact",
                    "status": "scored",
                    "truth_value": "2023-01-15T10:00:00Z",
                    "agent_value": "2023-01-15T10:30:00Z",
                    "outcome": "exception_match",
                    "exception_rule_id": "measurement_datetime_from_result_datetime",
                }
            ]
        ),
        exceptions_applied=pd.DataFrame(
            [
                {
                    "pk": "1",
                    "field": "measurement_datetime",
                    "rule_id": "measurement_datetime_from_result_datetime",
                    "truth_value": "2023-01-15T10:00:00Z",
                    "agent_value": "2023-01-15T10:30:00Z",
                    "accepted_value": "2023-01-15T10:30:00Z",
                    "rationale": "allow result datetime",
                }
            ]
        ),
        artifact_paths={
            "metrics_path": str(metrics_path),
            "field_diffs_path": str(field_diffs_path),
            "exceptions_applied_path": str(exceptions_path),
            "run_metadata_path": str(run_metadata_path),
            "agent_table_path": str(agent_table_path),
            "source_path": str(source_path),
            "mapping_spec_path": str(mapping_spec_path),
            "concept_path": None,
            "terminology_path": None,
            "required_artifacts": [
                str(metrics_path),
                str(field_diffs_path),
                str(exceptions_path),
                str(run_metadata_path),
                str(agent_table_path),
                str(source_path),
                str(mapping_spec_path),
            ],
            "optional_artifacts": [],
        },
    )


def _valid_review(request: JudgeReviewRequest) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "run": {
            "benchmark_run_id": request.benchmark_run_id,
            "agent_run_id": "agent-run-1",
            "target_table": request.target_table,
            "agent_output_dir": str(request.agent_output_dir),
        },
        "inputs_used": {
            "required_artifacts": request.artifact_paths["required_artifacts"],
            "optional_artifacts": request.artifact_paths["optional_artifacts"],
        },
        "official_score": {
            "metrics_path": request.artifact_paths["metrics_path"],
            "field_diffs_path": request.artifact_paths["field_diffs_path"],
            "exceptions_applied_path": request.artifact_paths["exceptions_applied_path"],
            "metric_snapshot": {
                key: request.metrics[key]
                for key in (
                    "row_count_expected",
                    "row_count_actual",
                    "missing_pk_count",
                    "unexpected_pk_count",
                    "exact_match_rate",
                    "accepted_match_rate",
                )
            },
            "judge_may_change_metrics": False,
        },
        "overall_conclusion": {
            "status": "supports_official_metrics",
            "confidence": "high",
            "summary": "The deterministic score is adequately explained.",
        },
        "summary": {
            "finding_counts": {
                "agent_failures": 1,
                "harness_failures": 0,
                "shared_failures": 0,
                "ambiguous_failures": 0,
                "benchmark_reference_differences": 0,
                "review_only_differences": 0,
            },
            "notes": ["The review is non-scoring."],
        },
        "findings": [
            {
                "id": "F001",
                "severity": "medium",
                "finding_kind": "failure",
                "failure_category": "agent",
                "affected_table": "measurement",
                "affected_fields": ["measurement_datetime"],
                "affected_pks": ["1"],
                "evidence": [
                    {
                        "artifact": "field_diffs.csv",
                        "locator": "pk=1, field=measurement_datetime",
                        "detail": "The row required an exception to reach accepted-match status.",
                    }
                ],
                "official_metric_effect": "explains_existing_mismatch",
                "summary": "The agent emitted result datetime instead of "
                "collection datetime for one row.",
            }
        ],
        "benchmark_reference_differences": [],
        "metric_change_prohibition": {
            "official_metrics_changed": False,
            "prohibited_actions": [
                "overwrite_metrics",
                "silently_relabel_mismatch_as_match",
                "delete_diff_rows",
                "patch_exception_policy_in_place",
            ],
        },
        "recommended_actions": [
            {
                "owner": "agent",
                "priority": "medium",
                "action": "Clarify the datetime mapping instruction for measurement rows.",
            }
        ],
    }


def test_validate_judge_review_accepts_valid_payload(tmp_path: Path) -> None:
    request = _build_request(tmp_path)

    validate_judge_review(_valid_review(request), request=request)


def test_validate_judge_review_rejects_metric_mutation(tmp_path: Path) -> None:
    request = _build_request(tmp_path)
    payload = _valid_review(request)
    payload["official_score"]["metric_snapshot"]["accepted_match_rate"] = 0.5

    with pytest.raises(
        ValueError,
        match=(
            "judge_review.official_score.metric_snapshot.accepted_match_rate "
            "must match metrics.json exactly"
        ),
    ):
        validate_judge_review(payload, request=request)
