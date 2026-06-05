from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tests.eval_contract_helpers import (
    EVALUATOR_CASES,
    assert_exception_match_semantics,
    assert_exceptions_applied_contract,
    assert_field_diff_row_coverage,
    assert_field_diffs_contract,
    assert_metrics_contract,
    assert_mismatch_without_exception,
    metrics_shape_signature,
    score_case,
)


def test_measurement_and_drug_exposure_share_metrics_and_artifact_shapes() -> None:
    results = {case.table: score_case(case) for case in EVALUATOR_CASES}

    signatures = [
        metrics_shape_signature(result["metrics"])
        for result in results.values()
    ]
    assert signatures[0] == signatures[1]

    diff_columns = [list(result["field_diffs"].columns) for result in results.values()]
    exception_columns = [list(result["exceptions_applied"].columns) for result in results.values()]
    assert diff_columns[0] == diff_columns[1]
    assert exception_columns[0] == exception_columns[1]

    for case in EVALUATOR_CASES:
        result = results[case.table]
        assert_metrics_contract(result["metrics"], case=case)
        assert_field_diffs_contract(result["field_diffs"])
        assert_exceptions_applied_contract(result["exceptions_applied"])


@pytest.mark.parametrize("case", EVALUATOR_CASES, ids=[case.table for case in EVALUATOR_CASES])
def test_field_diffs_keep_exception_and_mismatch_semantics_in_sync(case) -> None:
    truth_row = case.truth_row()
    agent_row = {
        **truth_row,
        case.exception_field: case.exception_agent_value,
        case.mismatch_field: case.mismatch_agent_value,
        case.review_only_field: case.review_only_agent_value,
    }
    canonical_row = case.canonical_row()

    result = score_case(
        case,
        truth_rows=[truth_row],
        agent_rows=[agent_row],
        canonical_rows=[canonical_row],
    )

    pk = truth_row[case.pk_field]
    assert_metrics_contract(result["metrics"], case=case)
    assert_field_diffs_contract(result["field_diffs"])
    assert_exceptions_applied_contract(result["exceptions_applied"])
    assert_field_diff_row_coverage(
        result["field_diffs"],
        case=case,
        shared_pks=(pk,),
    )

    assert result["metrics"]["fields"][case.exception_field]["exception_matches"] == 1
    assert result["metrics"]["fields"][case.mismatch_field]["mismatches"] == 1
    assert result["metrics"]["fields"][case.review_only_field]["status"] == "review_only"

    assert_exception_match_semantics(
        result["field_diffs"],
        result["exceptions_applied"],
        pk=pk,
        field=case.exception_field,
        rule_id=case.exception_rule_id,
    )
    assert_mismatch_without_exception(
        result["field_diffs"],
        pk=pk,
        field=case.mismatch_field,
    )
    assert_mismatch_without_exception(
        result["field_diffs"],
        pk=pk,
        field=case.review_only_field,
    )


@pytest.mark.parametrize("case", EVALUATOR_CASES, ids=[case.table for case in EVALUATOR_CASES])
def test_missing_and_unexpected_rows_follow_the_same_contract(case) -> None:
    truth_rows = [
        case.truth_row(),
        case.truth_row(
            **{
                case.pk_field: "2",
                "visit_occurrence_id": "2",
            }
        ),
    ]
    agent_rows = [
        dict(truth_rows[0]),
        case.truth_row(
            **{
                case.pk_field: "99",
                "visit_occurrence_id": "1",
            }
        ),
    ]
    canonical_rows = [
        case.canonical_row(),
        case.canonical_row(
            **(
                {"lab_result_id": "LABR-000002", "encounter_id": "ENC-000002"}
                if case.table == "measurement"
                else {"med_order_id": "MEDO-000002", "encounter_id": "ENC-000002"}
            )
        ),
    ]

    result = score_case(
        case,
        truth_rows=truth_rows,
        agent_rows=agent_rows,
        canonical_rows=canonical_rows,
        visit_ids=("1", "2"),
    )

    assert result["metrics"]["row_count_match"] is True
    assert result["metrics"]["missing_pk_count"] == 1
    assert result["metrics"]["unexpected_pk_count"] == 1
    assert_field_diffs_contract(result["field_diffs"])
    assert_field_diff_row_coverage(
        result["field_diffs"],
        case=case,
        shared_pks=("1",),
        missing_pks=("2",),
        unexpected_pks=("99",),
    )


@pytest.mark.parametrize("case", EVALUATOR_CASES, ids=[case.table for case in EVALUATOR_CASES])
def test_disabled_exception_rules_do_not_silently_change_outcomes(
    case,
    tmp_path: Path,
) -> None:
    config_path = tmp_path / f"{case.table}_exceptions.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "exceptions": [
                    {
                        "table": case.table,
                        "field": case.exception_field,
                        "rule_id": case.exception_rule_id,
                        "enabled": False,
                        "rationale": "disabled for contract regression coverage",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    truth_row = case.truth_row()
    agent_row = {
        **truth_row,
        case.exception_field: case.exception_agent_value,
    }

    result = score_case(
        case,
        truth_rows=[truth_row],
        agent_rows=[agent_row],
        canonical_rows=[case.canonical_row()],
        exceptions_path=config_path,
    )

    assert result["exceptions_applied"].empty
    assert result["metrics"]["fields"][case.exception_field]["exception_matches"] == 0
    assert result["metrics"]["fields"][case.exception_field]["mismatches"] == 1
    assert_mismatch_without_exception(
        result["field_diffs"],
        pk=truth_row[case.pk_field],
        field=case.exception_field,
    )


@pytest.mark.parametrize("case", EVALUATOR_CASES, ids=[case.table for case in EVALUATOR_CASES])
def test_exception_rules_require_matching_canonical_evidence(case) -> None:
    truth_row = case.truth_row()
    agent_row = {
        **truth_row,
        case.exception_field: case.exception_agent_value,
    }
    canonical_row = case.canonical_row(**case.canonical_rule_blocker)

    result = score_case(
        case,
        truth_rows=[truth_row],
        agent_rows=[agent_row],
        canonical_rows=[canonical_row],
    )

    assert result["exceptions_applied"].empty
    assert result["metrics"]["fields"][case.exception_field]["exception_matches"] == 0
    assert result["metrics"]["fields"][case.exception_field]["mismatches"] == 1
    assert_mismatch_without_exception(
        result["field_diffs"],
        pk=truth_row[case.pk_field],
        field=case.exception_field,
    )
