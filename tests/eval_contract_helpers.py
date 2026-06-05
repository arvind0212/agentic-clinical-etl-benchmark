from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from src.eval.registry import resolve as resolve_spec
from src.eval.runner import score_with_spec

MEASUREMENT_SPEC = resolve_spec("measurement")
DRUG_EXPOSURE_SPEC = resolve_spec("drug_exposure")
MEASUREMENT_FIELD_SPECS = MEASUREMENT_SPEC.scored_field_specs()
DRUG_EXPOSURE_FIELD_SPECS = DRUG_EXPOSURE_SPEC.scored_field_specs()

METRICS_KEYS = {
    "target_table",
    "primary_key_field",
    "row_count_expected",
    "row_count_actual",
    "row_count_match",
    "missing_required_columns",
    "duplicate_pk_count",
    "missing_pk_count",
    "unexpected_pk_count",
    "fk_invalid_counts",
    "scored_field_count",
    "review_only_field_count",
    "eligible_comparisons",
    "exact_matches",
    "exception_matches",
    "mismatches",
    "exact_match_rate",
    "accepted_match_rate",
    "fields",
}

FIELD_METRIC_KEYS = {
    "comparison_mode",
    "status",
    "eligible_rows",
    "exact_matches",
    "exception_matches",
    "mismatches",
    "exact_match_rate",
    "accepted_match_rate",
}

FIELD_DIFF_COLUMNS = [
    "pk",
    "field",
    "comparison_mode",
    "status",
    "truth_value",
    "agent_value",
    "outcome",
    "exception_rule_id",
]

EXCEPTIONS_APPLIED_COLUMNS = [
    "pk",
    "field",
    "rule_id",
    "truth_value",
    "agent_value",
    "accepted_value",
    "rationale",
]

ALLOWED_OUTCOMES = {
    "exact_match",
    "exception_match",
    "mismatch",
    "missing_truth_row",
    "unexpected_row",
}

ALLOWED_COMPARISON_MODES = {
    "pk_exact",
    "fk_exact_nullable",
    "integer_exact_nullable",
    "date_exact",
    "datetime_exact",
    "datetime_minute_exact",
    "decimal_exact_nullable",
    "string_normalized",
    "review_only",
}


@dataclass(frozen=True)
class EvaluatorCase:
    table: str
    pk_field: str
    exception_field: str
    exception_rule_id: str
    exception_agent_value: str
    mismatch_field: str
    mismatch_agent_value: str
    review_only_field: str
    review_only_agent_value: str
    canonical_rule_blocker: dict[str, str]
    field_names: tuple[str, ...]
    scored_field_count: int
    review_only_field_count: int
    score: Callable[..., dict[str, Any]]
    truth_row: Callable[..., dict[str, str]]
    canonical_row: Callable[..., dict[str, str]]


def _measurement_truth_row(**overrides: str) -> dict[str, str]:
    row = {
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
    row.update(overrides)
    return row


def _measurement_canonical_row(**overrides: str) -> dict[str, str]:
    row = {
        "lab_result_id": "LABR-000001",
        "patient_id": "PAT-000001",
        "encounter_id": "ENC-000001",
        "result_datetime": "2023-01-15T10:30:00Z",
        "collection_datetime": "2023-01-15T10:00:00Z",
        "test_code": "LAB-000001",
        "test_name": "Hemoglobin A1c",
    }
    row.update(overrides)
    return row


def _drug_exposure_truth_row(**overrides: str) -> dict[str, str]:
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


def _drug_exposure_canonical_row(**overrides: str) -> dict[str, str]:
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


def _score_measurement_case(
    agent_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    canonical_df: pd.DataFrame,
    person_df: pd.DataFrame,
    visit_df: pd.DataFrame,
    *,
    exceptions_path: str | Path | None = None,
) -> dict[str, Any]:
    return score_with_spec(
        MEASUREMENT_SPEC,
        agent_df=agent_df,
        truth_df=truth_df,
        canonical_df=canonical_df,
        fk_reference_dfs={"person_id": person_df, "visit_occurrence_id": visit_df},
        exceptions_path=exceptions_path,
    )


def _score_drug_exposure_case(
    agent_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    canonical_df: pd.DataFrame,
    person_df: pd.DataFrame,
    visit_df: pd.DataFrame,
    *,
    exceptions_path: str | Path | None = None,
) -> dict[str, Any]:
    return score_with_spec(
        DRUG_EXPOSURE_SPEC,
        agent_df=agent_df,
        truth_df=truth_df,
        canonical_df=canonical_df,
        fk_reference_dfs={"person_id": person_df, "visit_occurrence_id": visit_df},
        exceptions_path=exceptions_path,
    )


MEASUREMENT_CASE = EvaluatorCase(
    table="measurement",
    pk_field="measurement_id",
    exception_field="measurement_datetime",
    exception_rule_id="measurement_datetime_from_result_datetime",
    exception_agent_value="2023-01-15T10:30:00Z",
    mismatch_field="value_source_value",
    mismatch_agent_value="7.4",
    review_only_field="measurement_source_value",
    review_only_agent_value="4548-4",
    canonical_rule_blocker={"result_datetime": ""},
    field_names=tuple(spec.name for spec in MEASUREMENT_FIELD_SPECS),
    scored_field_count=sum(1 for spec in MEASUREMENT_FIELD_SPECS if spec.status == "scored"),
    review_only_field_count=sum(
        1 for spec in MEASUREMENT_FIELD_SPECS if spec.status == "review_only"
    ),
    score=_score_measurement_case,
    truth_row=_measurement_truth_row,
    canonical_row=_measurement_canonical_row,
)

DRUG_EXPOSURE_CASE = EvaluatorCase(
    table="drug_exposure",
    pk_field="drug_exposure_id",
    exception_field="drug_exposure_end_date",
    exception_rule_id="drug_exposure_end_date_from_start_date_when_stop_missing",
    exception_agent_value="2023-01-15",
    mismatch_field="sig",
    mismatch_agent_value="20.0 mg BID",
    review_only_field="drug_source_value",
    review_only_agent_value="29046",
    canonical_rule_blocker={"stop_datetime": "2023-01-16T10:00:00Z"},
    field_names=tuple(spec.name for spec in DRUG_EXPOSURE_FIELD_SPECS),
    scored_field_count=sum(1 for spec in DRUG_EXPOSURE_FIELD_SPECS if spec.status == "scored"),
    review_only_field_count=sum(
        1 for spec in DRUG_EXPOSURE_FIELD_SPECS if spec.status == "review_only"
    ),
    score=_score_drug_exposure_case,
    truth_row=_drug_exposure_truth_row,
    canonical_row=_drug_exposure_canonical_row,
)

EVALUATOR_CASES = (MEASUREMENT_CASE, DRUG_EXPOSURE_CASE)


def score_case(
    case: EvaluatorCase,
    *,
    truth_rows: list[dict[str, str]] | None = None,
    agent_rows: list[dict[str, str]] | None = None,
    canonical_rows: list[dict[str, str]] | None = None,
    person_ids: tuple[str, ...] = ("1",),
    visit_ids: tuple[str, ...] = ("1",),
    exceptions_path: str | Path | None = None,
) -> dict[str, Any]:
    truth_rows = truth_rows or [case.truth_row()]
    agent_rows = agent_rows or [dict(row) for row in truth_rows]
    canonical_rows = canonical_rows or [case.canonical_row()]

    person_df = pd.DataFrame({"person_id": list(person_ids)})
    visit_df = pd.DataFrame({"visit_occurrence_id": list(visit_ids)})
    return case.score(
        pd.DataFrame(agent_rows),
        pd.DataFrame(truth_rows),
        pd.DataFrame(canonical_rows),
        person_df,
        visit_df,
        exceptions_path=exceptions_path,
    )


def metrics_shape_signature(metrics: dict[str, Any]) -> dict[str, tuple[str, ...]]:
    field_metrics = metrics["fields"]
    per_field_shapes = {
        tuple(sorted(field_metric.keys())) for field_metric in field_metrics.values()
    }
    assert len(per_field_shapes) == 1
    return {
        "top_level_keys": tuple(sorted(metrics.keys())),
        "field_metric_keys": tuple(sorted(per_field_shapes.pop())) if per_field_shapes else (),
    }


def assert_metrics_contract(metrics: dict[str, Any], *, case: EvaluatorCase) -> None:
    assert set(metrics) == METRICS_KEYS
    assert metrics["target_table"] == case.table
    assert metrics["primary_key_field"] == case.pk_field
    assert set(metrics["fields"]) == set(case.field_names)
    assert metrics["scored_field_count"] == case.scored_field_count
    assert metrics["review_only_field_count"] == case.review_only_field_count
    assert isinstance(metrics["missing_required_columns"], list)
    assert isinstance(metrics["fk_invalid_counts"], dict)
    assert 0 <= metrics["exact_match_rate"] <= 1
    assert 0 <= metrics["accepted_match_rate"] <= 1
    assert metrics["accepted_match_rate"] >= metrics["exact_match_rate"]

    for field_metrics in metrics["fields"].values():
        assert set(field_metrics) == FIELD_METRIC_KEYS
        assert field_metrics["comparison_mode"] in ALLOWED_COMPARISON_MODES
        assert field_metrics["status"] in {"scored", "review_only"}
        assert 0 <= field_metrics["accepted_match_rate"] <= 1
        assert 0 <= field_metrics["exact_match_rate"] <= 1
        assert field_metrics["accepted_match_rate"] >= field_metrics["exact_match_rate"]
        assert (
            field_metrics["exact_matches"]
            + field_metrics["exception_matches"]
            + field_metrics["mismatches"]
        ) == field_metrics["eligible_rows"]


def assert_field_diffs_contract(diffs: pd.DataFrame) -> None:
    assert list(diffs.columns) == FIELD_DIFF_COLUMNS
    assert set(diffs["outcome"]) <= ALLOWED_OUTCOMES

    for row in diffs.itertuples(index=False):
        if row.outcome == "exception_match":
            assert not is_blank(row.exception_rule_id)
        else:
            assert is_blank(row.exception_rule_id)

        if row.outcome == "missing_truth_row":
            assert is_blank(row.agent_value)
            assert not is_blank(row.truth_value)

        if row.outcome == "unexpected_row":
            assert is_blank(row.truth_value)
            assert not is_blank(row.agent_value)


def assert_exceptions_applied_contract(exceptions_applied: pd.DataFrame) -> None:
    assert list(exceptions_applied.columns) == EXCEPTIONS_APPLIED_COLUMNS
    for row in exceptions_applied.itertuples(index=False):
        assert not is_blank(row.pk)
        assert not is_blank(row.field)
        assert not is_blank(row.rule_id)
        assert not is_blank(row.accepted_value)
        assert not is_blank(row.rationale)


def assert_field_diff_row_coverage(
    diffs: pd.DataFrame,
    *,
    case: EvaluatorCase,
    shared_pks: tuple[str, ...],
    missing_pks: tuple[str, ...] = (),
    unexpected_pks: tuple[str, ...] = (),
) -> None:
    assert len(diffs) == (
        len(shared_pks) * len(case.field_names) + len(missing_pks) + len(unexpected_pks)
    )

    for pk in shared_pks:
        row_fields = list(diffs.loc[_pk_mask(diffs, pk), "field"])
        assert row_fields == list(case.field_names)

    assert_missing_unexpected_row_semantics(
        diffs,
        pk_field=case.pk_field,
        missing_pks=missing_pks,
        unexpected_pks=unexpected_pks,
    )


def assert_missing_unexpected_row_semantics(
    diffs: pd.DataFrame,
    *,
    pk_field: str,
    missing_pks: tuple[str, ...],
    unexpected_pks: tuple[str, ...],
) -> None:
    missing_rows = diffs.loc[diffs["outcome"] == "missing_truth_row"].copy()
    unexpected_rows = diffs.loc[diffs["outcome"] == "unexpected_row"].copy()

    assert len(missing_rows) == len(missing_pks)
    assert len(unexpected_rows) == len(unexpected_pks)
    assert list(missing_rows["field"].unique()) == ([pk_field] if missing_pks else [])
    assert list(unexpected_rows["field"].unique()) == ([pk_field] if unexpected_pks else [])

    assert {_as_text(value) for value in missing_rows["pk"]} == set(missing_pks)
    assert {_as_text(value) for value in unexpected_rows["pk"]} == set(unexpected_pks)

    for row in missing_rows.itertuples(index=False):
        assert _as_text(row.truth_value) == _as_text(row.pk)
        assert is_blank(row.agent_value)
        assert is_blank(row.exception_rule_id)

    for row in unexpected_rows.itertuples(index=False):
        assert _as_text(row.agent_value) == _as_text(row.pk)
        assert is_blank(row.truth_value)
        assert is_blank(row.exception_rule_id)


def assert_exception_match_semantics(
    diffs: pd.DataFrame,
    exceptions_applied: pd.DataFrame,
    *,
    pk: str,
    field: str,
    rule_id: str,
) -> None:
    diff_rows = diffs.loc[
        _pk_mask(diffs, pk)
        & (diffs["field"] == field)
        & (diffs["outcome"] == "exception_match")
    ]
    assert len(diff_rows) == 1
    assert {_as_text(value) for value in diff_rows["exception_rule_id"]} == {rule_id}

    applied_rows = exceptions_applied.loc[
        _pk_mask(exceptions_applied, pk)
        & (exceptions_applied["field"] == field)
        & (exceptions_applied["rule_id"] == rule_id)
    ]
    assert len(applied_rows) == 1
    applied_row = applied_rows.iloc[0]
    diff_row = diff_rows.iloc[0]
    assert _as_text(applied_row["truth_value"]) == _as_text(diff_row["truth_value"])
    assert _as_text(applied_row["agent_value"]) == _as_text(diff_row["agent_value"])


def assert_mismatch_without_exception(
    diffs: pd.DataFrame,
    *,
    pk: str,
    field: str,
) -> None:
    mismatch_rows = diffs.loc[
        _pk_mask(diffs, pk) & (diffs["field"] == field) & (diffs["outcome"] == "mismatch")
    ]
    assert len(mismatch_rows) == 1
    assert is_blank(mismatch_rows.iloc[0]["exception_rule_id"])


def is_blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value == ""
    return bool(pd.isna(value))


def _pk_mask(df: pd.DataFrame, pk: str) -> pd.Series:
    return df["pk"].map(_as_text) == str(pk)


def _as_text(value: Any) -> str:
    if is_blank(value):
        return ""
    return str(value)
