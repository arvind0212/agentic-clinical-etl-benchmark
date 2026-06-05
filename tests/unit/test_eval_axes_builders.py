from __future__ import annotations

import pandas as pd
import pytest

from src.eval.axes.common._summary import build_scored_axis_summary as _build_scored_axis_summary
from src.eval.axes.common.integrity import IntegrityAxisBuilder
from src.eval.axes.common.temporal import TemporalAxisBuilder
from src.eval.axes.drug_exposure.dose_quantity import DrugDoseQuantityAxisBuilder
from src.eval.axes.drug_exposure.route import DrugRouteAxisBuilder
from src.eval.axes.measurement.unit_value import PK_FK_FIELDS, TEMPORAL_FIELDS
from src.eval.axes.protocol import AxisContext
from src.eval.spec import AxisBuilderSpec, FieldEntry, TableEvaluationSpec


def _minimal_spec() -> TableEvaluationSpec:
    fields = (
        FieldEntry("measurement_id", "pk_exact", True, ("integrity",)),
        FieldEntry("person_id", "fk_exact_nullable", True, ("integrity",)),
        FieldEntry("visit_occurrence_id", "fk_exact_nullable", True, ("integrity",)),
        FieldEntry("measurement_date", "date_exact", True, ("temporal",)),
        FieldEntry("measurement_datetime", "datetime_exact", True, ("temporal",)),
    )
    return TableEvaluationSpec(
        table="measurement",
        pk_field="measurement_id",
        truth_file="measurement.csv",
        agent_file="measurement.csv",
        canonical=None,
        fk_references={},
        fields=fields,
        axis_builders=(
            AxisBuilderSpec("integrity", "pk_fk_axis", {}),
            AxisBuilderSpec("temporal", "temporal_axis", {}),
        ),
        judge_review=None,
    )


def _sample_metrics() -> dict:
    return {
        "duplicate_pk_count": 0,
        "missing_pk_count": 1,
        "unexpected_pk_count": 2,
        "fk_invalid_counts": {"person_id": 3, "visit_occurrence_id": 4},
        "fields": {
            "measurement_id": {"eligible_rows": 10, "exact_matches": 9, "exception_matches": 0},
            "person_id": {"eligible_rows": 10, "exact_matches": 8, "exception_matches": 1},
            "visit_occurrence_id": {"eligible_rows": 10, "exact_matches": 7, "exception_matches": 2},
            "measurement_date": {"eligible_rows": 10, "exact_matches": 10, "exception_matches": 0},
            "measurement_datetime": {"eligible_rows": 10, "exact_matches": 9, "exception_matches": 1},
        },
    }


@pytest.fixture
def ctx_factory():
    def _make(builder_id: str, options: dict | None = None) -> AxisContext:
        spec = _minimal_spec()
        return AxisContext(
            spec=spec,
            score_result={"metrics": _sample_metrics()},
            agent_df=pd.DataFrame(),
            truth_df=pd.DataFrame(),
            canonical_df=None,
            benchmark_run_id="test-run",
            ground_truth_root=None,
            metadata={},
            options=options or {},
        )

    return _make


def test_integrity_builder_matches_legacy_summary(ctx_factory) -> None:
    expected = _build_scored_axis_summary(
        _sample_metrics(),
        PK_FK_FIELDS,
        include_structural_counts=True,
    )
    result = IntegrityAxisBuilder().build(ctx_factory("integrity"))
    assert result.axis_id == "integrity"
    assert result.output_key == "pk_fk_axis"
    assert result.artifacts == []
    assert result.summary == expected


def test_temporal_builder_matches_legacy_summary(ctx_factory) -> None:
    expected = _build_scored_axis_summary(_sample_metrics(), TEMPORAL_FIELDS)
    result = TemporalAxisBuilder().build(ctx_factory("temporal"))
    assert result.axis_id == "temporal"
    assert result.output_key == "temporal_axis"
    assert result.summary == expected


def test_integrity_builder_structural_counts_toggle(ctx_factory) -> None:
    result = IntegrityAxisBuilder().build(
        ctx_factory("integrity", {"include_structural_counts": False})
    )
    assert "duplicate_pk_count" not in result.summary
    assert "fk_invalid_counts" not in result.summary


def test_registry_resolves_both_builders() -> None:
    from src.eval.axes.registry import AXIS_REGISTRY, resolve

    assert set(AXIS_REGISTRY) >= {"integrity", "temporal", "drug_dose_quantity", "drug_route"}
    assert isinstance(resolve("integrity"), IntegrityAxisBuilder)
    assert isinstance(resolve("temporal"), TemporalAxisBuilder)
    assert isinstance(resolve("drug_dose_quantity"), DrugDoseQuantityAxisBuilder)
    assert isinstance(resolve("drug_route"), DrugRouteAxisBuilder)
