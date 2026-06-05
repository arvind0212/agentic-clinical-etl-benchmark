from __future__ import annotations

import pandas as pd
import pytest

from src.eval.axes.measurement.unit_value import (
    MeasurementUnitValueAxisBuilder,
    _load_measurement_unit_rules,
    build_measurement_unit_axis,
)
from src.eval.axes.protocol import AxisContext
from src.eval.spec import (
    AxisBuilderSpec,
    CanonicalSpec,
    FieldEntry,
    TableEvaluationSpec,
)


def test_unit_rules_loader_parity_between_eval_yaml_and_layer_recipes() -> None:
    """New configs/eval/unit_rules.yaml must produce byte-identical UnitRule list
    to the legacy layer_recipes loader."""
    legacy = _load_measurement_unit_rules(
        layer_recipes_path="configs/perturbations/layer_recipes.yaml"
    )
    new = _load_measurement_unit_rules(
        unit_rules_path="configs/eval/unit_rules.yaml"
    )
    assert [r.rule_id for r in legacy] == [r.rule_id for r in new]
    for legacy_rule, new_rule in zip(legacy, new):
        assert legacy_rule == new_rule, (
            f"Rule {legacy_rule.rule_id!r} differs: legacy={legacy_rule!r} new={new_rule!r}"
        )


def test_default_unit_rules_loader_uses_new_eval_yaml() -> None:
    """No path given → default resolves to the new decoupled YAML."""
    default = _load_measurement_unit_rules()
    new = _load_measurement_unit_rules(unit_rules_path="configs/eval/unit_rules.yaml")
    assert default == new


def _spec_with_canonical() -> TableEvaluationSpec:
    fields = (
        FieldEntry("measurement_id", "pk_exact", True, ("integrity",)),
        FieldEntry("unit_source_value", "string_normalized", True, ("unit_value",)),
        FieldEntry("value_as_number", "decimal_exact_nullable", True, ("unit_value",)),
        FieldEntry("range_low", "decimal_exact_nullable", True, ("unit_value",)),
        FieldEntry("range_high", "decimal_exact_nullable", True, ("unit_value",)),
        FieldEntry("value_source_value", "string_normalized", True, ("unit_value",)),
    )
    return TableEvaluationSpec(
        table="measurement",
        pk_field="measurement_id",
        truth_file="measurement.csv",
        agent_file="measurement.csv",
        canonical=CanonicalSpec(
            file="canonical_lab_result.csv",
            surrogate_source_column="lab_result_id",
        ),
        fk_references={},
        fields=fields,
        axis_builders=(
            AxisBuilderSpec(
                "measurement_unit_value",
                "unit_value_axis",
                {"unit_rules_path": "configs/eval/unit_rules.yaml"},
            ),
        ),
        judge_review=None,
    )


def test_builder_matches_build_measurement_unit_axis(tmp_path) -> None:
    truth_df = pd.DataFrame(
        [
            {
                "measurement_id": "1",
                "unit_source_value": "10*3/uL",
                "value_as_number": "9.3",
                "range_low": "4.5",
                "range_high": "11.0",
                "value_source_value": "9.3",
            }
        ]
    )
    agent_df = pd.DataFrame(
        [
            {
                "measurement_id": "1",
                "unit_source_value": "10^9/L",
                "value_as_number": "9.3",
                "range_low": "4.5",
                "range_high": "11.0",
                "value_source_value": "9.3 10^9/L",
            }
        ]
    )
    canonical_df = pd.DataFrame(
        [{"lab_result_id": "LABR-000001", "test_code": "LAB-000001", "test_name": "WBC"}]
    )

    gt_dir = tmp_path / "ground_truth" / "bench"
    gt_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "local_code": "LAB-000001",
                "standard_code": "6690-2",
                "standard_system": "LOINC",
                "item_type": "lab",
                "local_name": "WBC",
            }
        ]
    ).to_csv(gt_dir / "term_map.csv", index=False)

    legacy = build_measurement_unit_axis(
        agent_df=agent_df,
        truth_df=truth_df,
        canonical_lab_result_df=canonical_df,
        benchmark_run_id="bench",
        ground_truth_root=tmp_path / "ground_truth",
    )

    spec = _spec_with_canonical()
    ctx = AxisContext(
        spec=spec,
        score_result={"metrics": {"fields": {}}},
        agent_df=agent_df,
        truth_df=truth_df,
        canonical_df=canonical_df,
        benchmark_run_id="bench",
        ground_truth_root=tmp_path / "ground_truth",
        metadata={},
        options={"unit_rules_path": "configs/eval/unit_rules.yaml"},
    )
    result = MeasurementUnitValueAxisBuilder().build(ctx)

    assert result.axis_id == "measurement_unit_value"
    assert result.output_key == "unit_value_axis"
    assert result.summary == legacy["axis"]
    assert len(result.artifacts) == 1
    assert result.artifacts[0][0] == "unit_axis_diffs.csv"
    pd.testing.assert_frame_equal(result.artifacts[0][1], legacy["diffs"])


def test_builder_requires_canonical_df() -> None:
    spec = _spec_with_canonical()
    ctx = AxisContext(
        spec=spec,
        score_result={"metrics": {"fields": {}}},
        agent_df=pd.DataFrame(),
        truth_df=pd.DataFrame(),
        canonical_df=None,
        benchmark_run_id="bench",
        ground_truth_root=None,
        metadata={},
        options={},
    )
    with pytest.raises(ValueError, match="canonical_df"):
        MeasurementUnitValueAxisBuilder().build(ctx)
