from __future__ import annotations

from pathlib import Path

import pytest

from src.eval.registry import (
    clear_cache,
    judge_review_tables,
    registered_tables,
    resolve,
)
from src.eval.spec import TableEvaluationSpec


def setup_function() -> None:
    clear_cache()


def test_default_table_specs_yaml_loads_for_all_registered_tables() -> None:
    tables = registered_tables()
    assert "measurement" in tables
    assert "drug_exposure" in tables
    for table in tables:
        spec = resolve(table)
        assert spec.table == table
        assert spec.pk_field
        assert spec.fields


def test_measurement_spec_axis_builders_match_expected_output_keys() -> None:
    spec = resolve("measurement")
    keys = [b.output_key for b in spec.axis_builders]
    assert keys == ["pk_fk_axis", "temporal_axis", "unit_value_axis", "terminology_axis"]


def test_drug_exposure_spec_axis_builders_match_expected_output_keys() -> None:
    spec = resolve("drug_exposure")
    keys = [b.output_key for b in spec.axis_builders]
    assert keys == [
        "pk_fk_axis",
        "temporal_axis",
        "dose_quantity_axis",
        "route_axis",
        "terminology_axis",
    ]


def test_frozen_axis_matrix_matches_table_semantics() -> None:
    assert {
        table: [b.output_key for b in resolve(table).axis_builders]
        for table in registered_tables()
    } == {
        "drug_exposure": [
            "pk_fk_axis",
            "temporal_axis",
            "dose_quantity_axis",
            "route_axis",
            "terminology_axis",
        ],
        "measurement": [
            "pk_fk_axis",
            "temporal_axis",
            "unit_value_axis",
            "terminology_axis",
        ],
        "person": ["pk_fk_axis", "person_terminology_axis"],
        "visit_occurrence": [
            "pk_fk_axis",
            "temporal_axis",
            "visit_terminology_axis",
        ],
    }


def test_drug_exposure_spec_terminology_channels_cover_pre_l2_and_generic_policy() -> None:
    spec = resolve("drug_exposure")
    terminology_builder = next(b for b in spec.axis_builders if b.id == "terminology")
    review_channels = terminology_builder.options["review_channels"]

    assert [channel["source_field"] for channel in review_channels] == [
        "drug_name",
        "drug_code",
        "generic_name",
        "medication",
        "med_code",
    ]
    assert review_channels[2]["match_policy"] == "any_matching_truth"
    assert all(
        channel["match_policy"] == "row_specific"
        for index, channel in enumerate(review_channels)
        if index != 2
    )


def test_judge_review_tables_includes_only_enabled_specs() -> None:
    enabled = judge_review_tables()
    for table in enabled:
        spec = resolve(table)
        assert spec.judge_review is not None and spec.judge_review.enabled


def test_unknown_table_raises_keyerror_with_known_list(tmp_path: Path) -> None:
    yaml_path = tmp_path / "specs.yaml"
    yaml_path.write_text(
        "version: 1\ntables:\n  measurement: { pk_field: x, truth_file: a, agent_file: a, fields: [{name: x, mode: pk_exact, scored: true, axes: []}] }\n"
    )
    with pytest.raises(KeyError, match="Registered: measurement"):
        TableEvaluationSpec.load("missing", yaml_path)


def test_unknown_comparator_mode_rejected_at_load(tmp_path: Path) -> None:
    yaml_path = tmp_path / "specs.yaml"
    yaml_path.write_text(
        "version: 1\n"
        "tables:\n"
        "  t:\n"
        "    pk_field: id\n"
        "    truth_file: t.csv\n"
        "    agent_file: t.csv\n"
        "    fields:\n"
        "      - { name: id, mode: pk_exact, scored: true, axes: [] }\n"
        "      - { name: x, mode: bogus_mode, scored: true, axes: [] }\n"
    )
    with pytest.raises(ValueError, match="unknown comparator mode 'bogus_mode'"):
        TableEvaluationSpec.load("t", yaml_path)


def test_unknown_axis_builder_id_rejected_at_load(tmp_path: Path) -> None:
    yaml_path = tmp_path / "specs.yaml"
    yaml_path.write_text(
        "version: 1\n"
        "tables:\n"
        "  t:\n"
        "    pk_field: id\n"
        "    truth_file: t.csv\n"
        "    agent_file: t.csv\n"
        "    fields:\n"
        "      - { name: id, mode: pk_exact, scored: true, axes: [] }\n"
        "    axis_builders:\n"
        "      - { id: not_a_real_axis, output_key: foo, options: {} }\n"
    )
    with pytest.raises(ValueError, match="unknown axis builder 'not_a_real_axis'"):
        TableEvaluationSpec.load("t", yaml_path)


def test_duplicate_axis_output_key_rejected(tmp_path: Path) -> None:
    yaml_path = tmp_path / "specs.yaml"
    yaml_path.write_text(
        "version: 1\n"
        "tables:\n"
        "  t:\n"
        "    pk_field: id\n"
        "    truth_file: t.csv\n"
        "    agent_file: t.csv\n"
        "    fields:\n"
        "      - { name: id, mode: pk_exact, scored: true, axes: [] }\n"
        "    axis_builders:\n"
        "      - { id: integrity, output_key: same_key, options: {} }\n"
        "      - { id: temporal,  output_key: same_key, options: {} }\n"
    )
    with pytest.raises(ValueError, match="duplicate axis output_key"):
        TableEvaluationSpec.load("t", yaml_path)


def test_chosen_code_field_must_exist_in_fields(tmp_path: Path) -> None:
    yaml_path = tmp_path / "specs.yaml"
    yaml_path.write_text(
        "version: 1\n"
        "tables:\n"
        "  t:\n"
        "    pk_field: id\n"
        "    truth_file: t.csv\n"
        "    agent_file: t.csv\n"
        "    fields:\n"
        "      - { name: id, mode: pk_exact, scored: true, axes: [] }\n"
        "    axis_builders:\n"
        "      - { id: terminology, output_key: terminology_axis, options: { chosen_code_field: not_a_field } }\n"
    )
    with pytest.raises(ValueError, match="chosen_code_field 'not_a_field'"):
        TableEvaluationSpec.load("t", yaml_path)
