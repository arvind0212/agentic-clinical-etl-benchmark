"""Integration test: canonical data → layered noisy source extracts.

Validates structural invariants only — noisy output intentionally violates
canonical schema validation (non-ISO datetimes, sentinel strings, etc.).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.cli.make_noisy_dataset import main as make_noisy_dataset_main
from src.fabricator.enrichment import enrich_dataset, load_enrichment_rules
from src.fabricator.synthea_converter import convert_synthea_csv_dir
from src.ground_truth.term_map import build_term_map
from src.perturb.builder import apply_layer, load_layer_recipes
from src.perturb.scenario_artifacts import (
    init_source_schema_rows,
    source_schema_map_to_dataframe,
)

EXPANDED_DIR = Path("tests/fixtures/synthea-expanded")
SEED = 42
SCENARIO = "integration-test"


def _get_enriched_tables(fixture_dir: Path, canonical_schema: dict) -> dict:
    csv_dir = fixture_dir / "csv"
    ds = convert_synthea_csv_dir(csv_dir, schema=canonical_schema, strict=True)
    rules = load_enrichment_rules(Path("configs/generator/enrichment_rules.yaml"))
    return enrich_dataset(
        ds.tables, ds.code_maps, rules=rules, schema=canonical_schema, seed=SEED
    )


def _get_enriched_tables_and_term_map(
    fixture_dir: Path,
    canonical_schema: dict,
) -> tuple[dict, pd.DataFrame]:
    csv_dir = fixture_dir / "csv"
    ds = convert_synthea_csv_dir(csv_dir, schema=canonical_schema, strict=True)
    rules = load_enrichment_rules(Path("configs/generator/enrichment_rules.yaml"))
    tables = enrich_dataset(
        ds.tables, ds.code_maps, rules=rules, schema=canonical_schema, seed=SEED
    )
    return tables, build_term_map(tables, ds.code_maps)


def test_l1_structural_invariants(synthea_fixture_dir: Path, canonical_schema: dict) -> None:
    enriched = _get_enriched_tables(synthea_fixture_dir, canonical_schema)
    recipe = load_layer_recipes("configs/perturbations/layer_recipes.yaml")
    rng = np.random.default_rng(SEED)

    perturbed, prov = apply_layer(
        enriched,
        layer_id="L1",
        recipe=recipe,
        rng=rng,
        schema=canonical_schema,
        scenario_id=SCENARIO,
        seed=SEED,
    )

    # Row counts match canonical per table
    for name in enriched:
        assert len(perturbed[name]) == len(enriched[name]), (
            f"{name}: row count mismatch"
        )

    # Column counts match canonical per table
    for name in enriched:
        assert set(perturbed[name].columns) == set(enriched[name].columns), (
            f"{name}: column mismatch"
        )

    # Provenance is non-empty
    assert len(prov) > 0

    # Provenance has entries for each operator that fired
    op_ids = set(prov["operator_id"])
    assert "null_sentinel" in op_ids
    assert "date_format_drift" in op_ids
    assert "capitalization_drift" in op_ids

    # At least some cell values differ from canonical
    any_diff = False
    for name in enriched:
        orig = enriched[name]
        pert = perturbed[name]
        for col in orig.columns:
            if not orig[col].equals(pert[col]):
                any_diff = True
                break
        if any_diff:
            break
    assert any_diff, "L1 should change at least some cell values"

    # Provenance params_json contains chosen variants
    for _, row in prov.iterrows():
        params = json.loads(row["params_json"])
        assert len(params) > 0, f"Empty params for {row['operator_id']}"

    assert prov["seed"].eq(SEED).all()
    assert not prov[prov["operator_id"] == "null_sentinel"]["reversible"].any()
    assert prov[prov["operator_id"] != "null_sentinel"]["reversible"].all()


def test_l1_l2_same_table_set_and_schema_artifacts(
    synthea_fixture_dir: Path,
    canonical_schema: dict,
) -> None:
    enriched = _get_enriched_tables(synthea_fixture_dir, canonical_schema)
    recipe = load_layer_recipes("configs/perturbations/layer_recipes.yaml")
    rng = np.random.default_rng(SEED)
    schema_rows = init_source_schema_rows(canonical_schema)

    l1_tables, prov_l1 = apply_layer(
        enriched,
        layer_id="L1",
        recipe=recipe,
        rng=rng,
        schema=canonical_schema,
        scenario_id=SCENARIO,
        seed=SEED,
        schema_rows=schema_rows,
    )
    l1_l2_tables, prov_l2 = apply_layer(
        l1_tables,
        layer_id="L2",
        recipe=recipe,
        rng=rng,
        schema=canonical_schema,
        scenario_id=SCENARIO,
        seed=SEED,
        schema_rows=schema_rows,
    )
    source_schema_map = source_schema_map_to_dataframe(schema_rows)
    prov = pd.concat([prov_l1, prov_l2], ignore_index=True)

    assert set(l1_l2_tables) == set(enriched)
    for name in enriched:
        assert len(l1_l2_tables[name]) == len(enriched[name])

    assert "result_datetime" not in l1_l2_tables["canonical_lab_result"].columns
    assert "reference_range_text" in l1_l2_tables["canonical_lab_result"].columns
    assert "sig" in l1_l2_tables["canonical_med_order"].columns
    assert "administered_dose" in l1_l2_tables["canonical_med_admin"].columns
    assert len(source_schema_map) >= 65
    assert {"rename", "split", "merge"} <= set(source_schema_map["relationship_type"])
    assert "column_rename" in set(prov["operator_id"])
    assert "datetime_split" in set(prov["operator_id"])
    assert "text_field_merge" in set(prov["operator_id"])


def test_make_noisy_dataset_writes_l1_l2_artifacts(
    tmp_path: Path,
    synthea_fixture_dir: Path,
    canonical_schema: dict,
) -> None:
    enriched = _get_enriched_tables(synthea_fixture_dir, canonical_schema)
    input_dir = tmp_path / "canonical"
    input_dir.mkdir()
    for table_name, df in enriched.items():
        df.to_csv(input_dir / f"{table_name}.csv", index=False)

    output_dir = tmp_path / "noisy"
    exit_code = make_noisy_dataset_main(
        [
            "--input",
            str(input_dir),
            "--output",
            str(output_dir),
            "--run-id",
            "test-run",
            "--layers",
            "L1,L2",
            "--seed",
            str(SEED),
        ]
    )

    assert exit_code == 0
    scenario_dir = output_dir / "test-run" / "L1+L2"
    assert (scenario_dir / "L1+L2_patient.csv").exists()
    assert (scenario_dir / "L1+L2_encounter.csv").exists()
    assert (scenario_dir / "L1+L2_lab_result.csv").exists()
    assert (scenario_dir / "L1+L2_med_order.csv").exists()
    assert (scenario_dir / "L1+L2_med_admin.csv").exists()
    assert (scenario_dir / "provenance.L1+L2.csv").exists()
    assert (scenario_dir / "source_schema_map.csv").exists()
    assert (scenario_dir / "scenario_manifest.json").exists()

    source_schema_map = pd.read_csv(scenario_dir / "source_schema_map.csv")
    with (scenario_dir / "scenario_manifest.json").open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    assert {"rename", "split", "merge"} <= set(source_schema_map["relationship_type"])
    assert manifest["layers_applied"] == ["L1", "L2"]
    assert [item["table"] for item in manifest["source_tables"]] == [
        "patient",
        "encounter",
        "lab_result",
        "med_order",
        "med_admin",
    ]


def test_make_noisy_dataset_writes_l1_l2_l3_artifacts(
    tmp_path: Path,
    synthea_fixture_dir: Path,
    canonical_schema: dict,
) -> None:
    enriched, term_map = _get_enriched_tables_and_term_map(synthea_fixture_dir, canonical_schema)
    input_dir = tmp_path / "canonical"
    input_dir.mkdir()
    for table_name, df in enriched.items():
        df.to_csv(input_dir / f"{table_name}.csv", index=False)

    ground_truth_dir = tmp_path / "ground_truth"
    ground_truth_dir.mkdir()
    term_map.to_csv(ground_truth_dir / "term_map.csv", index=False)

    output_dir = tmp_path / "noisy"
    l2_exit = make_noisy_dataset_main(
        [
            "--input",
            str(input_dir),
            "--output",
            str(output_dir),
            "--run-id",
            "test-run",
            "--layers",
            "L1,L2",
            "--seed",
            str(SEED),
        ]
    )
    l3_exit = make_noisy_dataset_main(
        [
            "--input",
            str(input_dir),
            "--ground-truth",
            str(ground_truth_dir),
            "--output",
            str(output_dir),
            "--run-id",
            "test-run",
            "--layers",
            "L1,L2,L3",
            "--seed",
            str(SEED),
        ]
    )

    assert l2_exit == 0
    assert l3_exit == 0

    l2_dir = output_dir / "test-run" / "L1+L2"
    l3_dir = output_dir / "test-run" / "L1+L2+L3"
    assert (l3_dir / "source_term_map.csv").exists()
    assert (l3_dir / "provenance.L1+L2+L3.csv").exists()

    l2_schema_map = pd.read_csv(l2_dir / "source_schema_map.csv")
    l3_schema_map = pd.read_csv(l3_dir / "source_schema_map.csv")
    pd.testing.assert_frame_equal(l2_schema_map, l3_schema_map)

    l2_lab = pd.read_csv(l2_dir / "L1+L2_lab_result.csv", keep_default_na=False)
    l3_lab = pd.read_csv(l3_dir / "L1+L2+L3_lab_result.csv", keep_default_na=False)
    l2_med_order = pd.read_csv(l2_dir / "L1+L2_med_order.csv", keep_default_na=False)
    l3_med_order = pd.read_csv(l3_dir / "L1+L2+L3_med_order.csv", keep_default_na=False)
    l2_med_admin = pd.read_csv(l2_dir / "L1+L2_med_admin.csv", keep_default_na=False)
    l3_med_admin = pd.read_csv(l3_dir / "L1+L2+L3_med_admin.csv", keep_default_na=False)
    source_term_map = pd.read_csv(l3_dir / "source_term_map.csv")
    with (l3_dir / "scenario_manifest.json").open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    assert list(l3_lab.columns) == list(l2_lab.columns)
    assert list(l3_med_order.columns) == list(l2_med_order.columns)
    assert list(l3_med_admin.columns) == list(l2_med_admin.columns)
    assert len(l3_lab) == len(l2_lab)
    assert len(l3_med_order) == len(l2_med_order)
    assert len(l3_med_admin) == len(l2_med_admin)
    assert not l3_lab["lab_code"].astype(str).str.startswith("LAB-").any()
    assert not l3_med_order["med_code"].astype(str).str.startswith("MED-").any()
    assert not l3_med_admin["med_code"].astype(str).str.startswith("MED-").any()
    assert {"lab_code", "lab_name", "med_code", "medication", "generic_name"} <= set(
        source_term_map["source_field"]
    )
    assert manifest["layers_applied"] == ["L1", "L2", "L3"]
    assert manifest["term_map_rows"] == len(source_term_map)


def test_make_noisy_dataset_rejects_l3_without_l1_l2(
    tmp_path: Path,
    synthea_fixture_dir: Path,
    canonical_schema: dict,
) -> None:
    enriched, term_map = _get_enriched_tables_and_term_map(synthea_fixture_dir, canonical_schema)
    input_dir = tmp_path / "canonical"
    input_dir.mkdir()
    for table_name, df in enriched.items():
        df.to_csv(input_dir / f"{table_name}.csv", index=False)

    term_map_path = tmp_path / "term_map.csv"
    term_map.to_csv(term_map_path, index=False)

    with pytest.raises(ValueError, match="only supports cumulative --layers L1,L2,L3"):
        make_noisy_dataset_main(
            [
                "--input",
                str(input_dir),
                "--term-map",
                str(term_map_path),
                "--output",
                str(tmp_path / "noisy"),
                "--run-id",
                "test-run",
                "--layers",
                "L1,L3",
                "--seed",
                str(SEED),
            ]
        )


def test_make_noisy_dataset_writes_l1_l2_l3_l4_artifacts(
    tmp_path: Path,
    synthea_fixture_dir: Path,
    canonical_schema: dict,
) -> None:
    enriched, term_map = _get_enriched_tables_and_term_map(synthea_fixture_dir, canonical_schema)
    input_dir = tmp_path / "canonical"
    input_dir.mkdir()
    for table_name, df in enriched.items():
        df.to_csv(input_dir / f"{table_name}.csv", index=False)

    ground_truth_dir = tmp_path / "ground_truth"
    ground_truth_dir.mkdir()
    term_map.to_csv(ground_truth_dir / "term_map.csv", index=False)

    output_dir = tmp_path / "noisy"
    l3_exit = make_noisy_dataset_main(
        [
            "--input",
            str(input_dir),
            "--ground-truth",
            str(ground_truth_dir),
            "--output",
            str(output_dir),
            "--run-id",
            "test-run",
            "--layers",
            "L1,L2,L3",
            "--seed",
            str(SEED),
        ]
    )
    l4_exit = make_noisy_dataset_main(
        [
            "--input",
            str(input_dir),
            "--ground-truth",
            str(ground_truth_dir),
            "--output",
            str(output_dir),
            "--run-id",
            "test-run",
            "--layers",
            "L1,L2,L3,L4",
            "--seed",
            str(SEED),
        ]
    )

    assert l3_exit == 0
    assert l4_exit == 0

    l3_dir = output_dir / "test-run" / "L1+L2+L3"
    l4_dir = output_dir / "test-run" / "L1+L2+L3+L4"

    assert (l4_dir / "provenance.L1+L2+L3+L4.csv").exists()
    assert (l4_dir / "source_schema_map.csv").exists()
    assert (l4_dir / "source_term_map.csv").exists()
    assert (l4_dir / "transform_map.scenario.csv").exists()
    assert (l4_dir / "attainable_mask.scenario.csv").exists()
    assert (l4_dir / "scenario_manifest.json").exists()

    l3_schema_map = pd.read_csv(l3_dir / "source_schema_map.csv")
    l4_schema_map = pd.read_csv(l4_dir / "source_schema_map.csv")
    l3_term_map = pd.read_csv(l3_dir / "source_term_map.csv")
    l4_term_map = pd.read_csv(l4_dir / "source_term_map.csv")
    l4_transform_map = pd.read_csv(l4_dir / "transform_map.scenario.csv")
    l4_attainability_map = pd.read_csv(l4_dir / "attainable_mask.scenario.csv")
    with (l4_dir / "scenario_manifest.json").open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    pd.testing.assert_frame_equal(l3_schema_map, l4_schema_map)
    pd.testing.assert_frame_equal(
        l3_term_map.drop(columns=["scenario_id"]),
        l4_term_map.drop(columns=["scenario_id"]),
    )
    assert l4_transform_map.empty
    assert l4_attainability_map.empty
    assert manifest["layers_applied"] == ["L1", "L2", "L3", "L4"]
    assert manifest["transform_map_rows"] == 0
    assert manifest["value_rule_ids"] == []
    assert manifest["attainability_rows"] == 0
    assert manifest["l4_attainable_rows"] == 0
    assert manifest["l4_unattainable_rows"] == 0
    assert manifest["l4_unattainable_reason_counts"] == {}
    assert manifest["l4_eligible_lab_rows"] == 0
    assert manifest["l4_scale_rows"] == 0
    assert manifest["l4_unit_alias_rows"] == 0
    assert manifest["l4_raw_numeric_rows"] == 0
    assert manifest["l4_raw_comparator_rows"] == 0

    for name in ["patient", "encounter", "lab_result", "med_order", "med_admin"]:
        l3_df = pd.read_csv(l3_dir / f"L1+L2+L3_{name}.csv", keep_default_na=False)
        l4_df = pd.read_csv(l4_dir / f"L1+L2+L3+L4_{name}.csv", keep_default_na=False)
        assert len(l4_df) == len(l3_df)
        assert list(l4_df.columns) == list(l3_df.columns)
        pd.testing.assert_frame_equal(l4_df, l3_df)


def test_make_noisy_dataset_rejects_non_cumulative_l4(
    tmp_path: Path,
    synthea_fixture_dir: Path,
    canonical_schema: dict,
) -> None:
    enriched, term_map = _get_enriched_tables_and_term_map(synthea_fixture_dir, canonical_schema)
    input_dir = tmp_path / "canonical"
    input_dir.mkdir()
    for table_name, df in enriched.items():
        df.to_csv(input_dir / f"{table_name}.csv", index=False)

    term_map_path = tmp_path / "term_map.csv"
    term_map.to_csv(term_map_path, index=False)

    with pytest.raises(ValueError, match="only supports cumulative --layers L1,L2,L3,L4"):
        make_noisy_dataset_main(
            [
                "--input",
                str(input_dir),
                "--term-map",
                str(term_map_path),
                "--output",
                str(tmp_path / "noisy"),
                "--run-id",
                "test-run",
                "--layers",
                "L1,L2,L4",
                "--seed",
                str(SEED),
            ]
        )


def test_make_noisy_dataset_writes_l1_l2_l3_l4_l5_artifacts(
    tmp_path: Path,
    synthea_fixture_dir: Path,
    canonical_schema: dict,
) -> None:
    enriched, term_map = _get_enriched_tables_and_term_map(synthea_fixture_dir, canonical_schema)
    input_dir = tmp_path / "canonical"
    input_dir.mkdir()
    for table_name, df in enriched.items():
        df.to_csv(input_dir / f"{table_name}.csv", index=False)

    ground_truth_dir = tmp_path / "ground_truth"
    ground_truth_dir.mkdir()
    term_map.to_csv(ground_truth_dir / "term_map.csv", index=False)

    output_dir = tmp_path / "noisy"
    l4_exit = make_noisy_dataset_main(
        [
            "--input",
            str(input_dir),
            "--ground-truth",
            str(ground_truth_dir),
            "--output",
            str(output_dir),
            "--run-id",
            "test-run",
            "--layers",
            "L1,L2,L3,L4",
            "--seed",
            str(SEED),
        ]
    )
    l5_exit = make_noisy_dataset_main(
        [
            "--input",
            str(input_dir),
            "--ground-truth",
            str(ground_truth_dir),
            "--output",
            str(output_dir),
            "--run-id",
            "test-run",
            "--layers",
            "L1,L2,L3,L4,L5",
            "--seed",
            str(SEED),
        ]
    )

    assert l4_exit == 0
    assert l5_exit == 0

    l4_dir = output_dir / "test-run" / "L1+L2+L3+L4"
    l5_dir = output_dir / "test-run" / "L1+L2+L3+L4+L5"

    assert (l5_dir / "provenance.L1+L2+L3+L4+L5.csv").exists()
    assert (l5_dir / "source_schema_map.csv").exists()
    assert (l5_dir / "source_term_map.csv").exists()
    assert (l5_dir / "transform_map.scenario.csv").exists()
    assert (l5_dir / "attainable_mask.scenario.csv").exists()
    assert (l5_dir / "scenario_manifest.json").exists()

    l4_schema_map = pd.read_csv(l4_dir / "source_schema_map.csv")
    l5_schema_map = pd.read_csv(l5_dir / "source_schema_map.csv")
    l4_term_map = pd.read_csv(l4_dir / "source_term_map.csv")
    l5_term_map = pd.read_csv(l5_dir / "source_term_map.csv")
    l4_attainability_map = pd.read_csv(l4_dir / "attainable_mask.scenario.csv")
    l5_attainability_map = pd.read_csv(l5_dir / "attainable_mask.scenario.csv")
    l5_transform_map = pd.read_csv(l5_dir / "transform_map.scenario.csv")
    l5_provenance = pd.read_csv(
        l5_dir / "provenance.L1+L2+L3+L4+L5.csv",
        keep_default_na=False,
    )
    with (l5_dir / "scenario_manifest.json").open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    pd.testing.assert_frame_equal(l4_schema_map, l5_schema_map)
    pd.testing.assert_frame_equal(
        l4_term_map.drop(columns=["scenario_id"]),
        l5_term_map.drop(columns=["scenario_id"]),
    )
    pd.testing.assert_frame_equal(l4_attainability_map, l5_attainability_map)

    assert manifest["layers_applied"] == ["L1", "L2", "L3", "L4", "L5"]
    assert manifest["scenario_transform_rule_rows"] == len(l5_transform_map)
    assert set(manifest["temporal_rule_ids"]) == {
        "measurement_result_reporting_lag",
        "measurement_result_time_partial",
        "drug_order_entry_lag",
        "drug_order_time_partial",
    }
    assert manifest["l5_measurement_rows"] > 0
    assert manifest["l5_drug_exposure_rows"] > 0
    assert manifest["l5_secondary_offset_rows"] > 0
    assert manifest["l5_secondary_time_redaction_rows"] > 0
    assert manifest["transform_map_rows"] <= manifest["scenario_transform_rule_rows"]
    assert set(l5_transform_map["rule_id"]) >= set(manifest["temporal_rule_ids"])

    for name in ["patient", "encounter", "lab_result", "med_order", "med_admin"]:
        l4_df = pd.read_csv(l4_dir / f"L1+L2+L3+L4_{name}.csv", keep_default_na=False)
        l5_df = pd.read_csv(l5_dir / f"L1+L2+L3+L4+L5_{name}.csv", keep_default_na=False)
        assert len(l5_df) == len(l4_df)
        assert list(l5_df.columns) == list(l4_df.columns)

    l4_lab = pd.read_csv(l4_dir / "L1+L2+L3+L4_lab_result.csv", keep_default_na=False)
    l5_lab = pd.read_csv(l5_dir / "L1+L2+L3+L4+L5_lab_result.csv", keep_default_na=False)
    l4_med = pd.read_csv(l4_dir / "L1+L2+L3+L4_med_order.csv", keep_default_na=False)
    l5_med = pd.read_csv(l5_dir / "L1+L2+L3+L4+L5_med_order.csv", keep_default_na=False)
    lab_sentinel = {
        json.loads(params_json)["sentinel"]
        for params_json in l5_provenance.loc[
            (l5_provenance["layer"] == "L1")
            & (l5_provenance["operator_id"] == "null_sentinel")
            & (l5_provenance["source_table"] == "canonical_lab_result"),
            "params_json",
        ]
    }
    med_sentinel = {
        json.loads(params_json)["sentinel"]
        for params_json in l5_provenance.loc[
            (l5_provenance["layer"] == "L1")
            & (l5_provenance["operator_id"] == "null_sentinel")
            & (l5_provenance["source_table"] == "canonical_med_order"),
            "params_json",
        ]
    }

    assert len(lab_sentinel) == 1
    assert len(med_sentinel) == 1
    assert not l4_lab[["result_date", "result_time"]].equals(l5_lab[["result_date", "result_time"]])
    assert not l4_med[["order_date", "order_time"]].equals(l5_med[["order_date", "order_time"]])
    assert set(
        l5_lab.loc[l4_lab["result_time"] != l5_lab["result_time"], "result_time"]
    ) == lab_sentinel
    assert set(
        l5_med.loc[l4_med["order_time"] != l5_med["order_time"], "order_time"]
    ) == med_sentinel


def test_make_noisy_dataset_rejects_non_cumulative_l5(
    tmp_path: Path,
    synthea_fixture_dir: Path,
    canonical_schema: dict,
) -> None:
    enriched, term_map = _get_enriched_tables_and_term_map(synthea_fixture_dir, canonical_schema)
    input_dir = tmp_path / "canonical"
    input_dir.mkdir()
    for table_name, df in enriched.items():
        df.to_csv(input_dir / f"{table_name}.csv", index=False)

    term_map_path = tmp_path / "term_map.csv"
    term_map.to_csv(term_map_path, index=False)

    with pytest.raises(ValueError, match="only supports cumulative --layers L1,L2,L3,L4,L5"):
        make_noisy_dataset_main(
            [
                "--input",
                str(input_dir),
                "--term-map",
                str(term_map_path),
                "--output",
                str(tmp_path / "noisy"),
                "--run-id",
                "test-run",
                "--layers",
                "L1,L2,L3,L5",
                "--seed",
                str(SEED),
            ]
        )


@pytest.mark.skipif(
    not (EXPANDED_DIR / "csv").exists(),
    reason="Expanded Synthea fixtures not generated locally",
)
def test_l1_expanded_structural_invariants(canonical_schema: dict) -> None:
    enriched = _get_enriched_tables(EXPANDED_DIR, canonical_schema)
    recipe = load_layer_recipes("configs/perturbations/layer_recipes.yaml")
    rng = np.random.default_rng(SEED)

    perturbed, prov = apply_layer(
        enriched,
        layer_id="L1",
        recipe=recipe,
        rng=rng,
        schema=canonical_schema,
        scenario_id=SCENARIO,
        seed=SEED,
    )

    for name in enriched:
        assert len(perturbed[name]) == len(enriched[name])
        assert set(perturbed[name].columns) == set(enriched[name].columns)

    assert len(prov) > 0
    assert prov["seed"].eq(SEED).all()
    assert not prov[prov["operator_id"] == "null_sentinel"]["reversible"].any()
    assert prov[prov["operator_id"] != "null_sentinel"]["reversible"].all()

    # Expanded fixture should have substantial provenance
    assert len(prov) >= 10, f"Expected >=10 provenance rows, got {len(prov)}"


@pytest.mark.skipif(
    not (EXPANDED_DIR / "csv").exists(),
    reason="Expanded Synthea fixtures not generated locally",
)
def test_make_noisy_dataset_writes_expanded_l1_l2_l3_l4_counts(
    tmp_path: Path,
    canonical_schema: dict,
) -> None:
    enriched, term_map = _get_enriched_tables_and_term_map(EXPANDED_DIR, canonical_schema)
    input_dir = tmp_path / "canonical"
    input_dir.mkdir()
    for table_name, df in enriched.items():
        df.to_csv(input_dir / f"{table_name}.csv", index=False)

    ground_truth_dir = tmp_path / "ground_truth"
    ground_truth_dir.mkdir()
    term_map.to_csv(ground_truth_dir / "term_map.csv", index=False)

    output_dir = tmp_path / "noisy"
    exit_code = make_noisy_dataset_main(
        [
            "--input",
            str(input_dir),
            "--ground-truth",
            str(ground_truth_dir),
            "--output",
            str(output_dir),
            "--run-id",
            "expanded-run",
            "--layers",
            "L1,L2,L3,L4",
            "--seed",
            str(SEED),
        ]
    )

    assert exit_code == 0

    scenario_dir = output_dir / "expanded-run" / "L1+L2+L3+L4"
    patient = pd.read_csv(scenario_dir / "L1+L2+L3+L4_patient.csv", keep_default_na=False)
    encounter = pd.read_csv(scenario_dir / "L1+L2+L3+L4_encounter.csv", keep_default_na=False)
    lab = pd.read_csv(scenario_dir / "L1+L2+L3+L4_lab_result.csv", keep_default_na=False)
    med_order = pd.read_csv(scenario_dir / "L1+L2+L3+L4_med_order.csv", keep_default_na=False)
    med_admin = pd.read_csv(scenario_dir / "L1+L2+L3+L4_med_admin.csv", keep_default_na=False)
    transform_map = pd.read_csv(scenario_dir / "transform_map.scenario.csv")
    attainability_map = pd.read_csv(scenario_dir / "attainable_mask.scenario.csv")
    with (scenario_dir / "scenario_manifest.json").open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    assert len(patient) == 52
    assert len(encounter) == 390
    assert len(lab) == 1222
    assert len(med_order) == 213
    assert len(med_admin) == 6450
    assert manifest["attainability_rows"] == 362
    assert manifest["l4_attainable_rows"] == 323
    assert manifest["l4_unattainable_rows"] == 39
    assert manifest["l4_unattainable_reason_counts"] == {"blacklisted_standard_code": 39}
    assert manifest["l4_eligible_lab_rows"] == 323
    assert manifest["l4_scale_rows"] == 140
    assert manifest["l4_unit_alias_rows"] == 183
    assert manifest["l4_raw_numeric_rows"] == 306
    assert manifest["l4_raw_comparator_rows"] == 14
    assert len(transform_map) == 9
    assert len(attainability_map) == 362
    assert int(attainability_map["attainable"].sum()) == 323
    assert len(attainability_map[~attainability_map["attainable"]]) == 39
