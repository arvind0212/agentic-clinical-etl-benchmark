from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from src.eval.saved_run import score_saved_run
from src.export.omop_exporter import export_omop
from src.fabricator.enrichment import enrich_dataset, load_enrichment_rules
from src.fabricator.synthea_converter import convert_synthea_csv_dir
from src.ground_truth.term_map import build_term_map


def _load_target_config() -> dict:
    path = Path("configs/generator/target_schemas.yaml")
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def test_score_drug_exposure_run_with_fixture_backed_truth(
    tmp_path: Path,
    synthea_fixture_dir: Path,
    canonical_schema: dict,
) -> None:
    csv_dir = synthea_fixture_dir / "csv"
    dataset = convert_synthea_csv_dir(csv_dir, schema=canonical_schema, strict=True)

    rules = load_enrichment_rules(Path("configs/generator/enrichment_rules.yaml"))
    enriched = enrich_dataset(
        dataset.tables,
        dataset.code_maps,
        rules=rules,
        schema=canonical_schema,
        seed=42,
    )

    config = _load_target_config()
    omop_tables = export_omop(enriched, config["omop"])

    benchmark_run_id = "fixture-benchmark"
    target_root = tmp_path / "target"
    canonical_root = tmp_path / "canonical"
    truth_dir = target_root / benchmark_run_id / "omop"
    canonical_dir = canonical_root / benchmark_run_id
    noisy_dir = tmp_path / "noisy" / benchmark_run_id / "L1+L2+L3"
    truth_dir.mkdir(parents=True, exist_ok=True)
    canonical_dir.mkdir(parents=True, exist_ok=True)
    noisy_dir.mkdir(parents=True, exist_ok=True)

    for name, df in omop_tables.items():
        df.to_csv(truth_dir / f"{name}.csv", index=False)
    enriched["canonical_med_order"].to_csv(canonical_dir / "canonical_med_order.csv", index=False)
    term_map = build_term_map(enriched, dataset.code_maps)

    agent_output_dir = tmp_path / "agent_output" / "fixture-run"
    mapping_spec_dir = agent_output_dir / "mapping_specs"
    agent_output_dir.mkdir(parents=True, exist_ok=True)
    mapping_spec_dir.mkdir(parents=True, exist_ok=True)

    agent_df = omop_tables["drug_exposure"].copy()
    canonical_med_order = enriched["canonical_med_order"].reset_index(drop=True)
    stop_missing = canonical_med_order["stop_datetime"].fillna("").astype(str).str.strip() == ""
    has_days_supply = pd.to_numeric(canonical_med_order["days_supply"], errors="coerce").notna()
    candidate_index = canonical_med_order.index[stop_missing & has_days_supply][0]
    start_date = (
        pd.to_datetime(canonical_med_order.loc[candidate_index, "start_datetime"], utc=True)
        .date()
        .isoformat()
    )
    agent_df.loc[candidate_index, "drug_exposure_end_date"] = start_date
    start_dt_index = canonical_med_order.index[0]
    start_dt = pd.to_datetime(
        canonical_med_order.loc[start_dt_index, "start_datetime"],
        utc=True,
    )
    agent_df.loc[start_dt_index, "drug_exposure_start_datetime"] = (
        start_dt.floor("min").strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    end_dt_index = canonical_med_order.index[
        canonical_med_order["stop_datetime"].fillna("").astype(str).str.strip() != ""
    ][0]
    end_dt = pd.to_datetime(
        canonical_med_order.loc[end_dt_index, "stop_datetime"],
        utc=True,
    )
    agent_df.loc[end_dt_index, "drug_exposure_end_datetime"] = (
        end_dt.floor("min").strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    matching_generic = canonical_med_order["generic_name"] == canonical_med_order.loc[candidate_index, "generic_name"]
    agent_df.loc[matching_generic, "drug_source_value"] = "5487"
    agent_df.loc[candidate_index, "route_source_value"] = "by mouth"
    agent_df.loc[candidate_index, "sig"] = str(agent_df.loc[candidate_index, "sig"]).replace("QD", "daily")

    agent_df.to_csv(agent_output_dir / "drug_exposure.csv", index=False)
    canonical_med_order.rename(
        columns={
            "drug_code": "med_code",
            "drug_name": "medication",
        }
    ).loc[:, ["med_order_id", "med_code", "medication", "generic_name"]].to_csv(
        noisy_dir / "L1+L2+L3_med_order.csv",
        index=False,
    )
    standard_code = (
        term_map.loc[
            term_map["local_code"] == canonical_med_order.loc[candidate_index, "drug_code"],
            "standard_code",
        ]
        .iloc[0]
    )
    pd.DataFrame(
        [
            {
                "scenario_id": f"{benchmark_run_id}_L1+L2+L3",
                "source_table": "med_order",
                "source_field": "generic_name",
                "source_value_type": "name",
                "source_value": canonical_med_order.loc[candidate_index, "generic_name"],
                "source_code_system": "",
                "canonical_table": "canonical_med_order",
                "canonical_code_field": "drug_code",
                "canonical_local_code": canonical_med_order.loc[candidate_index, "drug_code"],
                "canonical_display_name": canonical_med_order.loc[candidate_index, "drug_name"],
                "standard_code": standard_code,
                "standard_system": "RxNorm",
                "item_type": "med",
                "relationship_type": "ingredient_alias",
                "reversible": True,
                "classification_hint": "",
                "accepted_alternate_codes": "5487",
                "notes": "fixture review row",
            }
        ]
    ).to_csv(noisy_dir / "source_term_map.csv", index=False)
    (mapping_spec_dir / "drug_exposure_spec.json").write_text(
        json.dumps(
            {
                "null_sentinels": [],
                "column_mappings": [],
                "concept_entries": [
                    {
                        "concept_name": "Hydrochlorothiazide",
                        "concept_code": "5487",
                    }
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (agent_output_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "benchmark_run_id": benchmark_run_id,
                "target_table": "drug_exposure",
                "source_file": str(noisy_dir / "L1+L2+L3_med_order.csv"),
                "spec_file": str(mapping_spec_dir / "drug_exposure_spec.json"),
                "output_dir": str(agent_output_dir),
                "run_id": "fixture-run",
            }
        ),
        encoding="utf-8",
    )

    result = score_saved_run(
        agent_output_dir=agent_output_dir,
        target_root=target_root,
        canonical_root=canonical_root,
    )

    artifact_dir = agent_output_dir / "evaluation" / "drug_exposure"
    assert (artifact_dir / "metrics.json").exists()
    assert (artifact_dir / "field_diffs.csv").exists()
    assert (artifact_dir / "exceptions_applied.csv").exists()
    assert (artifact_dir / "axis_metrics.json").exists()
    assert (artifact_dir / "dose_quantity_diffs.csv").exists()
    assert (artifact_dir / "route_axis_diffs.csv").exists()
    assert (artifact_dir / "terminology_review.json").exists()
    assert (artifact_dir / "terminology_diffs.csv").exists()

    assert result["metrics"]["row_count_expected"] == len(omop_tables["drug_exposure"])
    assert result["metrics"]["row_count_actual"] == len(agent_df)
    assert result["metrics"]["accepted_match_rate"] < 1.0
    assert result["metrics"]["fields"]["drug_exposure_end_date"]["exception_matches"] == 1
    assert (
        result["metrics"]["fields"]["drug_exposure_start_datetime"]["mismatches"] == 0
    )
    assert result["metrics"]["fields"]["drug_exposure_end_datetime"]["mismatches"] == 0

    persisted_metadata = json.loads(
        (agent_output_dir / "run_metadata.json").read_text(encoding="utf-8")
    )
    assert persisted_metadata["benchmark_run_id"] == benchmark_run_id
    assert persisted_metadata["evaluation"]["drug_exposure"]["metrics_path"] == str(
        artifact_dir / "metrics.json"
    )
    assert persisted_metadata["evaluation"]["drug_exposure"]["axis_metrics_path"] == str(
        artifact_dir / "axis_metrics.json"
    )
    assert persisted_metadata["evaluation"]["drug_exposure"]["dose_quantity_diffs_path"] == str(
        artifact_dir / "dose_quantity_diffs.csv"
    )
    assert persisted_metadata["evaluation"]["drug_exposure"]["route_axis_diffs_path"] == str(
        artifact_dir / "route_axis_diffs.csv"
    )
    assert persisted_metadata["evaluation"]["drug_exposure"]["terminology_review_path"] == str(
        artifact_dir / "terminology_review.json"
    )

    diffs = pd.read_csv(artifact_dir / "field_diffs.csv")
    exceptions = pd.read_csv(artifact_dir / "exceptions_applied.csv")
    route_diffs = pd.read_csv(artifact_dir / "route_axis_diffs.csv")
    terminology_diffs = pd.read_csv(artifact_dir / "terminology_diffs.csv")
    with (artifact_dir / "metrics.json").open("r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    with (artifact_dir / "axis_metrics.json").open("r", encoding="utf-8") as handle:
        axis_metrics = json.load(handle)

    assert "exception_match" in set(diffs["outcome"])
    assert set(exceptions["rule_id"]) == {
        "drug_exposure_end_date_from_start_date_when_stop_missing"
    }
    assert metrics["exact_match_rate"] < metrics["accepted_match_rate"]
    assert (
        metrics["fields"]["drug_exposure_start_datetime"]["comparison_mode"]
        == "datetime_minute_exact"
    )
    assert (
        metrics["fields"]["drug_exposure_end_datetime"]["comparison_mode"]
        == "datetime_minute_exact"
    )
    assert axis_metrics["dose_quantity_axis"]["status"] == "supplemental_semantic_axis"
    assert axis_metrics["route_axis"]["semantic_equivalent_rows"] == 1
    assert axis_metrics["terminology_axis"]["classification_counts"]["acceptable_alternate"] == 1
    assert route_diffs.loc[0, "outcome"] == "semantic_equivalent"
    assert terminology_diffs.loc[0, "classification"] == "acceptable_alternate"
