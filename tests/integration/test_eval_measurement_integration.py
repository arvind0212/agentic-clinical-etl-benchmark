from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from src.eval.saved_run import score_saved_run
from src.export.export_helpers import build_surrogate_map
from src.export.omop_exporter import export_omop
from src.fabricator.enrichment import enrich_dataset, load_enrichment_rules
from src.fabricator.synthea_converter import convert_synthea_csv_dir
from src.ground_truth.term_map import build_term_map


def _load_target_config() -> dict:
    with Path("configs/generator/target_schemas.yaml").open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def test_score_measurement_run_fixture_backed(
    tmp_path: Path,
    synthea_fixture_dir: Path,
    canonical_schema: dict,
) -> None:
    csv_dir = synthea_fixture_dir / "csv"
    ds = convert_synthea_csv_dir(csv_dir, schema=canonical_schema, strict=True)
    rules = load_enrichment_rules(Path("configs/generator/enrichment_rules.yaml"))
    enriched = enrich_dataset(
        ds.tables,
        ds.code_maps,
        rules=rules,
        schema=canonical_schema,
        seed=42,
    )
    enriched = {name: df.copy() for name, df in enriched.items()}
    lab_df = enriched["canonical_lab_result"]
    candidate_index = lab_df.sort_values("lab_result_id", kind="mergesort").index[0]
    result_dt = pd.to_datetime(lab_df.loc[candidate_index, "result_datetime"], utc=True)
    lab_df.loc[candidate_index, "collection_datetime"] = (
        result_dt + pd.Timedelta(days=1)
    ).strftime("%Y-%m-%dT%H:%M:%SZ")
    term_map = build_term_map(enriched, ds.code_maps)
    omop = export_omop(enriched, _load_target_config()["omop"])

    benchmark_run_id = "fixture-run"
    data_root = tmp_path / "data"
    canonical_dir = data_root / "canonical" / benchmark_run_id
    ground_truth_dir = data_root / "ground_truth" / benchmark_run_id
    target_dir = data_root / "target" / benchmark_run_id / "omop"
    noisy_dir = data_root / "noisy" / benchmark_run_id / "L1+L2"
    agent_output_dir = tmp_path / "agent_output" / "run-1"
    mapping_spec_dir = agent_output_dir / "mapping_specs"

    canonical_dir.mkdir(parents=True)
    ground_truth_dir.mkdir(parents=True)
    target_dir.mkdir(parents=True)
    noisy_dir.mkdir(parents=True)
    agent_output_dir.mkdir(parents=True)
    mapping_spec_dir.mkdir(parents=True)

    enriched["canonical_lab_result"].to_csv(
        canonical_dir / "canonical_lab_result.csv",
        index=False,
    )
    term_map.to_csv(ground_truth_dir / "term_map.csv", index=False)
    omop["measurement"].to_csv(target_dir / "measurement.csv", index=False)
    omop["person"].to_csv(target_dir / "person.csv", index=False)
    omop["visit_occurrence"].to_csv(target_dir / "visit_occurrence.csv", index=False)
    enriched["canonical_lab_result"].rename(
        columns={"test_name": "lab_name", "test_code": "lab_code"}
    ).loc[:, ["lab_result_id", "lab_name", "lab_code"]].to_csv(
        noisy_dir / "L1+L2_lab_result.csv",
        index=False,
    )

    agent_df = omop["measurement"].astype(str).copy()
    canonical_row = enriched["canonical_lab_result"].loc[candidate_index]
    lab_map = build_surrogate_map(enriched["canonical_lab_result"]["lab_result_id"])
    measurement_id = lab_map[canonical_row["lab_result_id"]]
    row_mask = agent_df["measurement_id"] == str(measurement_id)
    agent_df.loc[row_mask, "measurement_datetime"] = canonical_row["result_datetime"]
    agent_df.loc[row_mask, "measurement_date"] = canonical_row["result_datetime"].split("T", 1)[0]
    agent_df.loc[row_mask, "unit_source_value"] = "  " + str(
        agent_df.loc[row_mask, "unit_source_value"].iloc[0]
    ).upper() + "  "
    agent_df.loc[row_mask, "value_as_number"] = (
        agent_df.loc[row_mask, "value_as_number"].iloc[0] + "00"
    )

    standard_code = (
        term_map.loc[
            term_map["local_code"] == canonical_row["test_code"],
            "standard_code",
        ]
        .iloc[0]
    )
    agent_df.loc[row_mask, "measurement_source_value"] = standard_code

    removed_pk = str(agent_df["measurement_id"].iloc[-1])
    agent_df = agent_df[agent_df["measurement_id"] != removed_pk].copy()
    unexpected_row = agent_df.iloc[0].copy()
    unexpected_row["measurement_id"] = "9999"
    agent_df = pd.concat([agent_df, unexpected_row.to_frame().T], ignore_index=True)
    agent_df.to_csv(agent_output_dir / "measurement.csv", index=False)
    with (mapping_spec_dir / "measurement_spec.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "null_sentinels": [],
                "column_mappings": [],
                "concept_entries": [],
            },
            handle,
            indent=2,
        )
        handle.write("\n")

    run_metadata = {
        "architecture": "a",
        "run_id": "agent-run",
        "benchmark_run_id": benchmark_run_id,
        "target_table": "measurement",
        "source_file": str(noisy_dir / "L1+L2_lab_result.csv"),
        "output_dir": str(agent_output_dir),
        "status": "ok",
    }
    with (agent_output_dir / "run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(run_metadata, handle, indent=2)
        handle.write("\n")

    def judge_responder(request) -> dict:
        return {
            "schema_version": "1.0",
            "run": {
                "benchmark_run_id": benchmark_run_id,
                "agent_run_id": "agent-run",
                "target_table": "measurement",
                "agent_output_dir": str(agent_output_dir),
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
                "confidence": "medium",
                "summary": "The deterministic score is supported by the reviewed artifacts.",
            },
            "summary": {
                "finding_counts": {
                    "agent_failures": 0,
                    "harness_failures": 0,
                    "shared_failures": 0,
                    "ambiguous_failures": 0,
                    "benchmark_reference_differences": 0,
                    "review_only_differences": 0,
                },
                "notes": [
                    "This stubbed review verifies artifact wiring only; it does "
                    "not rescore the run."
                ],
            },
            "findings": [
                {
                    "id": "F001",
                    "severity": "info",
                    "finding_kind": "observation",
                    "failure_category": None,
                    "affected_table": "measurement",
                    "affected_fields": ["measurement_datetime"],
                    "affected_pks": [str(measurement_id)],
                    "evidence": [
                        {
                            "artifact": "field_diffs.csv",
                            "locator": f"pk={measurement_id}, field=measurement_datetime",
                            "detail": "An accepted exception was present in the "
                            "deterministic diff artifact.",
                        }
                    ],
                    "official_metric_effect": "none",
                    "summary": "The judge review observed the scored exception "
                    "without changing the official metrics.",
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
                    "owner": "benchmark",
                    "priority": "low",
                    "action": "Keep judge review as a non-scoring audit artifact.",
                }
            ],
        }

    result = score_saved_run(
        agent_output_dir,
        target_root=data_root / "target",
        canonical_root=data_root / "canonical",
        ground_truth_root=data_root / "ground_truth",
        judge_responder=judge_responder,
    )
    metrics = result["metrics"]

    assert metrics["row_count_expected"] == len(omop["measurement"])
    assert metrics["row_count_actual"] == len(agent_df)
    assert metrics["missing_pk_count"] == 1
    assert metrics["unexpected_pk_count"] == 1
    assert metrics["fields"]["measurement_datetime"]["exception_matches"] == 1
    assert metrics["fields"]["measurement_date"]["exception_matches"] == 1
    assert metrics["fields"]["measurement_source_value"]["status"] == "review_only"
    assert metrics["accepted_match_rate"] > metrics["exact_match_rate"]

    evaluation_dir = agent_output_dir / "evaluation" / "measurement"
    assert (evaluation_dir / "metrics.json").exists()
    assert (evaluation_dir / "field_diffs.csv").exists()
    assert (evaluation_dir / "exceptions_applied.csv").exists()
    assert (evaluation_dir / "axis_metrics.json").exists()
    assert (evaluation_dir / "unit_axis_diffs.csv").exists()
    assert (evaluation_dir / "terminology_review.json").exists()
    assert (evaluation_dir / "terminology_diffs.csv").exists()
    assert (evaluation_dir / "judge_review.json").exists()

    persisted_metadata = json.loads(
        (agent_output_dir / "run_metadata.json").read_text(encoding="utf-8")
    )
    assert persisted_metadata["benchmark_run_id"] == benchmark_run_id
    assert persisted_metadata["evaluation"]["measurement"]["metrics_path"] == str(
        evaluation_dir / "metrics.json"
    )
    assert persisted_metadata["evaluation"]["measurement"]["axis_metrics_path"] == str(
        evaluation_dir / "axis_metrics.json"
    )
    assert persisted_metadata["evaluation"]["measurement"]["terminology_review_path"] == str(
        evaluation_dir / "terminology_review.json"
    )

    with (evaluation_dir / "axis_metrics.json").open("r", encoding="utf-8") as handle:
        axis_metrics = json.load(handle)
    assert axis_metrics["pk_fk_axis"]["status"] == "official_scored_axis"
    assert axis_metrics["unit_value_axis"]["status"] == "supplemental_semantic_axis"
    assert axis_metrics["terminology_axis"]["status"] == "supplemental_review_only"

    diffs = pd.read_csv(evaluation_dir / "field_diffs.csv", keep_default_na=False)
    assert "exception_match" in set(diffs["outcome"])
    assert "missing_truth_row" in set(diffs["outcome"])
    assert "unexpected_row" in set(diffs["outcome"])

    exception_rows = pd.read_csv(
        evaluation_dir / "exceptions_applied.csv",
        keep_default_na=False,
    )
    assert set(exception_rows["rule_id"]) == {
        "measurement_datetime_from_result_datetime",
        "measurement_date_from_result_datetime",
    }

    with (evaluation_dir / "judge_review.json").open("r", encoding="utf-8") as handle:
        judge_review = json.load(handle)
    with (evaluation_dir / "metrics.json").open("r", encoding="utf-8") as handle:
        persisted_metrics = json.load(handle)

    assert judge_review["metric_change_prohibition"]["official_metrics_changed"] is False
    assert (
        judge_review["official_score"]["metric_snapshot"]["accepted_match_rate"]
        == metrics["accepted_match_rate"]
    )
    assert persisted_metrics == metrics


def test_score_measurement_run_promotes_semantic_unit_matches_into_official_acceptance(
    tmp_path: Path,
) -> None:
    benchmark_run_id = "measurement-semantic"
    target_root = tmp_path / "target"
    canonical_root = tmp_path / "canonical"
    ground_truth_root = tmp_path / "ground_truth"
    truth_dir = target_root / benchmark_run_id / "omop"
    canonical_dir = canonical_root / benchmark_run_id
    ground_truth_dir = ground_truth_root / benchmark_run_id
    agent_output_dir = tmp_path / "agent_output" / "measurement-semantic-run"

    truth_dir.mkdir(parents=True, exist_ok=True)
    canonical_dir.mkdir(parents=True, exist_ok=True)
    ground_truth_dir.mkdir(parents=True, exist_ok=True)
    agent_output_dir.mkdir(parents=True, exist_ok=True)

    truth_measurement = pd.DataFrame(
        [
            {
                "measurement_id": "1",
                "person_id": "1",
                "measurement_concept_id": "0",
                "measurement_date": "2023-01-15",
                "measurement_datetime": "2023-01-15T10:00:00Z",
                "measurement_type_concept_id": "32817",
                "value_as_number": "9.3",
                "unit_source_value": "10*3/uL",
                "range_low": "4.5",
                "range_high": "11.0",
                "measurement_source_value": "WBC, WB",
                "value_source_value": "9.3",
                "visit_occurrence_id": "1",
            }
        ]
    )
    truth_measurement.to_csv(truth_dir / "measurement.csv", index=False)
    pd.DataFrame([{"person_id": "1"}]).to_csv(truth_dir / "person.csv", index=False)
    pd.DataFrame([{"visit_occurrence_id": "1"}]).to_csv(
        truth_dir / "visit_occurrence.csv",
        index=False,
    )

    pd.DataFrame(
        [
            {
                "lab_result_id": "LABR-000001",
                "patient_id": "PAT-000001",
                "encounter_id": "ENC-000001",
                "test_code": "LAB-000001",
                "test_name": "WBC, WB",
                "result_datetime": "2023-01-15T10:00:00Z",
                "collection_datetime": "2023-01-15T09:55:00Z",
            }
        ]
    ).to_csv(canonical_dir / "canonical_lab_result.csv", index=False)

    pd.DataFrame(
        [
            {
                "local_code": "LAB-000001",
                "local_name": "WBC, WB",
                "standard_code": "6690-2",
                "standard_system": "LOINC",
                "item_type": "lab",
            }
        ]
    ).to_csv(ground_truth_dir / "term_map.csv", index=False)

    pd.DataFrame(
        [
            {
                "measurement_id": "1",
                "person_id": "1",
                "measurement_concept_id": "0",
                "measurement_date": "2023-01-15",
                "measurement_datetime": "2023-01-15T10:00:00Z",
                "measurement_type_concept_id": "32817",
                "value_as_number": "9.3",
                "unit_source_value": "10^9/L",
                "range_low": "4.5",
                "range_high": "11.0",
                "measurement_source_value": "WBC, WB",
                "value_source_value": "9.3 10^9/L",
                "visit_occurrence_id": "1",
            }
        ]
    ).to_csv(agent_output_dir / "measurement.csv", index=False)

    (agent_output_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "benchmark_run_id": benchmark_run_id,
                "target_table": "measurement",
                "output_dir": str(agent_output_dir),
                "run_id": "measurement-semantic-run",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    result = score_saved_run(
        agent_output_dir,
        target_root=target_root,
        canonical_root=canonical_root,
        ground_truth_root=ground_truth_root,
    )

    evaluation_dir = agent_output_dir / "evaluation" / "measurement"
    metrics = json.loads((evaluation_dir / "metrics.json").read_text(encoding="utf-8"))
    axis_metrics = json.loads(
        (evaluation_dir / "axis_metrics.json").read_text(encoding="utf-8")
    )
    diffs = pd.read_csv(evaluation_dir / "field_diffs.csv", keep_default_na=False)
    exceptions = pd.read_csv(
        evaluation_dir / "exceptions_applied.csv",
        keep_default_na=False,
    )

    assert result["metrics"] == metrics
    assert metrics["exact_match_rate"] < 1.0
    assert metrics["accepted_match_rate"] == 1.0
    assert metrics["fields"]["unit_source_value"]["exception_matches"] == 1
    assert metrics["fields"]["value_source_value"]["exception_matches"] == 1
    assert set(
        diffs.loc[diffs["outcome"] == "exception_match", "field"]
    ) >= {"unit_source_value", "value_source_value"}
    assert set(exceptions["rule_id"]) >= {"count_103uL_to_109L"}
    assert (
        axis_metrics["unit_value_axis"]["promoted_to_official_accepted_score"] is True
    )
