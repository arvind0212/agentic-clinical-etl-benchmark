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
from tests.eval_contract_helpers import (
    DRUG_EXPOSURE_CASE,
    MEASUREMENT_CASE,
    assert_exception_match_semantics,
    assert_exceptions_applied_contract,
    assert_field_diff_row_coverage,
    assert_field_diffs_contract,
    assert_metrics_contract,
    metrics_shape_signature,
)


def _load_target_config() -> dict:
    with Path("configs/generator/target_schemas.yaml").open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _choose_removed_pk(series: pd.Series, *, avoid: set[str]) -> str:
    for value in reversed(series.astype(str).tolist()):
        if value not in avoid:
            return value
    raise AssertionError("Unable to choose a removable PK without deleting the exception row.")


def test_fixture_backed_runs_persist_the_same_evaluator_contract(
    tmp_path: Path,
    synthea_fixture_dir: Path,
    canonical_schema: dict,
) -> None:
    dataset = convert_synthea_csv_dir(
        synthea_fixture_dir / "csv",
        schema=canonical_schema,
        strict=True,
    )
    rules = load_enrichment_rules(Path("configs/generator/enrichment_rules.yaml"))
    enriched = enrich_dataset(
        dataset.tables,
        dataset.code_maps,
        rules=rules,
        schema=canonical_schema,
        seed=42,
    )
    enriched = {name: df.copy() for name, df in enriched.items()}

    lab_df = enriched["canonical_lab_result"]
    measurement_candidate_index = lab_df.sort_values("lab_result_id", kind="mergesort").index[0]
    result_dt = pd.to_datetime(lab_df.loc[measurement_candidate_index, "result_datetime"], utc=True)
    lab_df.loc[measurement_candidate_index, "collection_datetime"] = (
        result_dt + pd.Timedelta(days=1)
    ).strftime("%Y-%m-%dT%H:%M:%SZ")

    omop_tables = export_omop(enriched, _load_target_config()["omop"])
    benchmark_run_id = "fixture-parity"
    target_root = tmp_path / "data" / "target"
    canonical_root = tmp_path / "data" / "canonical"
    truth_dir = target_root / benchmark_run_id / "omop"
    canonical_dir = canonical_root / benchmark_run_id
    truth_dir.mkdir(parents=True)
    canonical_dir.mkdir(parents=True)

    for name, df in omop_tables.items():
        df.to_csv(truth_dir / f"{name}.csv", index=False)
    enriched["canonical_lab_result"].to_csv(canonical_dir / "canonical_lab_result.csv", index=False)
    enriched["canonical_med_order"].to_csv(canonical_dir / "canonical_med_order.csv", index=False)

    measurement_agent_dir = tmp_path / "agent_output" / "measurement-run"
    drug_agent_dir = tmp_path / "agent_output" / "drug-run"
    measurement_agent_dir.mkdir(parents=True)
    drug_agent_dir.mkdir(parents=True)

    measurement_df = omop_tables["measurement"].astype(str).copy()
    measurement_map = build_surrogate_map(enriched["canonical_lab_result"]["lab_result_id"])
    measurement_exception_pk = str(
        measurement_map[
            enriched["canonical_lab_result"].loc[measurement_candidate_index, "lab_result_id"]
        ]
    )
    measurement_row_mask = measurement_df["measurement_id"] == measurement_exception_pk
    measurement_df.loc[measurement_row_mask, "measurement_datetime"] = enriched[
        "canonical_lab_result"
    ].loc[measurement_candidate_index, "result_datetime"]
    measurement_df.loc[measurement_row_mask, "measurement_date"] = (
        enriched["canonical_lab_result"]
        .loc[measurement_candidate_index, "result_datetime"]
        .split("T", 1)[0]
    )
    measurement_removed_pk = _choose_removed_pk(
        measurement_df["measurement_id"],
        avoid={measurement_exception_pk},
    )
    measurement_df = measurement_df[
        measurement_df["measurement_id"] != measurement_removed_pk
    ].copy()
    measurement_unexpected_pk = "9999"
    measurement_unexpected_row = measurement_df.iloc[0].copy()
    measurement_unexpected_row["measurement_id"] = measurement_unexpected_pk
    measurement_df = pd.concat(
        [measurement_df, measurement_unexpected_row.to_frame().T],
        ignore_index=True,
    )
    measurement_df.to_csv(measurement_agent_dir / "measurement.csv", index=False)
    (measurement_agent_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "benchmark_run_id": benchmark_run_id,
                "target_table": "measurement",
                "output_dir": str(measurement_agent_dir),
                "run_id": "measurement-run",
            }
        ),
        encoding="utf-8",
    )

    drug_df = omop_tables["drug_exposure"].astype(str).copy()
    canonical_med_order = enriched["canonical_med_order"].reset_index(drop=True)
    stop_missing = canonical_med_order["stop_datetime"].fillna("").astype(str).str.strip() == ""
    has_days_supply = pd.to_numeric(canonical_med_order["days_supply"], errors="coerce").notna()
    drug_candidate_index = canonical_med_order.index[stop_missing & has_days_supply][0]
    drug_exception_pk = str(drug_df.loc[drug_candidate_index, "drug_exposure_id"])
    drug_start_date = (
        pd.to_datetime(canonical_med_order.loc[drug_candidate_index, "start_datetime"], utc=True)
        .date()
        .isoformat()
    )
    drug_df.loc[drug_candidate_index, "drug_exposure_end_date"] = drug_start_date
    drug_removed_pk = _choose_removed_pk(
        drug_df["drug_exposure_id"],
        avoid={drug_exception_pk},
    )
    drug_df = drug_df[drug_df["drug_exposure_id"] != drug_removed_pk].copy()
    drug_unexpected_pk = "9998"
    drug_unexpected_row = drug_df.iloc[0].copy()
    drug_unexpected_row["drug_exposure_id"] = drug_unexpected_pk
    drug_df = pd.concat([drug_df, drug_unexpected_row.to_frame().T], ignore_index=True)
    drug_df.to_csv(drug_agent_dir / "drug_exposure.csv", index=False)
    (drug_agent_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "benchmark_run_id": benchmark_run_id,
                "target_table": "drug_exposure",
                "output_dir": str(drug_agent_dir),
                "run_id": "drug-run",
            }
        ),
        encoding="utf-8",
    )

    measurement_result = score_saved_run(
        measurement_agent_dir,
        target_root=target_root,
        canonical_root=canonical_root,
    )
    drug_result = score_saved_run(
        agent_output_dir=drug_agent_dir,
        target_root=target_root,
        canonical_root=canonical_root,
    )

    measurement_artifact_dir = measurement_agent_dir / "evaluation" / "measurement"
    drug_artifact_dir = drug_agent_dir / "evaluation" / "drug_exposure"
    measurement_metrics = json.loads(
        (measurement_artifact_dir / "metrics.json").read_text(encoding="utf-8")
    )
    drug_metrics = json.loads(
        (drug_artifact_dir / "metrics.json").read_text(encoding="utf-8")
    )
    measurement_diffs = pd.read_csv(
        measurement_artifact_dir / "field_diffs.csv",
        dtype=str,
        keep_default_na=False,
    )
    drug_diffs = pd.read_csv(
        drug_artifact_dir / "field_diffs.csv",
        dtype=str,
        keep_default_na=False,
    )
    measurement_exceptions = pd.read_csv(
        measurement_artifact_dir / "exceptions_applied.csv",
        dtype=str,
        keep_default_na=False,
    )
    drug_exceptions = pd.read_csv(
        drug_artifact_dir / "exceptions_applied.csv",
        dtype=str,
        keep_default_na=False,
    )

    assert metrics_shape_signature(measurement_metrics) == metrics_shape_signature(drug_metrics)
    assert measurement_result["metrics"] == measurement_metrics
    assert drug_result["metrics"] == drug_metrics

    assert_metrics_contract(measurement_metrics, case=MEASUREMENT_CASE)
    assert_metrics_contract(drug_metrics, case=DRUG_EXPOSURE_CASE)
    assert_field_diffs_contract(measurement_diffs)
    assert_field_diffs_contract(drug_diffs)
    assert_exceptions_applied_contract(measurement_exceptions)
    assert_exceptions_applied_contract(drug_exceptions)

    measurement_shared_pks = tuple(
        sorted(
            set(omop_tables["measurement"]["measurement_id"].astype(str))
            & set(measurement_df["measurement_id"].astype(str)),
            key=int,
        )
    )
    drug_shared_pks = tuple(
        sorted(
            set(omop_tables["drug_exposure"]["drug_exposure_id"].astype(str))
            & set(drug_df["drug_exposure_id"].astype(str)),
            key=int,
        )
    )

    assert_field_diff_row_coverage(
        measurement_diffs,
        case=MEASUREMENT_CASE,
        shared_pks=measurement_shared_pks,
        missing_pks=(measurement_removed_pk,),
        unexpected_pks=(measurement_unexpected_pk,),
    )
    assert_field_diff_row_coverage(
        drug_diffs,
        case=DRUG_EXPOSURE_CASE,
        shared_pks=drug_shared_pks,
        missing_pks=(drug_removed_pk,),
        unexpected_pks=(drug_unexpected_pk,),
    )

    assert_exception_match_semantics(
        measurement_diffs,
        measurement_exceptions,
        pk=measurement_exception_pk,
        field=MEASUREMENT_CASE.exception_field,
        rule_id=MEASUREMENT_CASE.exception_rule_id,
    )
    assert_exception_match_semantics(
        drug_diffs,
        drug_exceptions,
        pk=drug_exception_pk,
        field=DRUG_EXPOSURE_CASE.exception_field,
        rule_id=DRUG_EXPOSURE_CASE.exception_rule_id,
    )
