from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.cli.run_benchmark_batch import (
    aggregate_metrics,
    format_replicate_run_id,
    run_benchmark_batch,
)
from src.cli.run_etl_agent import resolve_output_dir


def test_format_replicate_run_id_uses_stable_zero_padding() -> None:
    assert format_replicate_run_id("bench-a", 1, 2) == "bench-a-rep01"
    assert format_replicate_run_id("bench-b", 12, 125) == "bench-b-rep012"


def test_aggregate_metrics_uses_sample_std_and_skips_failed_rows() -> None:
    aggregates = aggregate_metrics(
        [
            {
                "replicate_index": 1,
                "replicate_run_id": "bench-rep01",
                "status": "ok",
                "exact_match_rate": 0.8,
                "accepted_match_rate": 0.9,
                "eligible_comparisons": 100,
                "pk_fk_axis__missing_pk_count": 1,
            },
            {
                "replicate_index": 2,
                "replicate_run_id": "bench-rep02",
                "status": "ok",
                "exact_match_rate": 1.0,
                "accepted_match_rate": 1.0,
                "eligible_comparisons": 120,
                "pk_fk_axis__missing_pk_count": 3,
            },
            {
                "replicate_index": 3,
                "replicate_run_id": "bench-rep03",
                "status": "failed",
                "exact_match_rate": 0.1,
                "accepted_match_rate": 0.2,
                "eligible_comparisons": 999,
                "pk_fk_axis__missing_pk_count": 99,
            },
        ]
    )

    assert aggregates["exact_match_rate"]["mean"] == pytest.approx(0.9)
    assert aggregates["exact_match_rate"]["std"] == pytest.approx(0.1414213562)
    assert aggregates["exact_match_rate"]["n"] == 2
    assert aggregates["eligible_comparisons"]["mean"] == pytest.approx(110.0)
    assert aggregates["pk_fk_axis__missing_pk_count"]["mean"] == pytest.approx(2.0)
    assert aggregates["pk_fk_axis__missing_pk_count"]["std"] == pytest.approx(1.4142135624)


def test_run_benchmark_batch_writes_outputs_with_flattened_axis_metrics(
    monkeypatch,
    tmp_path: Path,
) -> None:
    source_csv = tmp_path / "source.csv"
    source_csv.write_text("id,value\n1,x\n", encoding="utf-8")

    def fake_run_etl_agent(**kwargs):
        assert kwargs["architecture"] == "c"
        assert kwargs["max_tool_calls"] == 75
        assert kwargs["wall_clock_s"] == 1200
        assert kwargs["arch_c_tool_profile"] == "core"
        output_dir = resolve_output_dir(
            base_output=kwargs["output"],
            run_id=kwargs["run_id"],
            architecture=kwargs["architecture"],
            output_layout=kwargs["output_layout"],
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        return {
            "run_id": kwargs["run_id"],
            "output_dir": str(output_dir),
            "status": "ok",
        }

    def fake_score_saved_run(agent_output_dir, **kwargs):
        output_dir = Path(agent_output_dir)
        artifact_dir = output_dir / "evaluation" / "measurement"
        artifact_dir.mkdir(parents=True, exist_ok=True)

        exact_match_rate = 0.8 if "rep01" in str(output_dir) else 1.0
        axis_metrics_path = artifact_dir / "axis_metrics.json"
        axis_metrics_path.write_text(
            json.dumps(
                {
                    "pk_fk_axis": {
                        "exact_match_rate": exact_match_rate,
                        "missing_pk_count": 0,
                    },
                    "unit_value_axis": {
                        "accepted_match_rate": exact_match_rate,
                    },
                }
            ),
            encoding="utf-8",
        )

        return {
            "artifact_paths": {
                "artifact_dir": str(artifact_dir),
                "axis_metrics_path": str(axis_metrics_path),
            },
            "metrics": {
                "exact_match_rate": exact_match_rate,
                "accepted_match_rate": exact_match_rate,
                "row_count_expected": 10,
                "row_count_actual": 10,
                "eligible_comparisons": 40 if "rep01" in str(output_dir) else 50,
                "missing_pk_count": 0,
                "unexpected_pk_count": 0,
            },
        }

    monkeypatch.setattr("src.cli.run_benchmark_batch.run_etl_agent", fake_run_etl_agent)
    monkeypatch.setattr("src.cli.run_benchmark_batch.score_saved_run", fake_score_saved_run)

    summary = run_benchmark_batch(
        source=source_csv,
        target_table="measurement",
        output=tmp_path / "agent_output",
        run_id="batch-run",
        benchmark_run_id="bench-1",
        architecture="c",
        max_tool_calls=75,
        wall_clock_s=1200,
        arch_c_tool_profile="core",
        n_repeats=2,
    )

    batch_dir = tmp_path / "agent_output" / "batch-run" / "arch_c" / "batch"
    replicates = pd.read_csv(batch_dir / "replicates.csv")
    summary_csv = pd.read_csv(batch_dir / "summary.csv")
    summary_json = json.loads((batch_dir / "summary.json").read_text(encoding="utf-8"))

    assert summary["n_successful_replicates"] == 2
    assert list(replicates["replicate_run_id"]) == ["batch-run-rep01", "batch-run-rep02"]
    assert "eligible_comparisons" in replicates.columns
    assert "pk_fk_axis__exact_match_rate" in replicates.columns
    assert "unit_value_axis__accepted_match_rate" in replicates.columns

    exact_row = summary_csv.loc[summary_csv["metric"] == "exact_match_rate"].iloc[0]
    eligible_row = summary_csv.loc[summary_csv["metric"] == "eligible_comparisons"].iloc[0]
    axis_row = summary_csv.loc[
        summary_csv["metric"] == "pk_fk_axis__exact_match_rate"
    ].iloc[0]
    assert exact_row["mean"] == pytest.approx(0.9)
    assert eligible_row["mean"] == pytest.approx(45.0)
    assert axis_row["mean"] == pytest.approx(0.9)
    assert summary_json["aggregate_metrics"]["exact_match_rate"]["mean"] == pytest.approx(0.9)
    assert summary_json["aggregate_metrics"]["eligible_comparisons"]["mean"] == pytest.approx(45.0)
    assert summary_json["n_failed_replicates"] == 0
    assert summary_json["arch_c_tool_profile"] == "core"
