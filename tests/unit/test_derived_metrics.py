from __future__ import annotations

import csv
import json
from pathlib import Path

from src.eval.derived_metrics import compile_derived_metrics, discover_runs


def test_discover_runs_infers_model_layer_replicate_and_failed_source_rows(
    tmp_path: Path,
) -> None:
    source = tmp_path / "data" / "noisy" / "expanded-run" / "L1+L2" / "L1+L2_lab_result.csv"
    _write_csv(source, [{"id": "1"}, {"id": "2"}])
    run_dir = tmp_path / "runs" / "measurement-expanded-run-L1L2-gpt54-rep02" / "arch_b"
    _write_json(
        run_dir / "run_metadata.json",
        {
            "run_id": "measurement-expanded-run-L1L2-gpt54-rep02",
            "architecture": "b",
            "target_table": "measurement",
            "benchmark_run_id": "expanded-run",
            "source_file": str(source),
            "status": "failed",
            "error_type": "ToolPolicyError",
            "error": "Architecture B exceeded max_tool_calls=64.",
        },
    )

    records = discover_runs(tmp_path / "runs", {"deployments": {}})

    assert len(records) == 1
    record = records[0]
    assert record["model_deployment"] == "gpt-5.4"
    assert record["noise_layer"] == "L1+L2"
    assert record["replicate"] == "2"
    assert record["source_rows"] == 2
    assert record["failure_type"] == "tool_policy"
    assert record["parse_status"] == "ok"


def test_compile_derived_metrics_writes_expected_tables(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    source = tmp_path / "data" / "noisy" / "expanded-run" / "L1" / "L1_lab_result.csv"
    _write_csv(source, [{"id": "1"}, {"id": "2"}])
    pricing_path = tmp_path / "pricing.yaml"
    pricing_path.write_text(
        """
currency: USD
effective_date: "2026-05-10"
deployments:
  gpt-5.4:
    input_per_1k: 1.0
    cached_input_per_1k: 0.1
    output_per_1k: 2.0
""",
        encoding="utf-8",
    )

    _make_scored_run(
        runs_root,
        source,
        run_id="measurement-expanded-run-L1-gpt54-rep01",
        arch="a",
        accepted=0.8,
        exact=0.7,
        llm_usage={
            "model_deployment": "gpt-5.4",
            "input_tokens": 1000,
            "cached_input_tokens": 200,
            "uncached_input_tokens": 800,
            "output_tokens": 100,
        },
    )
    _make_scored_run(
        runs_root,
        source,
        run_id="measurement-expanded-run-L1-gpt54-rep01",
        arch="b",
        accepted=0.9,
        exact=0.85,
        llm_usage=None,
        terminology_review=True,
        terminology_trace=True,
    )
    failed_dir = runs_root / "measurement-expanded-run-L1-gpt54-rep02" / "arch_b"
    _write_json(
        failed_dir / "run_metadata.json",
        {
            "run_id": "measurement-expanded-run-L1-gpt54-rep02",
            "architecture": "b",
            "target_table": "measurement",
            "benchmark_run_id": "expanded-run",
            "source_file": str(source),
            "status": "failed",
            "error_type": "RateLimitError",
            "error": "Rate limit exceeded.",
        },
    )

    result = compile_derived_metrics(
        runs_root=runs_root,
        pricing_path=pricing_path,
        output_root=tmp_path / "results",
        bootstrap_reps=100,
        bootstrap_seed=7,
    )

    tables_dir = tmp_path / "results" / "tables"
    expected_tables = {
        "run_inventory",
        "accuracy_headline",
        "per_axis",
        "layer_marginal_drop",
        "robustness_ratio",
        "stability",
        "failure_taxonomy",
        "cost",
        "tool_use",
        "field_error_concentration",
        "terminology_classification_mix",
        "uncertainty_by_cell",
        "pairwise_inference",
        "sensitivity_checks",
        "clinical_error_summary",
    }
    for table in expected_tables:
        assert (tables_dir / f"{table}.csv").exists()
    assert (tmp_path / "results" / "derived_metrics_summary.json").exists()
    assert result["metadata"]["run_count"] == 3

    inventory = _read_csv(tables_dir / "run_inventory.csv")
    assert len(inventory) == 3
    assert {row["status"] for row in inventory} == {"ok", "failed"}

    accuracy = _read_csv(tables_dir / "accuracy_headline.csv")
    arch_b = next(row for row in accuracy if row["architecture"] == "b")
    assert arch_b["n_requested"] == "2"
    assert arch_b["n_success"] == "1"
    assert arch_b["n_failed"] == "1"
    assert float(arch_b["accepted_mean"]) == 0.9

    costs = _read_csv(tables_dir / "cost.csv")
    assert {row["cost_status"] for row in costs} == {"ok", "missing_usage"}
    ok_cost = next(row for row in costs if row["cost_status"] == "ok")
    assert float(ok_cost["total_usd"]) == 1.02
    assert float(ok_cost["tokens_per_source_row"]) == 550.0

    pairwise = _read_csv(tables_dir / "pairwise_inference.csv")
    assert any(row["contrast"] == "b-a" for row in pairwise)

    field_errors = _read_csv(tables_dir / "field_error_concentration.csv")
    assert field_errors[0]["clinical_error_family"] == "unit_or_value"

    terminology = _read_csv(tables_dir / "terminology_classification_mix.csv")
    assert {row["classification"] for row in terminology} >= {"exact", "likely_wrong"}


def _make_scored_run(
    runs_root: Path,
    source: Path,
    *,
    run_id: str,
    arch: str,
    accepted: float,
    exact: float,
    llm_usage: dict | None,
    terminology_review: bool = False,
    terminology_trace: bool = False,
) -> None:
    run_dir = runs_root / run_id / f"arch_{arch}"
    eval_dir = run_dir / "evaluation" / "measurement"
    metadata = {
        "run_id": run_id,
        "architecture": arch,
        "target_table": "measurement",
        "benchmark_run_id": "expanded-run",
        "source_file": str(source),
        "source_rows": 2,
        "target_file": str(run_dir / "measurement.csv"),
        "status": "ok",
    }
    if llm_usage is not None:
        metadata["llm_usage"] = llm_usage
    _write_json(run_dir / "run_metadata.json", metadata)
    _write_csv(run_dir / "measurement.csv", [{"measurement_id": "1"}])
    _write_json(
        eval_dir / "metrics.json",
        {
            "target_table": "measurement",
            "row_count_expected": 2,
            "row_count_actual": 2,
            "missing_pk_count": 0,
            "unexpected_pk_count": 0,
            "duplicate_pk_count": 0,
            "exact_match_rate": exact,
            "accepted_match_rate": accepted,
        },
    )
    _write_json(
        eval_dir / "axis_metrics.json",
        {
            "unit_value_axis": {
                "status": "supplemental_semantic_axis",
                "eligible_comparisons": 2,
                "exact_match_rate": exact,
                "accepted_match_rate": accepted,
            }
        },
    )
    _write_csv(
        eval_dir / "field_diffs.csv",
        [
            {
                "pk": "1",
                "field": "value_as_number",
                "comparison_mode": "decimal_exact_nullable",
                "status": "scored",
                "truth_value": "1",
                "agent_value": "2",
                "outcome": "mismatch",
                "exception_rule_id": "",
            }
        ],
    )
    if terminology_review:
        _write_json(
            eval_dir / "terminology_review.json",
            {
                "exact_source_labels": 1,
                "classification_counts": {"likely_wrong": 2},
            },
        )
    if terminology_trace:
        (run_dir / "terminology_evidence.jsonl").write_text(
            json.dumps({"tool_name": "search_loinc_candidates"}) + "\n"
            + json.dumps({"tool_name": "get_loinc_candidate_evidence"}) + "\n",
            encoding="utf-8",
        )


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))
