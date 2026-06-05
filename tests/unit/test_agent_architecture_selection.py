"""Tests for Architecture A/B CLI selection behavior."""

from __future__ import annotations

import json
from pathlib import Path

from src.cli.run_etl_agent import main


def _write_source_csv(path: Path) -> None:
    path.write_text("id,value\n1,x\n", encoding="utf-8")


def test_cli_defaults_to_architecture_a_and_preserves_legacy_output(monkeypatch, tmp_path: Path):
    source_csv = tmp_path / "source.csv"
    _write_source_csv(source_csv)
    captured: dict = {}

    def fake_run_single_table(**kwargs):
        captured.update(kwargs)
        return {
            "target_table": kwargs["target_table"],
            "target_file": str(kwargs["output_dir"] / "measurement.csv"),
            "concept_file": str(kwargs["output_dir"] / "concept.csv"),
            "spec_file": str(kwargs["output_dir"] / "mapping_specs" / "measurement_spec.json"),
            "source_rows": 1,
            "target_rows": 1,
            "concept_entries": 0,
        }

    monkeypatch.setattr("src.agent.runner.run_single_table", fake_run_single_table)

    main(
        [
            "--source",
            str(source_csv),
            "--target-table",
            "measurement",
            "--output",
            str(tmp_path / "agent_output"),
            "--run-id",
            "run-1",
            "--benchmark-run-id",
            "fixture-benchmark",
        ]
    )

    assert captured["output_dir"] == tmp_path / "agent_output" / "run-1"
    assert captured["benchmark_run_id"] == "fixture-benchmark"
    assert captured["canonical_root"] is None
    metadata = json.loads(
        (tmp_path / "agent_output" / "run-1" / "run_metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["architecture"] == "a"
    assert metadata["benchmark_run_id"] == "fixture-benchmark"
    assert metadata["status"] == "ok"


def test_cli_routes_to_architecture_b_and_supports_split_layout(monkeypatch, tmp_path: Path):
    source_csv = tmp_path / "source.csv"
    _write_source_csv(source_csv)
    captured: dict = {}

    def fake_run_single_table_arch_b(**kwargs):
        captured.update(kwargs)
        return {
            "architecture": "b",
            "target_table": kwargs["target_table"],
            "target_file": str(kwargs["output_dir"] / "measurement.csv"),
            "concept_file": str(kwargs["output_dir"] / "concept.csv"),
            "spec_file": str(kwargs["output_dir"] / "mapping_specs" / "measurement_spec.json"),
            "source_rows": 1,
            "target_rows": 1,
            "concept_entries": 1,
            "terminology_trace_file": str(kwargs["output_dir"] / "terminology_evidence.jsonl"),
            "terminology_tool_calls": 2,
        }

    monkeypatch.setattr(
        "src.agent.arch_b.runner.run_single_table_arch_b",
        fake_run_single_table_arch_b,
    )

    main(
        [
            "--source",
            str(source_csv),
            "--target-table",
            "measurement",
            "--output",
            str(tmp_path / "agent_output"),
            "--run-id",
            "run-2",
            "--architecture",
            "b",
            "--output-layout",
            "split",
        ]
    )

    assert captured["output_dir"] == tmp_path / "agent_output" / "run-2" / "arch_b"
    assert captured["benchmark_run_id"] is None
    assert captured["canonical_root"] is None
    metadata = json.loads(
        (
            tmp_path / "agent_output" / "run-2" / "arch_b" / "run_metadata.json"
        ).read_text(encoding="utf-8")
    )
    assert metadata["architecture"] == "b"
    assert metadata["terminology_tool_calls"] == 2


def test_cli_routes_to_architecture_c_and_uses_arch_c_default_layout(
    monkeypatch,
    tmp_path: Path,
):
    source_csv = tmp_path / "source.csv"
    _write_source_csv(source_csv)
    captured: dict = {}

    def fake_run_single_table_arch_c(**kwargs):
        captured.update(kwargs)
        return {
            "architecture": "c",
            "target_table": kwargs["target_table"],
            "target_file": str(kwargs["output_dir"] / "measurement.csv"),
            "concept_file": str(kwargs["output_dir"] / "concept.csv"),
            "spec_file": str(kwargs["output_dir"] / "mapping_specs" / "measurement_spec.json"),
            "transform_script_file": str(kwargs["output_dir"] / "transform_script.py"),
            "command_trace_file": str(kwargs["output_dir"] / "command_trace.jsonl"),
            "source_rows": 1,
            "target_rows": 1,
            "concept_entries": 1,
            "tool_call_count": 4,
            "wall_clock_s": 1.0,
            "finalize_status": "ok",
            "validator_passed": True,
            "validator_findings_count": 0,
            "container_image": "arch-c-sandbox:0.1",
            "container_image_digest": "sha256:test",
        }

    monkeypatch.setattr(
        "src.agent.arch_c.runner.run_single_table_arch_c",
        fake_run_single_table_arch_c,
    )

    main(
        [
            "--source",
            str(source_csv),
            "--target-table",
            "measurement",
            "--output",
            str(tmp_path / "agent_output"),
            "--run-id",
            "run-3",
            "--architecture",
            "c",
            "--max-tool-calls",
            "55",
            "--wall-clock-s",
            "321",
            "--arch-c-tool-profile",
            "core",
        ]
    )

    assert captured["output_dir"] == tmp_path / "agent_output" / "run-3" / "arch_c"
    assert captured["max_tool_calls"] == 55
    assert captured["wall_clock_s"] == 321
    assert captured["arch_c_tool_profile"] == "core"
    metadata = json.loads(
        (
            tmp_path / "agent_output" / "run-3" / "arch_c" / "run_metadata.json"
        ).read_text(encoding="utf-8")
    )
    assert metadata["architecture"] == "c"
    assert metadata["validator_passed"] is True
    assert metadata["arch_c_tool_profile"] == "core"
