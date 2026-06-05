from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.cli.run_etl_agent import run_etl_agent


def _write_source_csv(path: Path) -> None:
    path.write_text("id,value\n1,x\n", encoding="utf-8")


def test_run_etl_agent_writes_usage_metadata_on_success(monkeypatch, tmp_path: Path) -> None:
    source_csv = tmp_path / "source.csv"
    _write_source_csv(source_csv)

    def fake_run_single_table(**kwargs):
        kwargs["usage_collector"].record_response(
            {"usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}},
            call_kind="arch_a_mapping",
        )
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

    run_etl_agent(
        source=source_csv,
        target_table="measurement",
        output=tmp_path / "agent_output",
        run_id="run-usage",
        model="gpt-test",
    )

    metadata = json.loads(
        (tmp_path / "agent_output" / "run-usage" / "run_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    assert metadata["status"] == "ok"
    assert metadata["llm_usage"]["model_deployment"] == "gpt-test"
    assert metadata["llm_usage"]["input_tokens"] == 10
    assert metadata["llm_usage"]["output_tokens"] == 4


def test_run_etl_agent_writes_partial_usage_metadata_on_failure(
    monkeypatch,
    tmp_path: Path,
) -> None:
    source_csv = tmp_path / "source.csv"
    _write_source_csv(source_csv)

    def fake_run_single_table(**kwargs):
        kwargs["usage_collector"].record_response(
            {"usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}},
            call_kind="arch_a_mapping",
        )
        raise RuntimeError("validator failed")

    monkeypatch.setattr("src.agent.runner.run_single_table", fake_run_single_table)

    with pytest.raises(RuntimeError):
        run_etl_agent(
            source=source_csv,
            target_table="measurement",
            output=tmp_path / "agent_output",
            run_id="run-failed",
            model="gpt-test",
        )

    metadata = json.loads(
        (tmp_path / "agent_output" / "run-failed" / "run_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    assert metadata["status"] == "failed"
    assert metadata["error_type"] == "RuntimeError"
    assert metadata["llm_usage"]["input_tokens"] == 20
    assert metadata["llm_usage"]["output_tokens"] == 5


def test_run_etl_agent_threads_arch_c_tool_profile(monkeypatch, tmp_path: Path) -> None:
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
            "concept_entries": 0,
            "tool_call_count": 3,
            "arch_c_tool_profile": kwargs["arch_c_tool_profile"],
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

    metadata = run_etl_agent(
        source=source_csv,
        target_table="measurement",
        output=tmp_path / "agent_output",
        run_id="run-core",
        architecture="c",
        arch_c_tool_profile="core",
    )

    assert captured["arch_c_tool_profile"] == "core"
    assert metadata["arch_c_tool_profile"] == "core"
