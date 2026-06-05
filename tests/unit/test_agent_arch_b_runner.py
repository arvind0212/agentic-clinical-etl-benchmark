"""Tests for the Architecture B runner."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.agent.executor import MappingSpecValidationError
from src.agent.arch_b.runner import ToolPolicyError, run_single_table_arch_b


class _FakeFunction:
    def __init__(self, name: str, arguments: dict):
        self.name = name
        self.arguments = json.dumps(arguments)


class _FakeToolCall:
    def __init__(self, tool_call_id: str, name: str, arguments: dict):
        self.id = tool_call_id
        self.function = _FakeFunction(name, arguments)


class _FakeMessage:
    def __init__(self, *, content: str | None = None, tool_calls: list | None = None):
        self.content = content
        self.tool_calls = tool_calls or []


class _FakeChoice:
    def __init__(self, message):
        self.message = message


class _FakeResponse:
    def __init__(self, message):
        self.choices = [_FakeChoice(message)]


class _FakeCompletions:
    def __init__(self, responses: list[_FakeResponse]):
        self._responses = list(responses)

    def create(self, **kwargs):  # noqa: ANN003
        del kwargs
        if not self._responses:
            raise AssertionError("No fake responses left.")
        return self._responses.pop(0)


class _FakeChat:
    def __init__(self, responses: list[_FakeResponse]):
        self.completions = _FakeCompletions(responses)


class _FakeClient:
    def __init__(self, responses: list[_FakeResponse]):
        self.chat = _FakeChat(responses)


def test_run_single_table_arch_b_writes_terminology_trace(monkeypatch, tmp_path: Path):
    source_csv = tmp_path / "lab.csv"
    pd.DataFrame(
        [
            {
                "lab_result_id": "LABR-1",
                "patient_id": "PAT-1",
                "encounter_id": "ENC-1",
                "test_name": "Hemoglobin A1c",
            }
        ]
    ).to_csv(source_csv, index=False)

    responses = [
        _FakeResponse(
            _FakeMessage(
                tool_calls=[
                    _FakeToolCall(
                        "call-1",
                        "search_loinc_candidates",
                        {"query": "Hemoglobin A1c"},
                    ),
                ]
            )
        ),
        _FakeResponse(
            _FakeMessage(
                tool_calls=[
                    _FakeToolCall(
                        "call-2",
                        "get_loinc_candidate_evidence",
                        {"source_ui": "4548-4"},
                    ),
                ]
            )
        ),
        _FakeResponse(
            _FakeMessage(
                content=json.dumps(
                    {
                        "null_sentinels": [],
                        "column_mappings": [
                            {
                                "target_field": "measurement_source_value",
                                "source_fields": ["test_name"],
                                "reasoning": "Grounded through UMLS.",
                                "code": "s.map({'Hemoglobin A1c': '4548-4'})",
                            },
                            {
                                "target_field": "measurement_concept_id",
                                "source_fields": ["test_name"],
                                "reasoning": "Executor resolves from source value.",
                                "code": "0",
                            },
                        ],
                        "concept_entries": [
                            {
                                "concept_name": "Hemoglobin A1c",
                                "vocabulary_id": "LOINC",
                                "concept_code": "4548-4",
                                "domain_id": "Measurement",
                                "concept_class_id": "Lab Test",
                            }
                        ],
                    }
                )
            )
        ),
    ]

    monkeypatch.setattr("src.agent.arch_b.runner.load_env", lambda: None)
    monkeypatch.setattr("src.agent.arch_b.runner.create_client", lambda: _FakeClient(responses))
    monkeypatch.setattr(
        "src.agent.arch_b.runner.build_tool_handler",
        lambda target_table: (
            lambda name, arguments: {
                "status": "ok",
                "tool_name": name,
                "arguments": arguments,
            }
        ),
    )

    summary = run_single_table_arch_b(
        source_csv,
        "measurement",
        tmp_path / "output",
        n_samples=1,
    )

    trace_path = Path(summary["terminology_trace_file"])
    assert summary["architecture"] == "b"
    assert summary["terminology_tool_calls"] == 2
    assert summary["terminology_unique_values"] == 1
    assert summary["terminology_distinct_queries"] == 1
    assert summary["terminology_query_coverage_ratio"] == 1.0
    assert summary["terminology_unqueried_values_preview"] == []
    assert trace_path.exists()
    trace_lines = trace_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(trace_lines) == 2


def test_run_single_table_arch_b_fails_closed_when_model_skips_required_tool_use(
    monkeypatch,
    tmp_path: Path,
):
    source_csv = tmp_path / "lab.csv"
    pd.DataFrame(
        [
            {
                "lab_result_id": "LABR-1",
                "patient_id": "PAT-1",
                "encounter_id": "ENC-1",
                "test_name": "Hemoglobin A1c",
            }
        ]
    ).to_csv(source_csv, index=False)

    responses = [
        _FakeResponse(
            _FakeMessage(
                content=json.dumps(
                    {
                        "null_sentinels": [],
                        "column_mappings": [],
                        "concept_entries": [],
                    }
                )
            )
        )
    ]

    monkeypatch.setattr("src.agent.arch_b.runner.load_env", lambda: None)
    monkeypatch.setattr("src.agent.arch_b.runner.create_client", lambda: _FakeClient(responses))
    monkeypatch.setattr(
        "src.agent.arch_b.runner.build_tool_handler",
        lambda target_table: (lambda name, arguments: {}),  # noqa: ARG005
    )

    with pytest.raises(ToolPolicyError):
        run_single_table_arch_b(
            source_csv,
            "measurement",
            tmp_path / "output",
            n_samples=1,
        )


def test_run_single_table_arch_b_uses_higher_budget_for_measurement(
    monkeypatch,
    tmp_path: Path,
):
    source_csv = tmp_path / "lab.csv"
    pd.DataFrame(
        [
            {
                "lab_result_id": "LABR-1",
                "patient_id": "PAT-1",
                "encounter_id": "ENC-1",
                "test_name": "Hemoglobin A1c",
            }
        ]
    ).to_csv(source_csv, index=False)

    captured: dict[str, int] = {}

    def _fake_call_llm_with_tools(*args, **kwargs):  # noqa: ANN002, ANN003
        del args
        captured["max_tool_calls"] = kwargs["max_tool_calls"]
        return {
            "null_sentinels": [],
            "column_mappings": [],
            "concept_entries": [],
        }, []

    monkeypatch.setattr("src.agent.arch_b.runner.load_env", lambda: None)
    monkeypatch.setattr("src.agent.arch_b.runner.create_client", lambda: object())
    monkeypatch.setattr(
        "src.agent.arch_b.runner.build_tool_handler",
        lambda target_table: (lambda name, arguments: {}),  # noqa: ARG005
    )
    monkeypatch.setattr(
        "src.agent.arch_b.runner.call_llm_with_tools",
        _fake_call_llm_with_tools,
    )
    monkeypatch.setattr(
        "src.agent.arch_b.runner.execute_mapping",
        lambda *args, **kwargs: (  # noqa: ANN002, ANN003
            pd.DataFrame([{"measurement_id": "1"}]),
            pd.DataFrame(),
        ),
    )

    run_single_table_arch_b(
        source_csv,
        "measurement",
        tmp_path / "output",
        n_samples=1,
    )

    assert captured["max_tool_calls"] == 64


def test_run_single_table_arch_b_scales_budget_with_measurement_inventory(
    monkeypatch,
    tmp_path: Path,
):
    source_csv = tmp_path / "lab.csv"
    rows = [
        {
            "lab_result_id": f"LABR-{index}",
            "patient_id": "PAT-1",
            "encounter_id": "ENC-1",
            "lab_name": f"Lab {index}",
        }
        for index in range(1, 41)
    ]
    pd.DataFrame(rows).to_csv(source_csv, index=False)

    captured: dict[str, int] = {}

    def _fake_call_llm_with_tools(*args, **kwargs):  # noqa: ANN002, ANN003
        del args
        captured["max_tool_calls"] = kwargs["max_tool_calls"]
        return {
            "null_sentinels": [],
            "column_mappings": [],
            "concept_entries": [],
        }, []

    monkeypatch.setattr("src.agent.arch_b.runner.load_env", lambda: None)
    monkeypatch.setattr("src.agent.arch_b.runner.create_client", lambda: object())
    monkeypatch.setattr(
        "src.agent.arch_b.runner.build_tool_handler",
        lambda target_table: (lambda name, arguments: {}),  # noqa: ARG005
    )
    monkeypatch.setattr(
        "src.agent.arch_b.runner.call_llm_with_tools",
        _fake_call_llm_with_tools,
    )
    monkeypatch.setattr(
        "src.agent.arch_b.runner.execute_mapping",
        lambda *args, **kwargs: (  # noqa: ANN002, ANN003
            pd.DataFrame([{"measurement_id": "1"}]),
            pd.DataFrame(),
        ),
    )

    run_single_table_arch_b(
        source_csv,
        "measurement",
        tmp_path / "output",
        n_samples=3,
    )

    assert captured["max_tool_calls"] == 96


def test_run_single_table_arch_b_reports_unqueried_measurement_values(
    monkeypatch,
    tmp_path: Path,
):
    source_csv = tmp_path / "lab.csv"
    pd.DataFrame(
        [
            {
                "lab_result_id": "LABR-1",
                "patient_id": "PAT-1",
                "encounter_id": "ENC-1",
                "lab_name": "CO2 total, WB",
            },
            {
                "lab_result_id": "LABR-2",
                "patient_id": "PAT-1",
                "encounter_id": "ENC-1",
                "lab_name": "Calcium, serum",
            },
        ]
    ).to_csv(source_csv, index=False)

    captured: dict[str, object] = {}

    def _fake_call_llm_with_tools(*args, **kwargs):  # noqa: ANN002, ANN003
        del args
        captured["user_prompt"] = kwargs.get("user_prompt")
        return {
            "null_sentinels": [],
            "column_mappings": [],
            "concept_entries": [],
        }, [
            {
                "tool_name": "search_loinc_candidates",
                "arguments": {"query": "Whole blood CO2"},
            },
            {
                "tool_name": "get_loinc_candidate_evidence",
                "arguments": {"source_ui": "20565-8"},
            },
        ]

    monkeypatch.setattr("src.agent.arch_b.runner.load_env", lambda: None)
    monkeypatch.setattr("src.agent.arch_b.runner.create_client", lambda: object())
    monkeypatch.setattr(
        "src.agent.arch_b.runner.build_tool_handler",
        lambda target_table: (lambda name, arguments: {}),  # noqa: ARG005
    )
    monkeypatch.setattr(
        "src.agent.arch_b.runner.call_llm_with_tools",
        _fake_call_llm_with_tools,
    )
    monkeypatch.setattr(
        "src.agent.arch_b.runner.execute_mapping",
        lambda *args, **kwargs: (  # noqa: ANN002, ANN003
            pd.DataFrame([{"measurement_id": "1"}, {"measurement_id": "2"}]),
            pd.DataFrame(),
        ),
    )

    summary = run_single_table_arch_b(
        source_csv,
        "measurement",
        tmp_path / "output",
        n_samples=2,
    )

    assert summary["terminology_unique_values"] == 2
    assert summary["terminology_distinct_queries"] == 1
    assert summary["terminology_query_coverage_ratio"] == 0.5
    assert summary["terminology_unqueried_values_preview"] == ["calcium, serum"]


def test_run_single_table_arch_b_fails_closed_on_invalid_multi_statement_mapping_code(
    monkeypatch,
    tmp_path: Path,
):
    source_csv = tmp_path / "lab.csv"
    pd.DataFrame(
        [
            {
                "lab_result_id": "LABR-1",
                "patient_id": "PAT-1",
                "encounter_id": "ENC-1",
                "test_name": "Hemoglobin A1c",
            }
        ]
    ).to_csv(source_csv, index=False)

    def _fake_call_llm_with_tools(*args, **kwargs):  # noqa: ANN002, ANN003
        del args, kwargs
        return {
            "null_sentinels": [],
            "column_mappings": [
                {
                    "target_field": "measurement_datetime",
                    "source_fields": ["collection_date", "collection_time"],
                    "reasoning": "bad multi-step code",
                    "code": "date_col = df['collection_date']; pd.to_datetime(date_col)",
                }
            ],
            "concept_entries": [],
        }, []

    monkeypatch.setattr("src.agent.arch_b.runner.load_env", lambda: None)
    monkeypatch.setattr("src.agent.arch_b.runner.create_client", lambda: object())
    monkeypatch.setattr(
        "src.agent.arch_b.runner.build_tool_handler",
        lambda target_table: (lambda name, arguments: {}),  # noqa: ARG005
    )
    monkeypatch.setattr(
        "src.agent.arch_b.runner.call_llm_with_tools",
        _fake_call_llm_with_tools,
    )

    with pytest.raises(MappingSpecValidationError) as exc_info:
        run_single_table_arch_b(
            source_csv,
            "measurement",
            tmp_path / "output",
            n_samples=1,
        )

    assert "Invalid mapping spec" in str(exc_info.value)
