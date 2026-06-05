"""Tests for the Architecture B tool-calling loop."""

from __future__ import annotations

import json

import pytest

from src.agent.llm_client import ToolExecutionError, ToolPolicyError, call_llm_with_tools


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


def test_call_llm_with_tools_executes_tool_calls_and_returns_json():
    client = _FakeClient(
        [
            _FakeResponse(
                _FakeMessage(
                    tool_calls=[
                        _FakeToolCall(
                            "call-1",
                            "search_loinc_candidates",
                            {"query": "Hemoglobin A1c", "max_results": 3},
                        )
                    ]
                )
            ),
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
            ),
        ]
    )
    handled_calls: list[tuple[str, dict]] = []

    def tool_handler(name: str, arguments: dict) -> dict:
        handled_calls.append((name, arguments))
        return {"status": "ok", "candidates": [{"code": "4548-4"}]}

    payload, traces = call_llm_with_tools(
        client,
        "system",
        "user",
        "gpt-test",
        tools=[],
        tool_handler=tool_handler,
        required_tool_names={"search_loinc_candidates"},
    )

    assert payload["column_mappings"] == []
    assert handled_calls == [
        ("search_loinc_candidates", {"query": "Hemoglobin A1c", "max_results": 3})
    ]
    assert len(traces) == 1
    assert traces[0]["tool_name"] == "search_loinc_candidates"
    assert traces[0]["status"] == "ok"


def test_call_llm_with_tools_enforces_required_tool_policy():
    client = _FakeClient(
        [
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
    )

    with pytest.raises(ToolPolicyError):
        call_llm_with_tools(
            client,
            "system",
            "user",
            "gpt-test",
            tools=[],
            tool_handler=lambda name, arguments: {},  # noqa: ARG005
            required_tool_names={"resolve_rxnorm_candidates"},
        )


def test_call_llm_with_tools_wraps_tool_errors():
    client = _FakeClient(
        [
            _FakeResponse(
                _FakeMessage(
                    tool_calls=[
                        _FakeToolCall(
                            "call-1",
                            "resolve_rxnorm_candidates",
                            {"query": "x"},
                        )
                    ]
                )
            )
        ]
    )

    with pytest.raises(ToolExecutionError):
        call_llm_with_tools(
            client,
            "system",
            "user",
            "gpt-test",
            tools=[],
            tool_handler=lambda name, arguments: (_ for _ in ()).throw(RuntimeError("boom")),
        )


def test_call_llm_with_tools_reuses_duplicate_tool_results_without_spending_budget():
    client = _FakeClient(
        [
            _FakeResponse(
                _FakeMessage(
                    tool_calls=[
                        _FakeToolCall(
                            "call-1",
                            "search_loinc_candidates",
                            {"query": "Hemoglobin   A1c", "max_results": 3},
                        )
                    ]
                )
            ),
            _FakeResponse(
                _FakeMessage(
                    tool_calls=[
                        _FakeToolCall(
                            "call-2",
                            "search_loinc_candidates",
                            {"query": "hemoglobin a1c", "max_results": 3},
                        )
                    ]
                )
            ),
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
            ),
        ]
    )
    handled_calls: list[tuple[str, dict]] = []

    def tool_handler(name: str, arguments: dict) -> dict:
        handled_calls.append((name, arguments))
        return {"status": "ok", "candidates": [{"code": "4548-4"}]}

    payload, traces = call_llm_with_tools(
        client,
        "system",
        "user",
        "gpt-test",
        tools=[],
        tool_handler=tool_handler,
        required_tool_names={"search_loinc_candidates"},
        max_tool_calls=1,
    )

    assert payload["concept_entries"] == []
    assert handled_calls == [
        ("search_loinc_candidates", {"query": "Hemoglobin   A1c", "max_results": 3})
    ]
    assert len(traces) == 2
    assert traces[0]["cached"] is False
    assert traces[1]["cached"] is True
    assert traces[1]["counted_against_budget"] is False
