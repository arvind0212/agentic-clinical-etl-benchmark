from __future__ import annotations

import json

import pytest

from src.agent.llm_client import call_llm, call_llm_react_loop, call_llm_with_tools
from src.agent.usage import LLMUsageCollector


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
    def __init__(self, message, *, prompt: int = 10, cached: int | None = 0, completion: int = 3):
        self.choices = [_FakeChoice(message)]
        details = None if cached is None else {"cached_tokens": cached}
        self.usage = {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
            "prompt_tokens_details": details,
        }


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


def test_call_llm_records_usage() -> None:
    collector = LLMUsageCollector(model_deployment="gpt-test")
    payload = call_llm(
        _FakeClient([
            _FakeResponse(_FakeMessage(content='{"ok": true}'), prompt=100, cached=25, completion=5)
        ]),
        "system",
        "user",
        "gpt-test",
        usage_collector=collector,
        call_kind="arch_a_mapping",
    )

    metadata = collector.to_metadata()
    assert payload == {"ok": True}
    assert metadata["input_tokens"] == 100
    assert metadata["cached_input_tokens"] == 25
    assert metadata["output_tokens"] == 5
    assert metadata["per_turn"][0]["call_kind"] == "arch_a_mapping"


def test_call_llm_records_usage_before_json_parse_failure() -> None:
    collector = LLMUsageCollector(model_deployment="gpt-test")

    with pytest.raises(ValueError):
        call_llm(
            _FakeClient([_FakeResponse(_FakeMessage(content="not json"), prompt=12, completion=1)]),
            "system",
            "user",
            "gpt-test",
            usage_collector=collector,
        )

    assert collector.to_metadata()["input_tokens"] == 12


def test_call_llm_with_tools_records_each_model_turn() -> None:
    collector = LLMUsageCollector(model_deployment="gpt-test")
    client = _FakeClient(
        [
            _FakeResponse(
                _FakeMessage(tool_calls=[_FakeToolCall("call-1", "search", {"query": "x"})]),
                prompt=20,
                completion=2,
            ),
            _FakeResponse(_FakeMessage(content='{"done": true}'), prompt=30, completion=4),
        ]
    )

    payload, traces = call_llm_with_tools(
        client,
        "system",
        "user",
        "gpt-test",
        tools=[],
        tool_handler=lambda name, arguments: {"status": "ok"},  # noqa: ARG005
        usage_collector=collector,
    )

    metadata = collector.to_metadata()
    assert payload == {"done": True}
    assert len(traces) == 1
    assert metadata["turns"] == 2
    assert metadata["input_tokens"] == 50
    assert [row["turn_index"] for row in metadata["per_turn"]] == [1, 2]


def test_call_llm_react_loop_records_turn_before_finalize() -> None:
    collector = LLMUsageCollector(model_deployment="gpt-test")
    client = _FakeClient(
        [
            _FakeResponse(
                _FakeMessage(tool_calls=[_FakeToolCall("call-1", "finalize", {"status": "ok"})]),
                prompt=40,
                completion=6,
            )
        ]
    )

    traces, finalize_payload, exit_reason = call_llm_react_loop(
        client,
        "system",
        "user",
        "gpt-test",
        tools=[],
        tool_handler=lambda name, arguments: {"status": "ok"},  # noqa: ARG005
        usage_collector=collector,
    )

    metadata = collector.to_metadata()
    assert exit_reason == "finalize"
    assert finalize_payload == {"status": "ok"}
    assert len(traces) == 1
    assert metadata["turns"] == 1
    assert metadata["input_tokens"] == 40
