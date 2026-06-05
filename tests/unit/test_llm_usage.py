from __future__ import annotations

from types import SimpleNamespace

from src.agent.usage import LLMUsageCollector, extract_usage, merge_usage_rows


def test_extract_usage_from_object_response_with_cached_tokens() -> None:
    response = SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=25,
            total_tokens=125,
            prompt_tokens_details=SimpleNamespace(cached_tokens=40),
        )
    )

    usage = extract_usage(response)

    assert usage["usage_reported"] is True
    assert usage["input_tokens"] == 100
    assert usage["cached_input_tokens"] == 40
    assert usage["cached_input_tokens_reported"] is True
    assert usage["uncached_input_tokens"] == 60
    assert usage["output_tokens"] == 25
    assert usage["total_tokens"] == 125


def test_extract_usage_from_dict_response_without_cached_details() -> None:
    response = {
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        }
    }

    usage = extract_usage(response)

    assert usage["input_tokens"] == 10
    assert usage["cached_input_tokens"] == 0
    assert usage["cached_input_tokens_reported"] is False
    assert usage["uncached_input_tokens"] == 10
    assert usage["output_tokens"] == 5
    assert usage["total_tokens"] == 15


def test_extract_usage_supports_input_output_token_names() -> None:
    response = {
        "usage": {
            "input_tokens": 20,
            "output_tokens": 7,
            "input_tokens_details": {"cached_tokens": 3},
        }
    }

    usage = extract_usage(response)

    assert usage["input_tokens"] == 20
    assert usage["cached_input_tokens"] == 3
    assert usage["uncached_input_tokens"] == 17
    assert usage["output_tokens"] == 7
    assert usage["total_tokens"] == 27


def test_extract_usage_marks_missing_usage() -> None:
    usage = extract_usage({})

    assert usage["usage_reported"] is False
    assert usage["input_tokens"] == 0
    assert usage["cached_input_tokens_reported"] is False


def test_merge_usage_rows_aggregates_multiple_turns() -> None:
    rows = [
        {
            "usage_reported": True,
            "input_tokens": 100,
            "cached_input_tokens": 20,
            "cached_input_tokens_reported": True,
            "uncached_input_tokens": 80,
            "output_tokens": 10,
            "total_tokens": 110,
        },
        {
            "usage_reported": False,
            "input_tokens": 0,
            "cached_input_tokens": 0,
            "cached_input_tokens_reported": False,
            "uncached_input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
        },
    ]

    aggregate = merge_usage_rows(rows)

    assert aggregate["turns"] == 2
    assert aggregate["input_tokens"] == 100
    assert aggregate["cached_input_tokens"] == 20
    assert aggregate["cached_input_tokens_reported"] is True
    assert aggregate["uncached_input_tokens"] == 80
    assert aggregate["output_tokens"] == 10
    assert aggregate["usage_reported_turns"] == 1
    assert aggregate["usage_missing_turns"] == 1


def test_collector_metadata_contains_aggregate_and_per_turn_rows() -> None:
    collector = LLMUsageCollector(model_deployment="gpt-test")
    collector.record_response(
        {"usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}},
        call_kind="arch_a_mapping",
    )

    metadata = collector.to_metadata()

    assert metadata["schema_version"] == 1
    assert metadata["provider"] == "azure_openai"
    assert metadata["model_deployment"] == "gpt-test"
    assert metadata["turns"] == 1
    assert metadata["input_tokens"] == 12
    assert metadata["output_tokens"] == 4
    assert metadata["per_turn"][0]["call_kind"] == "arch_a_mapping"
