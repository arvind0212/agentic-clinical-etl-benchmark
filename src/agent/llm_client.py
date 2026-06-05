"""Azure Foundry / Azure OpenAI client helpers for the ETL agent."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Callable

from dotenv import load_dotenv

from src.agent.usage import LLMUsageCollector

logger = logging.getLogger(__name__)


class ToolExecutionError(RuntimeError):
    """Raised when a local tool invocation fails during Architecture B execution."""


class ToolPolicyError(RuntimeError):
    """Raised when the model violates the explicit Architecture B tool-use policy."""


def load_env() -> None:
    """Load .env file from project root."""
    from src.utils.config import project_root

    env_path = project_root() / ".env"
    load_dotenv(env_path)


def create_client():
    """Create an AzureOpenAI client from environment variables.

    Supported env vars:
        AZURE_FOUNDRY_ENDPOINT / AZURE_OPENAI_ENDPOINT
        AZURE_FOUNDRY_API_KEY / AZURE_OPENAI_API_KEY
        AZURE_FOUNDRY_API_VERSION / AZURE_OPENAI_API_VERSION
    """
    from openai import AzureOpenAI

    endpoint = _get_required_env("AZURE_FOUNDRY_ENDPOINT", "AZURE_OPENAI_ENDPOINT").rstrip("/")
    # Strip trailing /openai if present — the SDK appends it automatically
    if endpoint.endswith("/openai"):
        endpoint = endpoint[: -len("/openai")]

    return AzureOpenAI(
        azure_endpoint=endpoint,
        api_key=_get_required_env("AZURE_FOUNDRY_API_KEY", "AZURE_OPENAI_API_KEY"),
        api_version=(
            os.environ.get("AZURE_FOUNDRY_API_VERSION")
            or os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
        ),
    )


def resolve_model_deployment(model: str | None, *, default: str = "gpt-5.4") -> str:
    """Resolve the selected Foundry deployment name.

    Precedence:
      1. explicit CLI argument
      2. AZURE_FOUNDRY_DEPLOYMENT
      3. AZURE_OPENAI_DEPLOYMENT
      4. hardcoded default
    """
    return (
        model
        or os.environ.get("AZURE_FOUNDRY_DEPLOYMENT")
        or os.environ.get("AZURE_OPENAI_DEPLOYMENT")
        or default
    )


def _get_required_env(*names: str) -> str:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    joined = ", ".join(names)
    raise KeyError(f"Missing required environment variable. Set one of: {joined}")


def call_llm(
    client,
    system_prompt: str,
    user_prompt: str,
    deployment: str,
    *,
    temperature: float = 0.0,
    usage_collector: LLMUsageCollector | None = None,
    call_kind: str = "chat_completion",
) -> dict:
    """Call Azure OpenAI and return parsed JSON response.

    Raises ValueError if the response cannot be parsed as JSON.
    """
    logger.info("Calling LLM deployment=%s (temperature=%.1f)", deployment, temperature)

    response = client.chat.completions.create(
        model=deployment,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
    )
    if usage_collector is not None:
        usage_collector.record_response(response, call_kind=call_kind)

    raw_text = response.choices[0].message.content
    logger.debug("Raw LLM response:\n%s", raw_text)

    return _extract_json(raw_text)


def call_llm_with_tools(
    client,
    system_prompt: str,
    user_prompt: str,
    deployment: str,
    *,
    tools: list[dict[str, Any]],
    tool_handler: Callable[[str, dict[str, Any]], dict[str, Any]],
    required_tool_names: set[str] | None = None,
    temperature: float = 0.0,
    max_tool_calls: int = 12,
    usage_collector: LLMUsageCollector | None = None,
    call_kind: str = "arch_b_tool_loop",
) -> tuple[dict, list[dict[str, Any]]]:
    """Call the LLM with function tools and return the final JSON plus tool traces."""
    logger.info(
        "Calling LLM deployment=%s with %d tools (temperature=%.1f)",
        deployment,
        len(tools),
        temperature,
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    traces: list[dict[str, Any]] = []
    tool_calls_seen = 0
    model_turn_index = 0
    tool_result_cache: dict[str, dict[str, Any]] = {}

    while True:
        model_turn_index += 1
        response = client.chat.completions.create(
            model=deployment,
            messages=messages,
            tools=tools,
            temperature=temperature,
        )
        if usage_collector is not None:
            usage_collector.record_response(
                response,
                call_kind=call_kind,
                turn_index=model_turn_index,
            )
        message = _extract_message(response)
        content = _coerce_message_text(_message_get(message, "content"))
        tool_calls = _extract_tool_calls(message)

        if not tool_calls:
            final_payload = _extract_json(content or "")
            if required_tool_names:
                used_names = {trace["tool_name"] for trace in traces}
                if not required_tool_names & used_names:
                    required = ", ".join(sorted(required_tool_names))
                    raise ToolPolicyError(
                        "Architecture B required terminology tool use before finalizing "
                        f"the mapping spec. Required any of: {required}."
                    )
            return final_payload, traces

        messages.append(
            {
                "role": "assistant",
                "content": content or "",
                "tool_calls": [
                    {
                        "id": tool_call["id"],
                        "type": "function",
                        "function": {
                            "name": tool_call["name"],
                            "arguments": json.dumps(tool_call["arguments"], sort_keys=True),
                        },
                    }
                    for tool_call in tool_calls
                ],
            }
        )

        for tool_call in tool_calls:
            cache_key = _tool_cache_key(tool_call["name"], tool_call["arguments"])
            trace = {
                "tool_call_id": tool_call["id"],
                "tool_name": tool_call["name"],
                "arguments": tool_call["arguments"],
            }
            if cache_key in tool_result_cache:
                result = tool_result_cache[cache_key]
                trace["cached"] = True
                trace["counted_against_budget"] = False
            else:
                if tool_calls_seen + 1 > max_tool_calls:
                    raise ToolPolicyError(
                        f"Architecture B exceeded max_tool_calls={max_tool_calls}."
                    )
                tool_calls_seen += 1
                trace["cached"] = False
                trace["counted_against_budget"] = True
                try:
                    result = tool_handler(tool_call["name"], tool_call["arguments"])
                except Exception as exc:
                    trace["status"] = "error"
                    trace["error_type"] = type(exc).__name__
                    trace["error"] = str(exc)
                    traces.append(trace)
                    raise ToolExecutionError(
                        f"Architecture B tool {tool_call['name']} failed: {exc}"
                    ) from exc
                tool_result_cache[cache_key] = result

            trace["status"] = "ok"
            trace["result"] = result
            traces.append(trace)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": json.dumps(result, sort_keys=True),
                }
            )


def call_llm_react_loop(
    client,
    system_prompt: str,
    user_prompt: str,
    deployment: str,
    *,
    tools: list[dict[str, Any]],
    tool_handler: Callable[[str, dict[str, Any]], dict[str, Any]],
    temperature: float = 0.0,
    max_tool_calls: int = 40,
    wall_clock_s: int = 900,
    trace_callback: Callable[[dict[str, Any]], None] | None = None,
    usage_collector: LLMUsageCollector | None = None,
    call_kind: str = "arch_c_react_loop",
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, str]:
    """Drive a ReAct-style tool loop without requiring a JSON final assistant message."""
    logger.info(
        "Calling LLM deployment=%s with %d tools in ReAct mode (temperature=%.1f)",
        deployment,
        len(tools),
        temperature,
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    traces: list[dict[str, Any]] = []
    tool_calls_seen = 0
    model_turn_index = 0
    started = time.monotonic()
    finalize_payload: dict[str, Any] | None = None

    while True:
        if time.monotonic() - started > wall_clock_s:
            return traces, finalize_payload, "wall_clock_exceeded"

        model_turn_index += 1
        response = client.chat.completions.create(
            model=deployment,
            messages=messages,
            tools=tools,
            temperature=temperature,
        )
        if usage_collector is not None:
            usage_collector.record_response(
                response,
                call_kind=call_kind,
                turn_index=model_turn_index,
            )
        message = _extract_message(response)
        content = _coerce_message_text(_message_get(message, "content"))
        tool_calls = _extract_tool_calls(message)

        if not tool_calls:
            return traces, finalize_payload, "assistant_stopped"

        if tool_calls_seen + len(tool_calls) > max_tool_calls:
            return traces, finalize_payload, "max_tool_calls_exceeded"

        messages.append(
            {
                "role": "assistant",
                "content": content or "",
                "tool_calls": [
                    {
                        "id": tool_call["id"],
                        "type": "function",
                        "function": {
                            "name": tool_call["name"],
                            "arguments": json.dumps(tool_call["arguments"], sort_keys=True),
                        },
                    }
                    for tool_call in tool_calls
                ],
            }
        )

        for tool_call in tool_calls:
            tool_calls_seen += 1
            step_started = time.monotonic()
            result = tool_handler(tool_call["name"], tool_call["arguments"])
            trace = {
                "step": tool_calls_seen,
                "tool_call_id": tool_call["id"],
                "tool_name": tool_call["name"],
                "arguments": tool_call["arguments"],
                "status": result.get("status", "ok"),
                "result": result,
                "duration_ms": int((time.monotonic() - step_started) * 1000),
            }
            traces.append(trace)
            if trace_callback is not None:
                trace_callback(trace)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": json.dumps(result, sort_keys=True),
                }
            )
            if tool_call["name"] == "finalize" and result.get("status") == "ok":
                finalize_payload = result
                return traces, finalize_payload, "finalize"


def _extract_json(text: str) -> dict:
    """Extract JSON from LLM response, stripping markdown fences if present."""
    cleaned = text.strip()

    # Strip markdown code fences
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse LLM response as JSON: {e}\nResponse:\n{text}") from e


def _extract_message(response) -> Any:
    choices = _message_get(response, "choices")
    if not choices:
        raise ValueError("LLM response did not contain any choices.")
    first_choice = choices[0]
    message = _message_get(first_choice, "message")
    if message is None:
        raise ValueError("LLM response choice did not contain a message.")
    return message


def _tool_cache_key(tool_name: str, arguments: dict[str, Any]) -> str:
    normalized = {
        key: _normalize_tool_argument_value(tool_name, key, value)
        for key, value in sorted(arguments.items())
    }
    return f"{tool_name}:{json.dumps(normalized, sort_keys=True)}"


def _normalize_tool_argument_value(tool_name: str, key: str, value: Any) -> Any:
    if isinstance(value, str):
        text = re.sub(r"\s+", " ", value.strip())
        if tool_name in {"search_loinc_candidates", "resolve_rxnorm_candidates"} and key in {
            "query",
            "generic_name",
            "brand_name",
            "route",
            "form",
        }:
            return text.lower()
        return text
    if isinstance(value, list):
        return [_normalize_tool_argument_value(tool_name, key, item) for item in value]
    if isinstance(value, dict):
        return {
            child_key: _normalize_tool_argument_value(tool_name, child_key, child_value)
            for child_key, child_value in sorted(value.items())
        }
    return value


def _message_get(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _coerce_message_text(content: Any) -> str | None:
    if content is None:
        return None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if text:
                    chunks.append(str(text))
            else:
                text = getattr(item, "text", None)
                if text:
                    chunks.append(str(text))
        return "\n".join(chunks).strip() or None
    return str(content)


def _extract_tool_calls(message: Any) -> list[dict[str, Any]]:
    raw_tool_calls = _message_get(message, "tool_calls") or []
    parsed: list[dict[str, Any]] = []
    for raw_tool_call in raw_tool_calls:
        tool_call_id = _message_get(raw_tool_call, "id") or ""
        function = _message_get(raw_tool_call, "function")
        function_name = _message_get(function, "name") or ""
        raw_arguments = _message_get(function, "arguments") or "{}"
        try:
            arguments = json.loads(raw_arguments)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Failed to parse tool arguments for {function_name!r}: {raw_arguments}"
            ) from exc
        parsed.append(
            {
                "id": str(tool_call_id),
                "name": str(function_name),
                "arguments": arguments,
            }
        )
    return parsed
