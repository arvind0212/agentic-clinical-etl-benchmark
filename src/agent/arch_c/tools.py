"""Tool registry for Architecture C."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from src.agent.arch_b.tools import build_tool_handler as build_arch_b_tool_handler
from src.agent.arch_c.finalizer import (
    SemanticFinalizationError,
    finalize_semantic_output,
)
from src.agent.arch_c.sandbox import Sandbox
from src.agent.arch_c.validator import validate_output

ALLOWLIST_DOMAINS = (
    "hl7.org",
    "loinc.org",
    "rxnav.nlm.nih.gov",
    "ohdsi.github.io",
    "athena.ohdsi.org",
    "learn.microsoft.com",
    "docs.python.org",
    "pandas.pydata.org",
    "numpy.org",
)
_MAX_READ_BYTES = 256 * 1024
ArchCToolProfile = Literal["full", "core"]
ARCH_C_TOOL_PROFILES = ("full", "core")


@dataclass
class FinalizeState:
    finalized: bool = False
    notes: str = ""


def build_tool_specs(
    target_table: str,
    *,
    tool_profile: ArchCToolProfile = "full",
) -> list[dict[str, Any]]:
    if tool_profile not in ARCH_C_TOOL_PROFILES:
        raise ValueError(
            f"Unsupported Architecture C tool profile {tool_profile!r}; "
            f"expected one of {', '.join(ARCH_C_TOOL_PROFILES)}."
        )
    specs = [
        _function_tool(
            "bash",
            "Run a bash command inside the sandbox workspace.",
            {
                "type": "object",
                "properties": {
                    "cmd": {"type": "string"},
                    "timeout_s": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 300,
                        "default": 60,
                    },
                },
                "required": ["cmd"],
                "additionalProperties": False,
            },
        ),
        _function_tool(
            "python",
            "Run inline Python inside the sandbox workspace.",
            {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "timeout_s": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 300,
                        "default": 60,
                    },
                },
                "required": ["code"],
                "additionalProperties": False,
            },
        ),
        _function_tool(
            "read_file",
            "Read a UTF-8 text file from input/, scratch/, or output/.",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "max_bytes": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": _MAX_READ_BYTES,
                        "default": 65536,
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        ),
        _function_tool(
            "write_file",
            "Write a UTF-8 text file under scratch/ or output/.",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        ),
        _function_tool(
            "edit_file",
            "Replace one exact text span in a file under scratch/ or output/.",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old": {"type": "string"},
                    "new": {"type": "string"},
                },
                "required": ["path", "old", "new"],
                "additionalProperties": False,
            },
        ),
        _function_tool(
            "list_dir",
            "List entries inside a workspace directory.",
            {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "default": "."},
                },
                "additionalProperties": False,
            },
        ),
    ]
    if tool_profile == "full":
        specs.extend(
            [
                _function_tool(
                    "web_search",
                    (
                        "Search the web via Azure Responses API web_search when "
                        "available, with Tavily as fallback."
                    ),
                    {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "max_results": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": 10,
                                "default": 5,
                            },
                        },
                        "required": ["query"],
                        "additionalProperties": False,
                    },
                ),
                _function_tool(
                    "fetch_url",
                    "Fetch a page from the allowlisted documentation/reference domains.",
                    {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string"},
                        },
                        "required": ["url"],
                        "additionalProperties": False,
                    },
                ),
            ]
        )
    specs.extend(build_arch_b_tool_specs(target_table))
    specs.extend(
        [
            _function_tool(
                "run_validator",
                "Validate the current output/ artifacts for the active target table.",
                {
                    "type": "object",
                    "properties": {
                        "target_table": {
                            "type": "string",
                            "enum": [target_table],
                            "default": target_table,
                        }
                    },
                    "additionalProperties": False,
                },
            ),
            _function_tool(
                "finalize",
                "Mark the run complete after validator passes.",
                {
                    "type": "object",
                    "properties": {
                        "notes": {"type": "string", "default": ""},
                    },
                    "additionalProperties": False,
                },
            ),
        ]
    )
    return specs


def build_tool_handler(
    target_table: str,
    *,
    sandbox: Sandbox,
    output_dir: Path,
    benchmark_reference_dir: Path | None,
    concept_id_offset: int = 2_000_000_000,
    azure_openai_client: Any | None = None,
    azure_openai_deployment: str | None = None,
    tavily_client: Any | None = None,
    umls_client: Any | None = None,
    rxnav_client: Any | None = None,
    finalize_flag: FinalizeState | None = None,
) -> Callable[[str, dict[str, Any]], dict[str, Any]]:
    finalize_flag = finalize_flag or FinalizeState()

    def dispatch(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            if tool_name == "bash":
                cmd = _require_text(arguments, "cmd")
                timeout_s = _bounded_int(arguments.get("timeout_s", 60), "timeout_s", 1, 300)
                result = sandbox.exec(["bash", "-lc", cmd], timeout_s=timeout_s)
                return {"status": "ok", **result.to_dict()}
            if tool_name == "python":
                code = _require_text(arguments, "code")
                timeout_s = _bounded_int(arguments.get("timeout_s", 60), "timeout_s", 1, 300)
                result = sandbox.exec(["python", "-c", code], timeout_s=timeout_s)
                return {"status": "ok", **result.to_dict()}
            if tool_name == "read_file":
                path = _require_text(arguments, "path")
                max_bytes = _bounded_int(
                    arguments.get("max_bytes", 65536),
                    "max_bytes",
                    1,
                    _MAX_READ_BYTES,
                )
                return {
                    "status": "ok",
                    "path": path,
                    "content": sandbox.read_text(path, max_bytes=max_bytes),
                }
            if tool_name == "write_file":
                path = _require_text(arguments, "path")
                content = str(arguments.get("content", ""))
                sandbox.write_text(path, content)
                return {"status": "ok", "path": path, "bytes_written": len(content.encode("utf-8"))}
            if tool_name == "edit_file":
                path = _require_text(arguments, "path")
                old = str(arguments.get("old", ""))
                new = str(arguments.get("new", ""))
                original = sandbox.read_text(path, max_bytes=_MAX_READ_BYTES)
                if old not in original:
                    return _error("edit_miss", f"Exact text not found in {path!r}.")
                sandbox.write_text(path, original.replace(old, new, 1))
                return {"status": "ok", "path": path}
            if tool_name == "list_dir":
                path = str(arguments.get("path", "."))
                return {"status": "ok", "path": path, "entries": sandbox.list_dir(path)}
            if tool_name == "web_search":
                return _web_search(
                    azure_openai_client=azure_openai_client,
                    azure_openai_deployment=azure_openai_deployment,
                    tavily_client=tavily_client,
                    query=_require_text(arguments, "query"),
                    max_results=_bounded_int(
                        arguments.get("max_results", 5),
                        "max_results",
                        1,
                        10,
                    ),
                )
            if tool_name == "fetch_url":
                return _fetch_url(_require_text(arguments, "url"))
            if tool_name in {
                "search_loinc_candidates",
                "get_loinc_candidate_evidence",
                "resolve_rxnorm_candidates",
            }:
                terminology_handler = build_arch_b_tool_handler(
                    target_table,
                    umls_client=umls_client,
                    rxnav_client=rxnav_client,
                )
                return terminology_handler(tool_name, arguments)
            if tool_name == "run_validator":
                requested_table = str(arguments.get("target_table", target_table) or target_table)
                if requested_table != target_table:
                    return _error(
                        "validation",
                        f"run_validator only supports target_table={target_table!r} in this run.",
                    )
                finalizer_result = _run_finalizer(
                    target_table=target_table,
                    output_dir=output_dir,
                    benchmark_reference_dir=benchmark_reference_dir,
                    concept_id_offset=concept_id_offset,
                )
                if finalizer_result["status"] != "ok":
                    return finalizer_result
                return validate_output(
                    target_table=target_table,
                    output_dir=output_dir,
                    benchmark_reference_dir=benchmark_reference_dir,
                )
            if tool_name == "finalize":
                finalizer_result = _run_finalizer(
                    target_table=target_table,
                    output_dir=output_dir,
                    benchmark_reference_dir=benchmark_reference_dir,
                    concept_id_offset=concept_id_offset,
                )
                if finalizer_result["status"] != "ok":
                    return finalizer_result
                validator_result = validate_output(
                    target_table=target_table,
                    output_dir=output_dir,
                    benchmark_reference_dir=benchmark_reference_dir,
                )
                if validator_result["status"] != "ok":
                    return {
                        "status": "error",
                        "rule": "validation",
                        "message": "Validator failed; fix findings before finalize.",
                        "validator": validator_result,
                    }
                finalize_flag.finalized = True
                finalize_flag.notes = str(arguments.get("notes", "") or "")
                return {
                    "status": "ok",
                    "finalized": True,
                    "notes": finalize_flag.notes,
                    "finalizer": finalizer_result["finalizer"],
                }
            return _error("unknown_tool", f"Unsupported tool {tool_name!r}.")
        except Exception as exc:
            return _error(type(exc).__name__, str(exc))

    return dispatch


def _run_finalizer(
    *,
    target_table: str,
    output_dir: Path,
    benchmark_reference_dir: Path | None,
    concept_id_offset: int,
) -> dict[str, Any]:
    try:
        result = finalize_semantic_output(
            target_table=target_table,
            output_dir=output_dir,
            benchmark_reference_dir=benchmark_reference_dir,
            concept_id_offset=concept_id_offset,
        )
    except (SemanticFinalizationError, FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        return {
            "status": "error",
            "findings": [
                {
                    "rule": "semantic_finalization",
                    "severity": "error",
                    "count": 1,
                    "sample": [str(exc)],
                }
            ],
        }
    return {"status": "ok", "finalizer": result}


def _web_search(
    *,
    azure_openai_client: Any | None,
    azure_openai_deployment: str | None,
    tavily_client: Any | None,
    query: str,
    max_results: int,
) -> dict[str, Any]:
    if azure_openai_client is not None and azure_openai_deployment:
        try:
            return _azure_native_web_search(
                client=azure_openai_client,
                deployment=azure_openai_deployment,
                query=query,
                max_results=max_results,
            )
        except Exception as exc:
            if tavily_client is None:
                return _error(
                    "azure_web_search_error",
                    "Azure-native web_search failed and no Tavily fallback is configured: "
                    f"{exc}",
                )
    if tavily_client is None:
        return _error(
            "unavailable",
            "web_search is unavailable because neither Azure-native web_search nor "
            "Tavily is configured.",
        )
    raw = tavily_client.search(query=query, max_results=max_results)
    if isinstance(raw, dict):
        results = raw.get("results") or raw.get("data") or []
    else:
        results = raw
    normalized = []
    for item in list(results)[:max_results]:
        if isinstance(item, dict):
            normalized.append(
                {
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "content": item.get("content", "") or item.get("snippet", ""),
                }
            )
        else:
            normalized.append({"title": str(item), "url": "", "content": ""})
    return {"status": "ok", "backend": "tavily", "query": query, "results": normalized}


def _azure_native_web_search(
    *,
    client: Any,
    deployment: str,
    query: str,
    max_results: int,
) -> dict[str, Any]:
    response = client.responses.create(
        model=deployment,
        input=query,
        tools=[{"type": "web_search"}],
    )
    payload = response.model_dump() if hasattr(response, "model_dump") else {}
    output_text = str(getattr(response, "output_text", "") or "").strip()
    citations = _extract_web_citations(payload)
    results = []
    for item in citations[:max_results]:
        results.append(
            {
                "title": item.get("title", "") or item.get("url", ""),
                "url": item.get("url", ""),
                "content": item.get("content", "") or item.get("quote", ""),
            }
        )
    if not results and output_text:
        results.append(
            {
                "title": "Azure web_search summary",
                "url": "",
                "content": output_text,
            }
        )
    return {
        "status": "ok",
        "backend": "azure_responses_web_search",
        "query": query,
        "response_id": payload.get("id"),
        "output_text": output_text,
        "results": results,
    }


def _extract_web_citations(payload: Any) -> list[dict[str, str]]:
    citations: list[dict[str, str]] = []

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            url = str(node.get("url", "") or "").strip()
            title = str(node.get("title", "") or "").strip()
            quote = str(node.get("quote", "") or node.get("text", "") or "").strip()
            if url:
                citations.append(
                    {
                        "url": url,
                        "title": title,
                        "quote": quote,
                        "content": quote,
                    }
                )
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(payload)

    deduped: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in citations:
        key = (item["url"], item.get("quote", ""))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def _fetch_url(url: str) -> dict[str, Any]:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return _error("allowlist", f"Unsupported URL scheme for {url!r}.")
    host = (parsed.hostname or "").lower()
    if not _host_is_allowlisted(host):
        joined = ", ".join(ALLOWLIST_DOMAINS)
        return _error("allowlist", f"Host {host!r} is not in the fetch allowlist: {joined}.")

    request = Request(url, headers={"User-Agent": "agentic-etl-benchmark/arch-c"})
    with urlopen(request, timeout=20) as response:
        charset = response.headers.get_content_charset() or "utf-8"
        text = response.read(_MAX_READ_BYTES).decode(charset, errors="replace")
        return {
            "status": "ok",
            "url": url,
            "final_url": response.geturl(),
            "content_type": response.headers.get("Content-Type", ""),
            "content": text,
        }


def _host_is_allowlisted(host: str) -> bool:
    return any(host == allowed or host.endswith(f".{allowed}") for allowed in ALLOWLIST_DOMAINS)


def _function_tool(name: str, description: str, parameters: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


def build_arch_b_tool_specs(target_table: str) -> list[dict[str, Any]]:
    from src.agent.arch_b.tools import build_tool_specs as build_arch_b_tool_specs_impl

    return build_arch_b_tool_specs_impl(target_table)


def _require_text(arguments: dict[str, Any], field_name: str) -> str:
    value = str(arguments.get(field_name, "")).strip()
    if not value:
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value


def _bounded_int(value: Any, field_name: str, minimum: int, maximum: int) -> int:
    parsed = int(value)
    if parsed < minimum or parsed > maximum:
        raise ValueError(f"{field_name} must be between {minimum} and {maximum}.")
    return parsed


def _error(error_type: str, message: str) -> dict[str, str]:
    return {"status": "error", "error_type": error_type, "message": message}


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        json.dump(row, handle, sort_keys=True)
        handle.write("\n")
