from __future__ import annotations

from pathlib import Path

from src.agent.arch_c.sandbox import ExecResult
from src.agent.arch_c.tools import (
    FinalizeState,
    _extract_web_citations,
    build_tool_handler,
    build_tool_specs,
)


class _FakeSandbox:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def exec(self, argv: list[str], *, timeout_s: int) -> ExecResult:
        return ExecResult(
            argv=argv,
            exit_code=0,
            stdout=f"ran {' '.join(argv)}",
            stderr="",
            timed_out=False,
            duration_ms=min(timeout_s, 1),
        )

    def read_text(self, rel_path: str, *, max_bytes: int) -> str:
        path = self.root / rel_path
        data = path.read_text(encoding="utf-8")
        if len(data.encode("utf-8")) > max_bytes:
            raise ValueError("too large")
        return data

    def write_text(self, rel_path: str, content: str) -> None:
        if rel_path.startswith("input/"):
            raise ValueError("read only")
        path = self.root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def list_dir(self, rel_path: str) -> list[str]:
        path = self.root / rel_path
        return sorted(entry.name for entry in path.iterdir())


class _FakeAzureResponse:
    def __init__(self, *, output_text: str = "", payload: dict | None = None) -> None:
        self.output_text = output_text
        self._payload = payload or {}

    def model_dump(self) -> dict:
        return self._payload


class _FakeResponsesAPI:
    def __init__(self, response: _FakeAzureResponse | None = None, error: Exception | None = None) -> None:
        self._response = response
        self._error = error
        self.calls: list[dict] = []

    def create(self, **kwargs):  # noqa: ANN003
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        assert self._response is not None
        return self._response


class _FakeAzureClient:
    def __init__(self, responses_api: _FakeResponsesAPI) -> None:
        self.responses = responses_api


class _FakeTavilyClient:
    def __init__(self, payload: dict | list) -> None:
        self.payload = payload
        self.calls: list[dict] = []

    def search(self, **kwargs):  # noqa: ANN003
        self.calls.append(kwargs)
        return self.payload


def _tool_names(specs: list[dict]) -> set[str]:
    return {spec["function"]["name"] for spec in specs}


def test_build_tool_specs_core_excludes_web_tools() -> None:
    names = _tool_names(build_tool_specs("measurement", tool_profile="core"))

    assert "web_search" not in names
    assert "fetch_url" not in names
    assert "run_validator" in names
    assert "finalize" in names
    assert "search_loinc_candidates" in names


def test_build_tool_specs_full_includes_web_tools() -> None:
    names = _tool_names(build_tool_specs("measurement", tool_profile="full"))

    assert "web_search" in names
    assert "fetch_url" in names


def test_tool_handler_rejects_path_traversal(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    handler = build_tool_handler(
        "measurement",
        sandbox=_FakeSandbox(tmp_path / "workspace"),
        output_dir=output_dir,
        benchmark_reference_dir=tmp_path / "benchmark",
        tavily_client=None,
        umls_client=object(),
        rxnav_client=None,
        finalize_flag=FinalizeState(),
    )

    result = handler("write_file", {"path": "input/nope.txt", "content": "x"})

    assert result["status"] == "error"


def test_fetch_url_enforces_allowlist(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    handler = build_tool_handler(
        "measurement",
        sandbox=_FakeSandbox(tmp_path / "workspace"),
        output_dir=output_dir,
        benchmark_reference_dir=tmp_path / "benchmark",
        tavily_client=None,
        umls_client=object(),
        rxnav_client=None,
        finalize_flag=FinalizeState(),
    )

    denied = handler("fetch_url", {"url": "https://example.com/"})

    assert denied["status"] == "error"
    assert denied["error_type"] == "allowlist"


def test_run_validator_surfaces_broken_output(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    benchmark_dir = tmp_path / "benchmark"
    benchmark_dir.mkdir()

    handler = build_tool_handler(
        "measurement",
        sandbox=_FakeSandbox(tmp_path / "workspace"),
        output_dir=output_dir,
        benchmark_reference_dir=benchmark_dir,
        tavily_client=None,
        umls_client=object(),
        rxnav_client=None,
        finalize_flag=FinalizeState(),
    )

    result = handler("run_validator", {"target_table": "measurement"})

    assert result["status"] == "error"
    assert any(finding["rule"] == "semantic_finalization" for finding in result["findings"])


def test_web_search_prefers_azure_native_backend(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    azure_payload = {
        "id": "resp_123",
        "output": [
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "annotations": [
                            {
                                "type": "url_citation",
                                "title": "Azure Responses",
                                "url": "https://learn.microsoft.com/example",
                                "text": "Built-in web search",
                            },
                            {
                                "type": "url_citation",
                                "title": "Azure Responses",
                                "url": "https://learn.microsoft.com/example",
                                "text": "Built-in web search",
                            },
                            {
                                "type": "url_citation",
                                "title": "Pricing",
                                "url": "https://azure.microsoft.com/pricing",
                                "quote": "Grounding with Bing Search",
                            },
                        ],
                    }
                ],
            }
        ],
    }
    responses_api = _FakeResponsesAPI(
        response=_FakeAzureResponse(output_text="summary", payload=azure_payload)
    )
    azure_client = _FakeAzureClient(responses_api)
    tavily_client = _FakeTavilyClient(payload={"results": []})
    handler = build_tool_handler(
        "measurement",
        sandbox=_FakeSandbox(tmp_path / "workspace"),
        output_dir=output_dir,
        benchmark_reference_dir=tmp_path / "benchmark",
        azure_openai_client=azure_client,
        azure_openai_deployment="gpt-5.4",
        tavily_client=tavily_client,
        umls_client=object(),
        rxnav_client=None,
        finalize_flag=FinalizeState(),
    )

    result = handler("web_search", {"query": "azure responses web search", "max_results": 5})

    assert result["status"] == "ok"
    assert result["backend"] == "azure_responses_web_search"
    assert result["response_id"] == "resp_123"
    assert len(result["results"]) == 2
    assert result["results"][0]["url"] == "https://learn.microsoft.com/example"
    assert tavily_client.calls == []
    assert responses_api.calls == [
        {
            "model": "gpt-5.4",
            "input": "azure responses web search",
            "tools": [{"type": "web_search"}],
        }
    ]


def test_web_search_falls_back_to_tavily_on_azure_failure(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    azure_client = _FakeAzureClient(_FakeResponsesAPI(error=RuntimeError("unsupported")))
    tavily_client = _FakeTavilyClient(
        payload={
            "results": [
                {
                    "title": "Fallback result",
                    "url": "https://example.com/fallback",
                    "content": "fallback content",
                }
            ]
        }
    )
    handler = build_tool_handler(
        "measurement",
        sandbox=_FakeSandbox(tmp_path / "workspace"),
        output_dir=output_dir,
        benchmark_reference_dir=tmp_path / "benchmark",
        azure_openai_client=azure_client,
        azure_openai_deployment="gpt-5.4",
        tavily_client=tavily_client,
        umls_client=object(),
        rxnav_client=None,
        finalize_flag=FinalizeState(),
    )

    result = handler("web_search", {"query": "fallback query", "max_results": 3})

    assert result["status"] == "ok"
    assert result["backend"] == "tavily"
    assert result["results"] == [
        {
            "title": "Fallback result",
            "url": "https://example.com/fallback",
            "content": "fallback content",
        }
    ]
    assert tavily_client.calls == [{"query": "fallback query", "max_results": 3}]


def test_web_search_returns_error_when_azure_fails_without_fallback(tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    azure_client = _FakeAzureClient(_FakeResponsesAPI(error=RuntimeError("unsupported")))
    handler = build_tool_handler(
        "measurement",
        sandbox=_FakeSandbox(tmp_path / "workspace"),
        output_dir=output_dir,
        benchmark_reference_dir=tmp_path / "benchmark",
        azure_openai_client=azure_client,
        azure_openai_deployment="gpt-5.4",
        tavily_client=None,
        umls_client=object(),
        rxnav_client=None,
        finalize_flag=FinalizeState(),
    )

    result = handler("web_search", {"query": "no fallback", "max_results": 3})

    assert result["status"] == "error"
    assert result["error_type"] == "azure_web_search_error"
    assert "no Tavily fallback" in result["message"]


def test_extract_web_citations_dedupes_nested_annotations() -> None:
    payload = {
        "output": [
            {
                "content": [
                    {
                        "annotations": [
                            {
                                "url": "https://learn.microsoft.com/a",
                                "title": "Doc A",
                                "text": "shared quote",
                            },
                            {
                                "url": "https://learn.microsoft.com/a",
                                "title": "Doc A",
                                "quote": "shared quote",
                            },
                            {
                                "url": "https://learn.microsoft.com/b",
                                "title": "Doc B",
                                "quote": "other quote",
                            },
                        ]
                    }
                ]
            }
        ]
    }

    citations = _extract_web_citations(payload)

    assert citations == [
        {
            "url": "https://learn.microsoft.com/a",
            "title": "Doc A",
            "quote": "shared quote",
            "content": "shared quote",
        },
        {
            "url": "https://learn.microsoft.com/b",
            "title": "Doc B",
            "quote": "other quote",
            "content": "other quote",
        },
    ]
