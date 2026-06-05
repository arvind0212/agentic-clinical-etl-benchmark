from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path, PurePosixPath

import pandas as pd

from src.agent.arch_c.runner import run_single_table_arch_c
from src.agent.arch_c.sandbox import ExecResult
from src.agent.arch_c.tools import build_tool_handler as real_build_tool_handler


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


class _LocalSandbox:
    workspace_root = PurePosixPath("/workspace")

    def __init__(
        self,
        *,
        input_dir: Path,
        scratch_dir: Path,
        output_dir: Path,
        image: str,
    ) -> None:
        self.input_dir = input_dir
        self.scratch_dir = scratch_dir
        self.output_dir = output_dir
        self.image = image
        self.image_digest = "sha256:test"

    def start(self) -> None:
        self.input_dir.mkdir(parents=True, exist_ok=True)
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        workspace_root = self.input_dir.parent
        output_link = workspace_root / "output"
        if not output_link.exists():
            output_link.symlink_to(self.output_dir, target_is_directory=True)

    def stop(self) -> None:
        return

    def exec(self, argv: list[str], *, timeout_s: int) -> ExecResult:
        actual_argv = list(argv)
        if actual_argv and actual_argv[0] == "python":
            actual_argv[0] = sys.executable
        completed = subprocess.run(
            actual_argv,
            cwd=self.input_dir.parent,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return ExecResult(
            argv=argv,
            exit_code=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
            timed_out=False,
            duration_ms=0,
        )

    def read_text(self, rel_path: str, *, max_bytes: int) -> str:
        path = self._resolve(rel_path)
        data = path.read_text(encoding="utf-8")
        assert len(data.encode("utf-8")) <= max_bytes
        return data

    def write_text(self, rel_path: str, content: str) -> None:
        path = self._resolve(rel_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def list_dir(self, rel_path: str) -> list[str]:
        path = self._resolve(rel_path)
        return sorted(entry.name for entry in path.iterdir())

    def _resolve(self, rel_path: str) -> Path:
        rel = Path(rel_path)
        root = rel.parts[0]
        rest = rel.parts[1:]
        base = {
            "input": self.input_dir,
            "scratch": self.scratch_dir,
            "output": self.output_dir,
        }[root]
        return base.joinpath(*rest)


def test_run_single_table_arch_c_smoke(monkeypatch, tmp_path: Path) -> None:
    source_csv = tmp_path / "lab.csv"
    pd.DataFrame(
        [
            {
                "lab_result_id": "LABR-1",
                "patient_id": "PAT-1",
                "encounter_id": "ENC-1",
                "test_name": "Hemoglobin A1c",
                "result_num": "7.1",
                "collection_datetime": "2024-01-01T10:00:00Z",
            }
        ]
    ).to_csv(source_csv, index=False)

    transform_script = """
from pathlib import Path
import json
import pandas as pd

source = pd.read_csv("input/source/lab.csv", dtype=str)
Path("output/mapping_specs").mkdir(parents=True, exist_ok=True)
Path("output/semantic").mkdir(parents=True, exist_ok=True)
pd.DataFrame([
    {
        "lab_result_id": source.loc[0, "lab_result_id"],
        "patient_id": source.loc[0, "patient_id"],
        "encounter_id": source.loc[0, "encounter_id"],
        "measurement_date": "2024-01-01",
        "measurement_datetime": "2024-01-01T10:00:00Z",
        "value_as_number": source.loc[0, "result_num"],
        "unit_source_value": "%",
        "range_low": "",
        "range_high": "",
        "measurement_source_value": "4548-4",
        "value_source_value": source.loc[0, "result_num"],
    }
]).to_csv("output/semantic/measurement.csv", index=False)
Path("output/mapping_specs/measurement_spec.json").write_text(
    json.dumps(
        {
            "notes": "Smoke test review artifact",
            "execution_source": "output/transform_script.py",
            "concept_entries": [
                {
                    "concept_name": "Hemoglobin A1c",
                    "vocabulary_id": "LOINC",
                    "concept_code": "4548-4",
                    "domain_id": "Measurement",
                    "concept_class_id": "Lab Test",
                }
            ],
        },
        indent=2,
    ),
    encoding="utf-8",
)
"""
    responses = [
        _FakeResponse(
            _FakeMessage(
                tool_calls=[
                    _FakeToolCall(
                        "call-1",
                        "write_file",
                        {"path": "output/transform_script.py", "content": transform_script},
                    )
                ]
            )
        ),
        _FakeResponse(
            _FakeMessage(
                tool_calls=[
                    _FakeToolCall(
                        "call-2",
                        "python",
                        {"code": "exec(open('output/transform_script.py').read())"},
                    )
                ]
            )
        ),
        _FakeResponse(
            _FakeMessage(
                tool_calls=[
                    _FakeToolCall(
                        "call-3",
                        "run_validator",
                        {"target_table": "measurement"},
                    )
                ]
            )
        ),
        _FakeResponse(
            _FakeMessage(
                tool_calls=[_FakeToolCall("call-4", "finalize", {"notes": "validator clean"})]
            )
        ),
    ]

    monkeypatch.setattr("src.agent.arch_c.runner.load_env", lambda: None)
    monkeypatch.setattr("src.agent.arch_c.runner.create_client", lambda: _FakeClient(responses))

    summary = run_single_table_arch_c(
        source_csv=source_csv,
        target_table="measurement",
        output_dir=tmp_path / "agent_output",
        n_samples=1,
        sandbox_factory=_LocalSandbox,
    )

    assert summary["architecture"] == "c"
    assert summary["validator_passed"] is True
    assert summary["tool_call_count"] == 4
    assert Path(summary["semantic_file"]).exists()
    assert Path(summary["target_file"]).exists()
    assert Path(summary["spec_file"]).exists()
    assert Path(summary["concept_file"]).exists()
    trace_rows = [
        json.loads(line)
        for line in Path(summary["command_trace_file"]).read_text(encoding="utf-8").splitlines()
    ]
    assert [row["tool_name"] for row in trace_rows] == [
        "write_file",
        "python",
        "run_validator",
        "finalize",
    ]


def test_run_single_table_arch_c_passes_azure_web_search_context(
    monkeypatch,
    tmp_path: Path,
) -> None:
    source_csv = tmp_path / "lab.csv"
    pd.DataFrame(
        [
            {
                "lab_result_id": "LABR-1",
                "patient_id": "PAT-1",
                "encounter_id": "ENC-1",
                "test_name": "Hemoglobin A1c",
                "result_num": "7.1",
                "collection_datetime": "2024-01-01T10:00:00Z",
            }
        ]
    ).to_csv(source_csv, index=False)

    transform_script = """
from pathlib import Path
import json
import pandas as pd

source = pd.read_csv("input/source/lab.csv", dtype=str)
Path("output/mapping_specs").mkdir(parents=True, exist_ok=True)
Path("output/semantic").mkdir(parents=True, exist_ok=True)
pd.DataFrame([
    {
        "lab_result_id": source.loc[0, "lab_result_id"],
        "patient_id": source.loc[0, "patient_id"],
        "encounter_id": source.loc[0, "encounter_id"],
        "measurement_date": "2024-01-01",
        "measurement_datetime": "2024-01-01T10:00:00Z",
        "value_as_number": source.loc[0, "result_num"],
        "unit_source_value": "%",
        "range_low": "",
        "range_high": "",
        "measurement_source_value": "4548-4",
        "value_source_value": source.loc[0, "result_num"],
    }
]).to_csv("output/semantic/measurement.csv", index=False)
Path("output/mapping_specs/measurement_spec.json").write_text(
    json.dumps(
        {
            "notes": "Smoke test review artifact",
            "execution_source": "output/transform_script.py",
            "concept_entries": [
                {
                    "concept_name": "Hemoglobin A1c",
                    "vocabulary_id": "LOINC",
                    "concept_code": "4548-4",
                    "domain_id": "Measurement",
                    "concept_class_id": "Lab Test",
                }
            ],
        },
        indent=2,
    ),
    encoding="utf-8",
)
"""
    responses = [
        _FakeResponse(
            _FakeMessage(
                tool_calls=[
                    _FakeToolCall(
                        "call-1",
                        "write_file",
                        {"path": "output/transform_script.py", "content": transform_script},
                    )
                ]
            )
        ),
        _FakeResponse(
            _FakeMessage(
                tool_calls=[
                    _FakeToolCall(
                        "call-2",
                        "python",
                        {"code": "exec(open('output/transform_script.py').read())"},
                    )
                ]
            )
        ),
        _FakeResponse(
            _FakeMessage(
                tool_calls=[
                    _FakeToolCall(
                        "call-3",
                        "run_validator",
                        {"target_table": "measurement"},
                    )
                ]
            )
        ),
        _FakeResponse(
            _FakeMessage(
                tool_calls=[_FakeToolCall("call-4", "finalize", {"notes": "validator clean"})]
            )
        ),
    ]

    captured: dict[str, object] = {}
    sentinel_client = _FakeClient(responses)

    def _capturing_build_tool_handler(*args, **kwargs):  # noqa: ANN002, ANN003
        captured["azure_openai_client"] = kwargs.get("azure_openai_client")
        captured["azure_openai_deployment"] = kwargs.get("azure_openai_deployment")
        return real_build_tool_handler(*args, **kwargs)

    monkeypatch.setattr("src.agent.arch_c.runner.load_env", lambda: None)
    monkeypatch.setattr("src.agent.arch_c.runner.create_client", lambda: sentinel_client)
    monkeypatch.setattr("src.agent.arch_c.runner.build_tool_handler", _capturing_build_tool_handler)

    summary = run_single_table_arch_c(
        source_csv=source_csv,
        target_table="measurement",
        output_dir=tmp_path / "agent_output",
        n_samples=1,
        model="gpt-5.4-test",
        sandbox_factory=_LocalSandbox,
    )

    assert summary["validator_passed"] is True
    assert captured == {
        "azure_openai_client": sentinel_client,
        "azure_openai_deployment": "gpt-5.4-test",
    }
