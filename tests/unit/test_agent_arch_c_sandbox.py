from __future__ import annotations

from pathlib import Path

import pytest

from src.agent.arch_c.sandbox import DockerSandbox


def _build_sandbox(tmp_path: Path) -> DockerSandbox:
    input_dir = tmp_path / "input"
    scratch_dir = tmp_path / "scratch"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    scratch_dir.mkdir()
    output_dir.mkdir()
    return DockerSandbox(
        input_dir=input_dir,
        scratch_dir=scratch_dir,
        output_dir=output_dir,
    )


def test_sandbox_host_file_io_round_trip(tmp_path: Path) -> None:
    sandbox = _build_sandbox(tmp_path)

    sandbox.write_text("scratch/hello.txt", "hello")

    assert sandbox.read_text("scratch/hello.txt", max_bytes=16) == "hello"
    assert sandbox.list_dir("scratch") == ["hello.txt"]


def test_sandbox_rejects_workspace_escape(tmp_path: Path) -> None:
    sandbox = _build_sandbox(tmp_path)

    with pytest.raises(ValueError):
        sandbox.read_text("../etc/passwd", max_bytes=32)

    with pytest.raises(ValueError):
        sandbox.write_text("input/forbidden.txt", "nope")
