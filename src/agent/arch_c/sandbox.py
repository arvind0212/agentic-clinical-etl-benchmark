"""Sandbox abstraction for Architecture C."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Protocol


@dataclass(frozen=True)
class ExecResult:
    argv: list[str]
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool
    duration_ms: int
    stdout_truncated: bool = False
    stderr_truncated: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "argv": self.argv,
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "timed_out": self.timed_out,
            "duration_ms": self.duration_ms,
            "stdout_truncated": self.stdout_truncated,
            "stderr_truncated": self.stderr_truncated,
        }


class Sandbox(Protocol):
    workspace_root: PurePosixPath

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def exec(self, argv: list[str], *, timeout_s: int) -> ExecResult: ...

    def read_text(self, rel_path: str, *, max_bytes: int) -> str: ...

    def write_text(self, rel_path: str, content: str) -> None: ...

    def list_dir(self, rel_path: str) -> list[str]: ...


class DockerSandbox:
    """Simple Docker-backed sandbox with host-side path validation."""

    workspace_root = PurePosixPath("/workspace")

    def __init__(
        self,
        *,
        input_dir: Path,
        scratch_dir: Path,
        output_dir: Path,
        image: str = "arch-c-sandbox:0.1",
        stdout_stderr_cap_bytes: int = 64 * 1024,
        cpus: str = "2",
        memory: str = "4g",
        pids_limit: str = "512",
    ) -> None:
        self.input_dir = Path(input_dir).resolve()
        self.scratch_dir = Path(scratch_dir).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.image = image
        self.stdout_stderr_cap_bytes = stdout_stderr_cap_bytes
        self.cpus = cpus
        self.memory = memory
        self.pids_limit = pids_limit
        self.container_id: str | None = None
        self.image_digest: str | None = None

    def start(self) -> None:
        if self.container_id is not None:
            return
        if shutil.which("docker") is None:
            raise RuntimeError("docker executable not found on PATH.")

        self.input_dir.mkdir(parents=True, exist_ok=True)
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        uid = os.getuid()
        gid = os.getgid()
        cmd = [
            "docker",
            "run",
            "--detach",
            "--rm",
            "--network",
            "none",
            "--cpus",
            self.cpus,
            "--memory",
            self.memory,
            "--pids-limit",
            self.pids_limit,
            "--user",
            f"{uid}:{gid}",
            "--workdir",
            str(self.workspace_root),
            "--volume",
            f"{self.input_dir}:{self.workspace_root / 'input'}:ro",
            "--volume",
            f"{self.scratch_dir}:{self.workspace_root / 'scratch'}:rw",
            "--volume",
            f"{self.output_dir}:{self.workspace_root / 'output'}:rw",
            self.image,
            "sleep",
            "infinity",
        ]
        completed = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "Failed to start Architecture C sandbox container: "
                f"{completed.stderr.strip() or completed.stdout.strip()}"
            )
        self.container_id = completed.stdout.strip()
        self.image_digest = self._inspect_image_digest()

    def stop(self) -> None:
        if self.container_id is None:
            return
        subprocess.run(
            ["docker", "rm", "--force", self.container_id],
            check=False,
            capture_output=True,
            text=True,
        )
        self.container_id = None

    def exec(self, argv: list[str], *, timeout_s: int) -> ExecResult:
        if self.container_id is None:
            raise RuntimeError("Sandbox has not been started.")
        started = time.monotonic()
        try:
            completed = subprocess.run(
                ["docker", "exec", self.container_id, *argv],
                check=False,
                capture_output=True,
                timeout=timeout_s,
            )
            stdout, stdout_truncated = _truncate_bytes(
                completed.stdout,
                self.stdout_stderr_cap_bytes,
            )
            stderr, stderr_truncated = _truncate_bytes(
                completed.stderr,
                self.stdout_stderr_cap_bytes,
            )
            return ExecResult(
                argv=list(argv),
                exit_code=completed.returncode,
                stdout=stdout,
                stderr=stderr,
                timed_out=False,
                duration_ms=int((time.monotonic() - started) * 1000),
                stdout_truncated=stdout_truncated,
                stderr_truncated=stderr_truncated,
            )
        except subprocess.TimeoutExpired as exc:
            stdout, stdout_truncated = _truncate_bytes(
                exc.stdout or b"",
                self.stdout_stderr_cap_bytes,
            )
            stderr, stderr_truncated = _truncate_bytes(
                exc.stderr or b"",
                self.stdout_stderr_cap_bytes,
            )
            return ExecResult(
                argv=list(argv),
                exit_code=None,
                stdout=stdout,
                stderr=stderr,
                timed_out=True,
                duration_ms=int((time.monotonic() - started) * 1000),
                stdout_truncated=stdout_truncated,
                stderr_truncated=stderr_truncated,
            )

    def read_text(self, rel_path: str, *, max_bytes: int) -> str:
        _, host_path = self._resolve_host_path(rel_path, allow_root=False, writable=False)
        if not host_path.exists():
            raise FileNotFoundError(host_path)
        if host_path.stat().st_size > max_bytes:
            raise ValueError(
                f"Refusing to read {rel_path!r}; file exceeds max_bytes={max_bytes}."
            )
        return host_path.read_text(encoding="utf-8")

    def write_text(self, rel_path: str, content: str) -> None:
        _, host_path = self._resolve_host_path(rel_path, allow_root=False, writable=True)
        host_path.parent.mkdir(parents=True, exist_ok=True)
        host_path.write_text(content, encoding="utf-8")

    def list_dir(self, rel_path: str) -> list[str]:
        posix_path, host_path = self._resolve_host_path(rel_path, allow_root=True, writable=False)
        if posix_path == PurePosixPath("."):
            entries = []
            for name in ("input", "scratch", "output"):
                if getattr(self, f"{name}_dir").exists():
                    entries.append(name)
            return sorted(entries)
        if not host_path.exists():
            raise FileNotFoundError(host_path)
        if not host_path.is_dir():
            raise NotADirectoryError(host_path)
        return sorted(path.name for path in host_path.iterdir())

    def _resolve_host_path(
        self,
        rel_path: str,
        *,
        allow_root: bool,
        writable: bool,
    ) -> tuple[PurePosixPath, Path]:
        candidate = (rel_path or ".").strip() or "."
        posix_path = PurePosixPath(candidate)
        if posix_path.is_absolute():
            raise ValueError("Sandbox paths must be workspace-relative, not absolute.")
        if any(part == ".." for part in posix_path.parts):
            raise ValueError("Sandbox paths may not escape the workspace root.")
        if posix_path == PurePosixPath("."):
            if not allow_root:
                raise ValueError("Workspace root is not a readable file path.")
            return posix_path, self.output_dir.parent

        root_name, *rest = posix_path.parts
        if root_name not in {"input", "scratch", "output"}:
            raise ValueError("Sandbox paths must start with input/, scratch/, or output/.")
        if writable and root_name == "input":
            raise ValueError("Sandbox input/ is read-only.")

        base_dir = {
            "input": self.input_dir,
            "scratch": self.scratch_dir,
            "output": self.output_dir,
        }[root_name]
        host_path = base_dir.joinpath(*rest).resolve()
        if base_dir not in host_path.parents and host_path != base_dir:
            raise ValueError("Resolved sandbox path escaped the allowed host mount.")
        return posix_path, host_path

    def _inspect_image_digest(self) -> str | None:
        completed = subprocess.run(
            [
                "docker",
                "image",
                "inspect",
                "--format",
                "{{index .RepoDigests 0}}",
                self.image,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            return None
        digest = completed.stdout.strip()
        return digest or None


def _truncate_bytes(payload: bytes, limit: int) -> tuple[str, bool]:
    if len(payload) <= limit:
        return payload.decode("utf-8", errors="replace"), False
    return payload[:limit].decode("utf-8", errors="replace"), True
