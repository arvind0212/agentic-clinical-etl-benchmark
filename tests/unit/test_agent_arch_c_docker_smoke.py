from __future__ import annotations

import shutil
import subprocess
import uuid
from pathlib import Path

import pytest

from src.agent.arch_c.sandbox import DockerSandbox


@pytest.mark.slow
@pytest.mark.skipif(shutil.which("docker") is None, reason="docker not available")
def test_docker_sandbox_smoke(tmp_path: Path) -> None:
    image_tag = f"arch-c-sandbox:test-{uuid.uuid4().hex[:8]}"
    subprocess.run(
        ["docker", "build", "-t", image_tag, "src/agent/arch_c"],
        check=True,
        cwd=Path.cwd(),
        capture_output=True,
        text=True,
    )

    sandbox = DockerSandbox(
        input_dir=tmp_path / "input",
        scratch_dir=tmp_path / "scratch",
        output_dir=tmp_path / "output",
        image=image_tag,
    )
    try:
        sandbox.start()
        sandbox.write_text("scratch/hello.txt", "hello")

        assert sandbox.read_text("scratch/hello.txt", max_bytes=16) == "hello"
        exec_result = sandbox.exec(["python", "-c", "print('ok')"], timeout_s=10)
        assert exec_result.exit_code == 0
        assert exec_result.stdout.strip() == "ok"

        with pytest.raises(ValueError):
            sandbox.read_text("../etc/passwd", max_bytes=64)
    finally:
        sandbox.stop()
        subprocess.run(
            ["docker", "image", "rm", "-f", image_tag],
            check=False,
            capture_output=True,
            text=True,
        )
