"""Byte-identical guarantee: re-running the scorer on the 10 frozen
`measurement-expanded-run-*-gpt54-rerun-20260418` outputs must produce
artifacts identical to the snapshots in `tests/fixtures/eval_baseline/measurement/`.

This guards every refactor step (1-7) of the evaluator-generalization plan.
The baseline is updated deliberately at the policy-edit commit (step 4 follow-up)
and at the new-table commit (step 7); otherwise it must not move.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from src.eval.saved_run import score_saved_run

BASELINE_ROOT = Path("tests/fixtures/eval_baseline/measurement")
AGENT_OUTPUT_ROOT = Path("data/agent_output")

ARTIFACTS_JSON = ("metrics.json", "axis_metrics.json", "terminology_review.json")
ARTIFACTS_CSV = (
    "field_diffs.csv",
    "terminology_diffs.csv",
    "unit_axis_diffs.csv",
    "exceptions_applied.csv",
)

LAYERS = ("l1", "l1l2", "l1l2l3", "l1l2l3l4", "l1l2l3l4l5")
ARCHS = ("arch_a", "arch_b")


def _agent_output_dir(layer: str, arch: str) -> Path:
    return AGENT_OUTPUT_ROOT / f"measurement-expanded-run-{layer}-gpt54-rerun-20260418" / arch


def _baseline_dir(layer: str, arch: str) -> Path:
    return BASELINE_ROOT / f"{layer}_{arch}"


def _frozen_runs_available() -> list[tuple[str, str]]:
    runs: list[tuple[str, str]] = []
    for layer in LAYERS:
        for arch in ARCHS:
            if _agent_output_dir(layer, arch).exists() and _baseline_dir(layer, arch).exists():
                runs.append((layer, arch))
    return runs


FROZEN_RUNS = _frozen_runs_available()


@pytest.mark.skipif(not FROZEN_RUNS, reason="frozen agent outputs not present")
@pytest.mark.parametrize("layer,arch", FROZEN_RUNS)
def test_scorer_artifacts_byte_identical_to_baseline(
    layer: str, arch: str, tmp_path: Path
) -> None:
    src_dir = _agent_output_dir(layer, arch)
    work_dir = tmp_path / src_dir.name / arch
    shutil.copytree(src_dir, work_dir)
    shutil.rmtree(work_dir / "evaluation", ignore_errors=True)

    score_saved_run(str(work_dir))

    eval_dir = work_dir / "evaluation" / "measurement"
    baseline = _baseline_dir(layer, arch)

    for name in ARTIFACTS_JSON:
        actual = json.loads((eval_dir / name).read_text(encoding="utf-8"))
        expected = json.loads((baseline / name).read_text(encoding="utf-8"))
        assert actual == expected, f"{layer}/{arch} {name} drifted"

    for name in ARTIFACTS_CSV:
        actual_path = eval_dir / name
        expected_path = baseline / name
        if not expected_path.exists():
            assert not actual_path.exists() or actual_path.stat().st_size == 0, (
                f"{layer}/{arch} {name} appeared but has no baseline"
            )
            continue
        assert actual_path.exists(), f"{layer}/{arch} {name} missing"
        actual_df = pd.read_csv(actual_path, dtype=str).fillna("")
        expected_df = pd.read_csv(expected_path, dtype=str).fillna("")
        pd.testing.assert_frame_equal(
            actual_df.reset_index(drop=True),
            expected_df.reset_index(drop=True),
            check_like=False,
            obj=f"{layer}/{arch} {name}",
        )
