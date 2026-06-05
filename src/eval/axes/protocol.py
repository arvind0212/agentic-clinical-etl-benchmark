from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Mapping, Protocol

import pandas as pd

from src.eval.spec import TableEvaluationSpec


@dataclass(frozen=True)
class AxisContext:
    spec: TableEvaluationSpec
    score_result: dict[str, Any]
    agent_df: pd.DataFrame
    truth_df: pd.DataFrame
    canonical_df: pd.DataFrame | None
    benchmark_run_id: str
    ground_truth_root: Path | None
    metadata: Mapping[str, Any]
    options: Mapping[str, Any]


@dataclass(frozen=True)
class AxisResult:
    axis_id: str
    output_key: str
    summary: dict[str, Any]
    artifacts: list[tuple[str, Any]]


class AxisBuilder(Protocol):
    id: ClassVar[str]

    def build(self, ctx: AxisContext) -> AxisResult: ...
