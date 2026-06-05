"""Provenance tracking for perturbation layers."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd


def make_provenance_row(
    *,
    scenario_id: str,
    layer: str,
    operator_id: str,
    source_table: str,
    source_field: str,
    transform_type: str,
    params: dict[str, Any],
    cells_affected: int,
    reversible: bool = True,
    seed: int | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Create a single provenance record."""
    return {
        "scenario_id": scenario_id,
        "layer": layer,
        "operator_id": operator_id,
        "source_table": source_table,
        "source_field": source_field,
        "transform_type": transform_type,
        "params_json": json.dumps(params, ensure_ascii=False),
        "cells_affected": cells_affected,
        "reversible": reversible,
        "seed": seed,
        "notes": notes,
    }


def provenance_to_dataframe(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert list of provenance dicts to a DataFrame."""
    if not rows:
        return pd.DataFrame(
            columns=[
                "scenario_id",
                "layer",
                "operator_id",
                "source_table",
                "source_field",
                "transform_type",
                "params_json",
                "cells_affected",
                "reversible",
                "seed",
                "notes",
            ]
        )
    return pd.DataFrame(rows)
