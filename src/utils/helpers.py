from __future__ import annotations

from typing import Any


def is_null(value: Any) -> bool:
    import pandas as pd

    if isinstance(value, str) and value.strip() == "":
        return True
    return bool(pd.isna(value))


def parse_dt(value: Any):
    import pandas as pd

    if value is None:
        return None
    parsed = pd.to_datetime(value, errors="coerce", utc=True)
    if pd.isna(parsed):
        return None
    return parsed.to_pydatetime()


def format_dt(value) -> str | None:
    if value is None:
        return None
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


def weighted_choice(rng, weights: dict[str, float] | None):
    import numpy as np

    if not weights:
        return None
    items = list(weights.keys())
    vals = np.array([float(weights[k]) for k in items], dtype=float)
    total = float(vals.sum())
    if total <= 0:
        return items[0]
    probs = vals / total
    return rng.choice(items, p=probs)


def make_sequential_ids(prefix: str, n: int) -> list[str]:
    return [f"{prefix}-{i:06d}" for i in range(1, n + 1)]


def add_missing_schema_columns(df, *, table_name: str, schema: dict):
    import pandas as pd

    fields = ((schema.get("tables") or {}).get(table_name) or {}).get("fields") or []
    for f in fields:
        name = f.get("name")
        if not name or name in df.columns:
            continue
        df[name] = pd.Series([pd.NA] * len(df), dtype="string")
    return df


def reorder_to_schema(df, *, table_name: str, schema: dict):
    fields = ((schema.get("tables") or {}).get(table_name) or {}).get("fields") or []
    ordered = [f.get("name") for f in fields if f.get("name")]
    existing = [c for c in ordered if c in df.columns]
    extra = [c for c in df.columns if c not in existing]
    return df[existing + extra]
