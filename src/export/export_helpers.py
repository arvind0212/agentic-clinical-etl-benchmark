from __future__ import annotations

import re
from typing import Any


def string_id_to_int(id_str: str) -> int:
    """Extract numeric suffix from prefixed IDs like PAT-000001 -> 1, ENC-000042 -> 42.

    For UUIDs or non-prefixed IDs, use build_surrogate_map instead.
    """
    match = re.search(r"(\d+)$", str(id_str))
    if not match:
        raise ValueError(f"Cannot extract numeric ID from: {id_str!r}")
    return int(match.group(1))


def build_surrogate_map(id_series) -> dict[str, int]:
    """Build deterministic string -> integer surrogate key map.

    Assigns sequential integers (1-based) to unique IDs in sorted order.
    Works with any string ID format (UUIDs, prefixed, etc.).
    """
    unique_ids = sorted(set(str(v) for v in id_series.dropna().unique()))
    return {id_val: i for i, id_val in enumerate(unique_ids, start=1)}


def map_to_surrogate(series, surrogate_map: dict[str, int]) -> list[int]:
    """Map a pandas Series of string IDs to integer surrogates using a pre-built map."""
    return [surrogate_map.get(str(v), 0) for v in series]


def split_datetime(dt_str: Any) -> tuple[str | None, str | None]:
    """Split ISO datetime into separate date and time strings for PCORnet.

    "2023-01-15T10:30:00Z" -> ("2023-01-15", "10:30")
    None / NaN -> (None, None)
    """
    import pandas as pd

    if dt_str is None or (isinstance(dt_str, float) and pd.isna(dt_str)) or str(dt_str).strip() == "":
        return None, None
    if pd.isna(dt_str):
        return None, None
    s = str(dt_str)
    # Handle ISO format: 2023-01-15T10:30:00Z or 2023-01-15T10:30:00
    if "T" in s:
        date_part, time_part = s.split("T", 1)
        # Strip trailing Z and seconds for HH:MM format
        time_part = time_part.rstrip("Z")
        # Take HH:MM only
        time_parts = time_part.split(":")
        hhmm = ":".join(time_parts[:2])
        return date_part, hhmm
    # Date-only string
    return s, None


def _is_empty(v: Any) -> bool:
    """Check if a value is null, NaN, or empty string (canonical CSV null convention)."""
    import pandas as pd

    if v is None:
        return True
    if isinstance(v, str) and v.strip() == "":
        return True
    if isinstance(v, float) and pd.isna(v):
        return True
    try:
        if pd.isna(v):
            return True
    except (TypeError, ValueError):
        pass
    return False


def coalesce(*values: Any) -> Any:
    """Return first non-null, non-empty value.

    Treats empty strings as null, matching the canonical CSV null convention
    where empty string = missing value.
    """
    for v in values:
        if not _is_empty(v):
            return v
    return None


def lookup_value_set(value: Any, mapping: dict, default: Any = None) -> Any:
    """Safe value-set lookup with fallback.

    Normalizes booleans to lowercase strings ("true"/"false") before lookup,
    so Python's True/False match YAML keys "true"/"false".
    """
    if _is_empty(value):
        return default
    # Normalize booleans to lowercase to match YAML convention
    if isinstance(value, (bool,)):
        key = str(value).lower()
    else:
        key = str(value)
    return mapping.get(key, default)


def extract_date(dt_str: Any) -> str | None:
    """Extract date part from ISO datetime string."""
    date_part, _ = split_datetime(dt_str)
    return date_part
