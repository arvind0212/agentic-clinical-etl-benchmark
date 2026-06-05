"""Diverse row sampling for LLM-based ETL agent."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd


def _classify_cell(value) -> str:
    """Classify a single cell value into a noise-type tag.

    Returns:
        S - sentinel (null-like: --, NA, N/A, None, NULL, missing, empty)
        C - decimal comma (number with comma as decimal separator)
        D - dd/mm/yyyy date format
        B - boolean-like (Y/N/T/F/Yes/No/True/False)
        . - normal value
    """
    if pd.isna(value):
        return "S"
    s = str(value).strip()
    if s == "" or s.lower() in ("--", "na", "n/a", "none", "null", "missing"):
        return "S"
    # Boolean-like
    if s.lower() in ("y", "n", "t", "f", "yes", "no", "true", "false"):
        return "B"
    # dd/mm/yyyy date (but not yyyy-mm-dd)
    if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{4}", s):
        return "D"
    # Decimal comma: digits,digits (not thousands separator pattern like 1,000)
    if re.fullmatch(r"-?\d+,\d{1,4}", s):
        return "C"
    return "."


def select_diverse_rows(df: pd.DataFrame, n: int = 10, seed: int = 42) -> pd.DataFrame:
    """Select up to n diverse rows from df based on cell-type fingerprints.

    Groups rows by their per-cell noise-type fingerprint, picks one row from
    each group (largest groups first), then fills remaining slots randomly.
    """
    if len(df) <= n:
        return df.copy()

    rng = np.random.default_rng(seed)

    # Build fingerprint for each row
    fingerprints = []
    for idx in range(len(df)):
        row = df.iloc[idx]
        fp = tuple(_classify_cell(v) for v in row)
        fingerprints.append(fp)

    # Group row indices by fingerprint
    groups: dict[tuple, list[int]] = {}
    for idx, fp in enumerate(fingerprints):
        groups.setdefault(fp, []).append(idx)

    # Sort groups by size descending (largest first for diversity)
    sorted_groups = sorted(groups.values(), key=len, reverse=True)

    selected: list[int] = []
    for group_indices in sorted_groups:
        if len(selected) >= n:
            break
        pick = rng.choice(group_indices)
        selected.append(int(pick))

    # Fill remaining slots randomly from unselected rows
    if len(selected) < n:
        remaining = [i for i in range(len(df)) if i not in set(selected)]
        if remaining:
            extra = rng.choice(remaining, size=min(n - len(selected), len(remaining)), replace=False)
            selected.extend(int(x) for x in extra)

    return df.iloc[selected].reset_index(drop=True)
