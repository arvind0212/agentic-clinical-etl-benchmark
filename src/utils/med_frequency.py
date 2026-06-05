from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FrequencySpec:
    times_per_day: int
    interval_hours: int
    label: str


def parse_frequency(value: Any) -> FrequencySpec | None:
    if value is None:
        return None
    text = str(value).strip().upper()
    if not text:
        return None

    fixed = {
        "QD": (1, 24),
        "OD": (1, 24),
        "SID": (1, 24),
        "BID": (2, 12),
        "TID": (3, 8),
        "QID": (4, 6),
    }
    if text in fixed:
        times, hours = fixed[text]
        return FrequencySpec(times_per_day=times, interval_hours=hours, label=text)

    if text.startswith("Q") and text.endswith("H"):
        try:
            hours = int(text[1:-1])
        except ValueError:
            return None
        if hours <= 0:
            return None
        times = max(1, int(round(24 / hours)))
        return FrequencySpec(times_per_day=times, interval_hours=hours, label=text)

    if text.startswith("Q") and text.endswith("D"):
        try:
            days = int(text[1:-1])
        except ValueError:
            return None
        if days <= 0:
            return None
        return FrequencySpec(times_per_day=1, interval_hours=24 * days, label=text)

    return None


__all__ = ["FrequencySpec", "parse_frequency"]
