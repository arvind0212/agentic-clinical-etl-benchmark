from __future__ import annotations

from typing import Any


def build_transform_map() -> Any:
    import pandas as pd

    rows = [
        {
            "rule_id": "measurement_datetime_preferred",
            "description": "Use collection_datetime when present, else result_datetime",
            "expression": "coalesce(collection_datetime, result_datetime)",
            "params_json": "{}",
        }
    ]
    return pd.DataFrame(rows)
