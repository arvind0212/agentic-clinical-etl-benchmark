from __future__ import annotations

from typing import Any


def build_attainable_mask(schema: dict) -> Any:
    import pandas as pd

    rows: list[dict[str, Any]] = []
    for table_name, table in (schema.get("tables") or {}).items():
        for field in table.get("fields") or []:
            name = field.get("name")
            if not name:
                continue
            rows.append(
                {
                    "layer": "canonical",
                    "canonical_table": table_name,
                    "canonical_field": name,
                    "attainable": True,
                }
            )
    return pd.DataFrame(rows)
