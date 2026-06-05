from __future__ import annotations

from typing import Any


def build_term_map(tables: dict[str, Any], code_maps) -> Any:
    import pandas as pd

    lab_map = {local: original for original, local in (code_maps.lab_original_to_local or {}).items()}
    med_map = {local: original for original, local in (code_maps.med_original_to_local or {}).items()}

    lab_names = _collect_name_map(tables.get("canonical_lab_result"), "test_code", "test_name")
    med_names = _collect_name_map(tables.get("canonical_med_order"), "drug_code", "drug_name")

    rows: list[dict[str, Any]] = []
    for local, standard in sorted(lab_map.items()):
        rows.append(
            {
                "local_code": local,
                "standard_code": standard,
                "standard_system": "LOINC",
                "item_type": "lab",
                "local_name": lab_names.get(local),
            }
        )

    for local, standard in sorted(med_map.items()):
        rows.append(
            {
                "local_code": local,
                "standard_code": standard,
                "standard_system": "RxNorm",
                "item_type": "med",
                "local_name": med_names.get(local),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(by=["item_type", "local_code"], kind="mergesort").reset_index(drop=True)


def _collect_name_map(df, code_col: str, name_col: str) -> dict[str, str]:
    if df is None or code_col not in df.columns or name_col not in df.columns:
        return {}
    mapping: dict[str, str] = {}
    for code, name in df[[code_col, name_col]].dropna().drop_duplicates().itertuples(index=False):
        code_str = str(code)
        if code_str not in mapping:
            mapping[code_str] = str(name)
    return mapping
