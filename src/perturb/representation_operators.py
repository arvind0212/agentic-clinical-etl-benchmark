"""L1 representation/localization noise operators.

These operators preserve row counts and semantic meaning while changing
surface form. Each function mutates tables in-place and appends provenance
rows for later cumulative layer processing.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from src.perturb.provenance import make_provenance_row


def apply_null_sentinel(
    tables: dict[str, pd.DataFrame],
    *,
    config: dict,
    schema: dict,
    rng: np.random.Generator,
    provenance: list[dict],
    scenario_id: str,
    seed: int | None = None,
    schema_rows: list[dict[str, Any]] | None = None,
    term_map_df: pd.DataFrame | None = None,
    source_term_rows: list[dict[str, Any]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Replace NaN/None with a per-table string sentinel."""
    del term_map_df, source_term_rows
    sentinel_pool = config["sentinel_pool"]
    nullable_fields = config["nullable_fields"]

    for table_name, fields in nullable_fields.items():
        if table_name not in tables:
            continue
        df = tables[table_name]
        sentinel = rng.choice(sentinel_pool)

        for field in fields:
            if field not in df.columns:
                continue
            mask = df[field].isna()
            # Also catch empty strings (canonical null representation)
            str_mask = df[field].apply(
                lambda x: isinstance(x, str) and x.strip() == ""
            )
            combined = mask | str_mask
            cells = int(combined.sum())
            if cells > 0:
                df[field] = df[field].astype(object)
                df.loc[combined, field] = sentinel
                provenance.append(
                    make_provenance_row(
                        scenario_id=scenario_id,
                        layer="L1",
                        operator_id="null_sentinel",
                        source_table=table_name,
                        source_field=field,
                        transform_type="null_sentinel",
                        params={"sentinel": sentinel},
                        cells_affected=cells,
                        reversible=False,
                        seed=seed,
                        notes="Null sentinel substitution is not fully reversible without cell-level null provenance.",
                    )
                )
        tables[table_name] = df
    return tables


def apply_boolean_encoding_drift(
    tables: dict[str, pd.DataFrame],
    *,
    config: dict,
    schema: dict,
    rng: np.random.Generator,
    provenance: list[dict],
    scenario_id: str,
    seed: int | None = None,
    schema_rows: list[dict[str, Any]] | None = None,
    term_map_df: pd.DataFrame | None = None,
    source_term_rows: list[dict[str, Any]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Replace boolean True/False with a string encoding pair."""
    del term_map_df, source_term_rows
    encoding_pairs = config["encoding_pairs"]
    target_fields = config["target_fields"]

    for table_name, fields in target_fields.items():
        if table_name not in tables:
            continue
        df = tables[table_name]
        pair_idx = int(rng.integers(0, len(encoding_pairs)))
        pair = encoding_pairs[pair_idx]
        true_val, false_val = pair[0], pair[1]

        for field in fields:
            if field not in df.columns:
                continue
            cells = 0
            df[field] = df[field].astype(object)
            for idx in df.index:
                val = df.at[idx, field]
                if _is_true(val):
                    df.at[idx, field] = true_val
                    cells += 1
                elif _is_false(val):
                    df.at[idx, field] = false_val
                    cells += 1
                # Sentinels/nulls left untouched

            if cells > 0:
                provenance.append(
                    make_provenance_row(
                        scenario_id=scenario_id,
                        layer="L1",
                        operator_id="boolean_encoding_drift",
                        source_table=table_name,
                        source_field=field,
                        transform_type="boolean_encoding_drift",
                        params={"true_value": true_val, "false_value": false_val},
                        cells_affected=cells,
                        reversible=True,
                        seed=seed,
                    )
                )
        tables[table_name] = df
    return tables


def apply_decimal_comma(
    tables: dict[str, pd.DataFrame],
    *,
    config: dict,
    schema: dict,
    rng: np.random.Generator,
    provenance: list[dict],
    scenario_id: str,
    seed: int | None = None,
    schema_rows: list[dict[str, Any]] | None = None,
    term_map_df: pd.DataFrame | None = None,
    source_term_rows: list[dict[str, Any]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Replace decimal dot with comma in configured float columns."""
    del term_map_df, source_term_rows
    target_fields = config["target_fields"]
    for table_name, fields in target_fields.items():
        if table_name not in tables:
            continue
        df = tables[table_name]

        for field in fields:
            if field not in df.columns:
                continue
            cells = 0
            df[field] = df[field].astype(object)
            for idx in df.index:
                val = df.at[idx, field]
                if _is_numeric_value(val):
                    df.at[idx, field] = str(val).replace(".", ",")
                    cells += 1

            if cells > 0:
                provenance.append(
                    make_provenance_row(
                        scenario_id=scenario_id,
                        layer="L1",
                        operator_id="decimal_comma",
                        source_table=table_name,
                        source_field=field,
                        transform_type="decimal_comma",
                        params={"decimal_separator": ","},
                        cells_affected=cells,
                        reversible=True,
                        seed=seed,
                    )
                )
        tables[table_name] = df
    return tables


def apply_capitalization_drift(
    tables: dict[str, pd.DataFrame],
    *,
    config: dict,
    schema: dict,
    rng: np.random.Generator,
    provenance: list[dict],
    scenario_id: str,
    seed: int | None = None,
    schema_rows: list[dict[str, Any]] | None = None,
    term_map_df: pd.DataFrame | None = None,
    source_term_rows: list[dict[str, Any]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Replace canonical categorical values with alternative surface forms."""
    del term_map_df, source_term_rows
    mappings = config["mappings"]

    for table_name, field_map in mappings.items():
        if table_name not in tables:
            continue
        df = tables[table_name]

        for field, value_alts in field_map.items():
            if field not in df.columns:
                continue
            # Pick one alternative per canonical value for this table
            chosen_map = {}
            for canonical_val, alternatives in value_alts.items():
                alt_idx = int(rng.integers(0, len(alternatives)))
                chosen_map[canonical_val] = alternatives[alt_idx]

            cells = 0
            for idx in df.index:
                val = df.at[idx, field]
                if isinstance(val, str) and val in chosen_map:
                    df.at[idx, field] = chosen_map[val]
                    cells += 1

            if cells > 0:
                provenance.append(
                    make_provenance_row(
                        scenario_id=scenario_id,
                        layer="L1",
                        operator_id="capitalization_drift",
                        source_table=table_name,
                        source_field=field,
                        transform_type="capitalization_drift",
                        params={"mapping": chosen_map},
                        cells_affected=cells,
                        reversible=True,
                        seed=seed,
                    )
                )
        tables[table_name] = df
    return tables


def apply_date_format_drift(
    tables: dict[str, pd.DataFrame],
    *,
    config: dict,
    schema: dict,
    rng: np.random.Generator,
    provenance: list[dict],
    scenario_id: str,
    seed: int | None = None,
    schema_rows: list[dict[str, Any]] | None = None,
    term_map_df: pd.DataFrame | None = None,
    source_term_rows: list[dict[str, Any]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Reformat datetime columns to non-ISO format (per-table consistency)."""
    del term_map_df, source_term_rows
    datetime_pool = config["datetime_format_pool"]
    date_only_pool = config["date_only_format_pool"]
    target_fields = config["target_fields"]

    for table_name, field_groups in target_fields.items():
        if table_name not in tables:
            continue
        df = tables[table_name]

        # Pick one datetime format and one date-only format per table
        dt_fmt = datetime_pool[int(rng.integers(0, len(datetime_pool)))]
        date_fmt = date_only_pool[int(rng.integers(0, len(date_only_pool)))]

        datetime_fields = field_groups.get("datetime", [])
        date_only_fields = field_groups.get("date_only", [])

        for field in datetime_fields:
            if field not in df.columns:
                continue
            cells = 0
            for idx in df.index:
                val = df.at[idx, field]
                parsed = _try_parse_iso(val)
                if parsed is not None:
                    df.at[idx, field] = parsed.strftime(dt_fmt)
                    cells += 1

            if cells > 0:
                provenance.append(
                    make_provenance_row(
                        scenario_id=scenario_id,
                        layer="L1",
                        operator_id="date_format_drift",
                        source_table=table_name,
                        source_field=field,
                        transform_type="date_format_drift",
                        params={"format": dt_fmt},
                        cells_affected=cells,
                        reversible=True,
                        seed=seed,
                    )
                )

        for field in date_only_fields:
            if field not in df.columns:
                continue
            cells = 0
            for idx in df.index:
                val = df.at[idx, field]
                parsed = _try_parse_iso(val)
                if parsed is not None:
                    df.at[idx, field] = parsed.strftime(date_fmt)
                    cells += 1

            if cells > 0:
                provenance.append(
                    make_provenance_row(
                        scenario_id=scenario_id,
                        layer="L1",
                        operator_id="date_format_drift",
                        source_table=table_name,
                        source_field=field,
                        transform_type="date_format_drift",
                        params={"format": date_fmt},
                        cells_affected=cells,
                        reversible=True,
                        seed=seed,
                    )
                )

        tables[table_name] = df
    return tables


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _is_true(val: Any) -> bool:
    if isinstance(val, bool):
        return val is True
    if isinstance(val, (int, float)) and not pd.isna(val):
        return val == 1
    if isinstance(val, str):
        return val.lower() in ("true", "1", "yes", "y", "t")
    return False


def _is_false(val: Any) -> bool:
    if isinstance(val, bool):
        return val is False
    if isinstance(val, (int, float)) and not pd.isna(val):
        return val == 0
    if isinstance(val, str):
        return val.lower() in ("false", "0", "no", "n", "f")
    return False


def _is_numeric_value(val: Any) -> bool:
    if isinstance(val, (int, float)) and not pd.isna(val):
        return True
    if isinstance(val, str):
        try:
            float(val)
            return True
        except ValueError:
            return False
    return False


def _try_parse_iso(val: Any) -> datetime | None:
    """Parse ISO-8601 datetime strings as produced by format_dt()."""
    if not isinstance(val, str) or not val.strip():
        return None
    for fmt in (
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
    ):
        try:
            return datetime.strptime(val.strip(), fmt)
        except ValueError:
            continue
    return None
