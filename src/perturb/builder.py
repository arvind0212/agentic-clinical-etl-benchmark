"""Layer builder — loads recipes, dispatches operators, returns perturbed tables + provenance."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.perturb.provenance import provenance_to_dataframe
from src.perturb.representation_operators import (
    apply_boolean_encoding_drift,
    apply_capitalization_drift,
    apply_date_format_drift,
    apply_decimal_comma,
    apply_null_sentinel,
)
from src.perturb.schema_operators import (
    apply_column_rename,
    apply_column_reorder,
    apply_datetime_split,
    apply_text_field_merge,
)
from src.perturb.temporal_operators import (
    apply_secondary_time_redaction,
    apply_secondary_timestamp_offset,
)
from src.perturb.terminology_operators import (
    apply_generic_name_alias_substitution,
    apply_lab_name_alias_substitution,
    apply_local_lab_code_substitution,
    apply_local_med_formulary_code_substitution,
    apply_medication_name_drift,
)
from src.perturb.value_operators import (
    apply_lab_censored_numeric_raw_rendering,
    apply_lab_numeric_plus_unit_raw_rendering,
    apply_lab_scale_drift,
    apply_lab_unit_alias_substitution,
)

_OPERATOR_DISPATCH = {
    "null_sentinel": apply_null_sentinel,
    "boolean_encoding_drift": apply_boolean_encoding_drift,
    "decimal_comma": apply_decimal_comma,
    "capitalization_drift": apply_capitalization_drift,
    "date_format_drift": apply_date_format_drift,
    "column_rename": apply_column_rename,
    "datetime_split": apply_datetime_split,
    "text_field_merge": apply_text_field_merge,
    "column_reorder": apply_column_reorder,
    "lab_name_alias_substitution": apply_lab_name_alias_substitution,
    "medication_name_drift": apply_medication_name_drift,
    "generic_name_alias_substitution": apply_generic_name_alias_substitution,
    "local_lab_code_substitution": apply_local_lab_code_substitution,
    "local_med_formulary_code_substitution": apply_local_med_formulary_code_substitution,
    "lab_unit_alias_substitution": apply_lab_unit_alias_substitution,
    "lab_scale_drift": apply_lab_scale_drift,
    "lab_numeric_plus_unit_raw_rendering": apply_lab_numeric_plus_unit_raw_rendering,
    "lab_censored_numeric_raw_rendering": apply_lab_censored_numeric_raw_rendering,
    "secondary_timestamp_offset": apply_secondary_timestamp_offset,
    "secondary_time_redaction": apply_secondary_time_redaction,
}


def load_layer_recipes(path: str | Path) -> dict:
    """Load layer_recipes.yaml and return parsed dict."""
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_layer(
    tables: dict[str, pd.DataFrame],
    *,
    layer_id: str,
    recipe: dict,
    rng: np.random.Generator,
    schema: dict,
    scenario_id: str,
    seed: int | None = None,
    schema_rows: list[dict] | None = None,
    term_map_df: pd.DataFrame | None = None,
    source_term_rows: list[dict] | None = None,
    scenario_transform_rows: list[dict] | None = None,
    table_null_sentinels: dict[str, object] | None = None,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Apply all operators in a layer to deep-copied tables.

    Returns (perturbed_tables, provenance_df).
    """
    layer_cfg = recipe["layers"][layer_id]
    operators = layer_cfg["operators"]

    # Deep-copy to avoid mutating originals
    perturbed = {name: df.copy() for name, df in tables.items()}
    provenance: list[dict] = []

    for op_cfg in operators:
        op_id = op_cfg["id"]
        fn = _OPERATOR_DISPATCH[op_id]
        kwargs = {
            "config": op_cfg,
            "schema": schema,
            "rng": rng,
            "provenance": provenance,
            "scenario_id": scenario_id,
            "seed": seed,
            "schema_rows": schema_rows,
            "term_map_df": term_map_df,
            "source_term_rows": source_term_rows,
        }
        if scenario_transform_rows is not None:
            kwargs["scenario_transform_rows"] = scenario_transform_rows
        if op_id == "secondary_time_redaction" and table_null_sentinels is not None:
            kwargs["table_null_sentinels"] = table_null_sentinels
        perturbed = fn(
            perturbed,
            **kwargs,
        )

    return perturbed, provenance_to_dataframe(provenance)
