"""Unit tests for L1 representation/localization noise operators."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.perturb.builder import apply_layer, load_layer_recipes
from src.perturb.representation_operators import (
    apply_boolean_encoding_drift,
    apply_capitalization_drift,
    apply_date_format_drift,
    apply_decimal_comma,
    apply_null_sentinel,
)

SEED = 42
SCENARIO = "test-scenario"


def _rng(seed: int = SEED) -> np.random.Generator:
    return np.random.default_rng(seed)


def _recipe() -> dict:
    return load_layer_recipes("configs/perturbations/layer_recipes.yaml")


def _l1_config() -> list[dict]:
    """Return operator configs from the recipe."""
    return _recipe()["layers"]["L1"]["operators"]


def _op_config(op_id: str) -> dict:
    for op in _l1_config():
        if op["id"] == op_id:
            return op
    raise KeyError(op_id)


# ---------------------------------------------------------------------------
# null_sentinel
# ---------------------------------------------------------------------------


class TestNullSentinel:
    def test_all_nulls_same_sentinel_per_table(self):
        df = pd.DataFrame(
            {
                "lab_result_id": ["R1", "R2", "R3"],
                "result_value": [1.5, np.nan, np.nan],
                "result_unit": ["mg/dL", np.nan, ""],
                "abnormal_flag": [np.nan, "H", np.nan],
            }
        )
        tables = {"canonical_lab_result": df}
        prov: list[dict] = []
        config = _op_config("null_sentinel")

        result = apply_null_sentinel(
            tables, config=config, schema={}, rng=_rng(),
            provenance=prov, scenario_id=SCENARIO,
        )
        lab = result["canonical_lab_result"]

        # All sentinels in this table should be the same value
        sentinels = set()
        for field in ["result_value", "result_unit", "abnormal_flag"]:
            for idx in lab.index:
                val = lab.at[idx, field]
                if val in config["sentinel_pool"]:
                    sentinels.add(val)
        assert len(sentinels) == 1, f"Expected 1 sentinel, got {sentinels}"

    def test_different_tables_may_differ(self):
        patient = pd.DataFrame({"patient_id": ["P1"], "race": [np.nan]})
        lab = pd.DataFrame(
            {
                "lab_result_id": ["R1"],
                "result_value": [np.nan],
                "result_unit": [np.nan],
            }
        )
        tables = {"canonical_patient": patient, "canonical_lab_result": lab}
        prov: list[dict] = []
        config = _op_config("null_sentinel")

        apply_null_sentinel(
            tables, config=config, schema={}, rng=_rng(),
            provenance=prov, scenario_id=SCENARIO,
        )

        # Both tables should have sentinels filled
        assert tables["canonical_patient"].at[0, "race"] in config["sentinel_pool"]
        assert tables["canonical_lab_result"].at[0, "result_value"] in config["sentinel_pool"]

    def test_non_null_unchanged(self):
        df = pd.DataFrame(
            {
                "lab_result_id": ["R1"],
                "result_value": [7.5],
                "abnormal_flag": ["H"],
            }
        )
        tables = {"canonical_lab_result": df}
        prov: list[dict] = []
        config = _op_config("null_sentinel")

        apply_null_sentinel(
            tables, config=config, schema={}, rng=_rng(),
            provenance=prov, scenario_id=SCENARIO,
        )
        lab = tables["canonical_lab_result"]
        assert lab.at[0, "result_value"] == 7.5
        assert lab.at[0, "abnormal_flag"] == "H"

    def test_row_count_preserved(self):
        df = pd.DataFrame(
            {
                "lab_result_id": ["R1", "R2", "R3", "R4"],
                "result_value": [1.0, np.nan, 3.0, np.nan],
            }
        )
        tables = {"canonical_lab_result": df}
        prov: list[dict] = []
        config = _op_config("null_sentinel")

        apply_null_sentinel(
            tables, config=config, schema={}, rng=_rng(),
            provenance=prov, scenario_id=SCENARIO,
        )
        assert len(tables["canonical_lab_result"]) == 4


# ---------------------------------------------------------------------------
# boolean_encoding_drift
# ---------------------------------------------------------------------------


class TestBooleanEncodingDrift:
    def test_consistent_encoding(self):
        df = pd.DataFrame(
            {
                "med_order_id": ["M1", "M2", "M3", "M4"],
                "prn_flag": [True, False, True, False],
            }
        )
        tables = {"canonical_med_order": df}
        prov: list[dict] = []
        config = _op_config("boolean_encoding_drift")

        apply_boolean_encoding_drift(
            tables, config=config, schema={}, rng=_rng(),
            provenance=prov, scenario_id=SCENARIO,
        )
        mo = tables["canonical_med_order"]
        true_vals = set(mo.loc[mo.index[[0, 2]], "prn_flag"])
        false_vals = set(mo.loc[mo.index[[1, 3]], "prn_flag"])
        assert len(true_vals) == 1, "All True should map to same string"
        assert len(false_vals) == 1, "All False should map to same string"
        assert true_vals != false_vals

    def test_sentinels_untouched(self):
        df = pd.DataFrame(
            {
                "med_order_id": ["M1", "M2", "M3"],
                "prn_flag": [True, "N/A", False],
            }
        )
        tables = {"canonical_med_order": df}
        prov: list[dict] = []
        config = _op_config("boolean_encoding_drift")

        apply_boolean_encoding_drift(
            tables, config=config, schema={}, rng=_rng(),
            provenance=prov, scenario_id=SCENARIO,
        )
        mo = tables["canonical_med_order"]
        assert mo.at[1, "prn_flag"] == "N/A"


# ---------------------------------------------------------------------------
# decimal_comma
# ---------------------------------------------------------------------------


class TestDecimalComma:
    def test_float_to_comma_string(self):
        df = pd.DataFrame(
            {
                "lab_result_id": ["R1", "R2", "R3"],
                "result_value": [7.2, 95.0, 3.14],
                "reference_range_low": [3.0, 80.0, 1.0],
                "reference_range_high": [10.0, 100.0, 5.0],
            }
        )
        tables = {"canonical_lab_result": df}
        prov: list[dict] = []
        config = _op_config("decimal_comma")

        apply_decimal_comma(
            tables,
            config=config,
            schema={},
            rng=_rng(),
            provenance=prov,
            scenario_id=SCENARIO,
            seed=SEED,
        )

        lab = tables["canonical_lab_result"]
        assert lab.at[0, "result_value"] == "7,2"
        assert lab.at[1, "result_value"] == "95,0"
        assert lab.at[2, "result_value"] == "3,14"
        assert prov
        assert all(row["seed"] == SEED for row in prov)

    def test_integer_floats_also_converted(self):
        df = pd.DataFrame(
            {"lab_result_id": ["R1"], "result_value": [95.0]}
        )
        tables = {"canonical_lab_result": df}
        prov: list[dict] = []
        config = _op_config("decimal_comma")

        apply_decimal_comma(
            tables,
            config=config,
            schema={},
            rng=_rng(),
            provenance=prov,
            scenario_id=SCENARIO,
            seed=SEED,
        )
        assert tables["canonical_lab_result"].at[0, "result_value"] == "95,0"


# ---------------------------------------------------------------------------
# capitalization_drift
# ---------------------------------------------------------------------------


class TestCapitalizationDrift:
    def test_consistent_mapping(self):
        df = pd.DataFrame(
            {
                "patient_id": ["P1", "P2", "P3", "P4"],
                "sex": ["M", "F", "M", "F"],
            }
        )
        tables = {"canonical_patient": df}
        prov: list[dict] = []
        config = _op_config("capitalization_drift")

        apply_capitalization_drift(
            tables, config=config, schema={}, rng=_rng(),
            provenance=prov, scenario_id=SCENARIO,
        )
        pt = tables["canonical_patient"]
        # All M's should map to the same value
        m_vals = set(pt.loc[pt.index[[0, 2]], "sex"])
        f_vals = set(pt.loc[pt.index[[1, 3]], "sex"])
        assert len(m_vals) == 1
        assert len(f_vals) == 1
        # Should not be original canonical values
        assert m_vals.pop() != "M"
        assert f_vals.pop() != "F"

    def test_unknown_values_untouched(self):
        df = pd.DataFrame(
            {"patient_id": ["P1"], "sex": ["U"]}
        )
        tables = {"canonical_patient": df}
        prov: list[dict] = []
        config = _op_config("capitalization_drift")

        apply_capitalization_drift(
            tables, config=config, schema={}, rng=_rng(),
            provenance=prov, scenario_id=SCENARIO,
        )
        assert tables["canonical_patient"].at[0, "sex"] == "U"

    def test_sentinel_nulls_untouched(self):
        df = pd.DataFrame(
            {
                "lab_result_id": ["R1", "R2"],
                "abnormal_flag": ["H", "N/A"],
            }
        )
        tables = {"canonical_lab_result": df}
        prov: list[dict] = []
        config = _op_config("capitalization_drift")

        apply_capitalization_drift(
            tables, config=config, schema={}, rng=_rng(),
            provenance=prov, scenario_id=SCENARIO,
        )
        lab = tables["canonical_lab_result"]
        assert lab.at[1, "abnormal_flag"] == "N/A"
        assert lab.at[0, "abnormal_flag"] != "H"  # Should be remapped


# ---------------------------------------------------------------------------
# date_format_drift
# ---------------------------------------------------------------------------


class TestDateFormatDrift:
    def test_all_datetimes_same_format_per_table(self):
        df = pd.DataFrame(
            {
                "encounter_id": ["E1", "E2"],
                "admit_datetime": [
                    "2024-03-15T10:30:00Z",
                    "2024-06-20T14:00:00Z",
                ],
                "discharge_datetime": [
                    "2024-03-17T08:00:00Z",
                    "2024-06-22T16:00:00Z",
                ],
            }
        )
        tables = {"canonical_encounter": df}
        prov: list[dict] = []
        config = _op_config("date_format_drift")

        apply_date_format_drift(
            tables, config=config, schema={}, rng=_rng(),
            provenance=prov, scenario_id=SCENARIO,
        )
        enc = tables["canonical_encounter"]
        # All datetime provenance for this table should share one format
        formats = set()
        for row in prov:
            if row["source_table"] == "canonical_encounter":
                params = json.loads(row["params_json"])
                formats.add(params["format"])
        assert len(formats) == 1

    def test_sentinel_untouched(self):
        df = pd.DataFrame(
            {
                "encounter_id": ["E1"],
                "admit_datetime": ["2024-03-15T10:30:00Z"],
                "discharge_datetime": ["N/A"],
            }
        )
        tables = {"canonical_encounter": df}
        prov: list[dict] = []
        config = _op_config("date_format_drift")

        apply_date_format_drift(
            tables, config=config, schema={}, rng=_rng(),
            provenance=prov, scenario_id=SCENARIO,
        )
        enc = tables["canonical_encounter"]
        assert enc.at[0, "discharge_datetime"] == "N/A"

    def test_parseable_back_to_original(self):
        """Verify round-trip: parse with provenance format → matches original."""
        from datetime import datetime

        df = pd.DataFrame(
            {
                "encounter_id": ["E1"],
                "admit_datetime": ["2024-03-15T10:30:00Z"],
                # Use day > 12 to avoid dd/mm ambiguity
                "discharge_datetime": ["2024-06-20T14:00:00Z"],
            }
        )
        tables = {"canonical_encounter": df}
        prov: list[dict] = []
        config = _op_config("date_format_drift")

        apply_date_format_drift(
            tables, config=config, schema={}, rng=_rng(),
            provenance=prov, scenario_id=SCENARIO,
        )
        enc = tables["canonical_encounter"]

        # Get the format used
        params = json.loads(prov[0]["params_json"])
        fmt = params["format"]

        # Parse back
        parsed = datetime.strptime(enc.at[0, "admit_datetime"], fmt)
        assert parsed.year == 2024
        assert parsed.month == 3
        assert parsed.day == 15

    def test_date_only_fields(self):
        df = pd.DataFrame(
            {"patient_id": ["P1"], "date_of_birth": ["1990-05-20"]}
        )
        tables = {"canonical_patient": df}
        prov: list[dict] = []
        config = _op_config("date_format_drift")

        apply_date_format_drift(
            tables, config=config, schema={}, rng=_rng(),
            provenance=prov, scenario_id=SCENARIO,
        )
        pt = tables["canonical_patient"]
        # Should no longer be ISO
        assert pt.at[0, "date_of_birth"] != "1990-05-20"
        assert len(prov) > 0


# ---------------------------------------------------------------------------
# Cross-cutting tests
# ---------------------------------------------------------------------------


class TestL1CrossCutting:
    def _make_tables(self):
        patient = pd.DataFrame(
            {
                "patient_id": ["P1", "P2"],
                "date_of_birth": ["1990-05-20", "1985-12-15"],
                "sex": ["M", "F"],
                "race": [np.nan, "White"],
            }
        )
        encounter = pd.DataFrame(
            {
                "encounter_id": ["E1", "E2"],
                "patient_id": ["P1", "P2"],
                "encounter_type": ["inpatient", "outpatient"],
                "admit_datetime": [
                    "2024-03-15T10:30:00Z",
                    "2024-06-20T14:00:00Z",
                ],
                "discharge_datetime": [
                    "2024-03-17T08:00:00Z",
                    np.nan,
                ],
                "department": [np.nan, "Cardiology"],
            }
        )
        lab = pd.DataFrame(
            {
                "lab_result_id": ["R1", "R2"],
                "patient_id": ["P1", "P2"],
                "encounter_id": ["E1", "E2"],
                "test_code": ["TC1", "TC2"],
                "test_name": ["Glucose", "Hemoglobin"],
                "result_datetime": [
                    "2024-03-15T11:00:00Z",
                    "2024-06-20T15:00:00Z",
                ],
                "result_value": [100.5, np.nan],
                "result_unit": ["mg/dL", np.nan],
                "abnormal_flag": ["H", np.nan],
                "result_status": ["final", np.nan],
                "specimen_type": ["Blood", np.nan],
                "collection_datetime": [np.nan, np.nan],
                "result_text": [np.nan, np.nan],
                "result_value_raw": [np.nan, np.nan],
                "value_code": [np.nan, np.nan],
                "value_code_system": [np.nan, np.nan],
                "reference_range_low": [70.0, np.nan],
                "reference_range_high": [110.0, np.nan],
                "priority": ["routine", np.nan],
                "comments": [np.nan, np.nan],
            }
        )
        med_order = pd.DataFrame(
            {
                "med_order_id": ["MO1"],
                "patient_id": ["P1"],
                "encounter_id": ["E1"],
                "drug_code": ["DC1"],
                "drug_name": ["Metoprolol"],
                "start_datetime": ["2024-03-15T12:00:00Z"],
                "prn_flag": [True],
                "route": ["oral"],
                "frequency": ["BID"],
                "form": ["tablet"],
                "order_status": ["active"],
                "generic_name": [np.nan],
                "strength": [np.nan],
                "dose_value": [25.0],
                "dose_unit": ["mg"],
                "stop_datetime": [np.nan],
                "order_datetime": [np.nan],
                "indication": [np.nan],
                "quantity": [60.0],
                "days_supply": [np.nan],
                "refills": [np.nan],
            }
        )
        med_admin = pd.DataFrame(
            {
                "med_admin_id": ["MA1"],
                "patient_id": ["P1"],
                "encounter_id": ["E1"],
                "drug_code": ["DC1"],
                "drug_name": ["Metoprolol"],
                "admin_datetime": ["2024-03-15T12:30:00Z"],
                "med_order_id": ["MO1"],
                "admin_end_datetime": [np.nan],
                "dose_given": [25.0],
                "dose_given_unit": ["mg"],
                "route": ["oral"],
                "infusion_rate": [np.nan],
                "infusion_rate_unit": [np.nan],
                "admin_type": ["bolus"],
            }
        )
        return {
            "canonical_patient": patient,
            "canonical_encounter": encounter,
            "canonical_lab_result": lab,
            "canonical_med_order": med_order,
            "canonical_med_admin": med_admin,
        }

    def test_l1_no_row_count_change(self, canonical_schema):
        tables = self._make_tables()
        original_counts = {name: len(df) for name, df in tables.items()}
        recipe = _recipe()
        rng = _rng()

        perturbed, _ = apply_layer(
            tables, layer_id="L1", recipe=recipe, rng=rng,
            schema=canonical_schema, scenario_id=SCENARIO, seed=SEED,
        )
        for name, df in perturbed.items():
            assert len(df) == original_counts[name], (
                f"{name}: expected {original_counts[name]} rows, got {len(df)}"
            )

    def test_l1_deterministic(self, canonical_schema):
        tables = self._make_tables()
        recipe = _recipe()

        perturbed1, prov1 = apply_layer(
            tables, layer_id="L1", recipe=recipe, rng=_rng(SEED),
            schema=canonical_schema, scenario_id=SCENARIO, seed=SEED,
        )
        perturbed2, prov2 = apply_layer(
            tables, layer_id="L1", recipe=recipe, rng=_rng(SEED),
            schema=canonical_schema, scenario_id=SCENARIO, seed=SEED,
        )
        for name in perturbed1:
            pd.testing.assert_frame_equal(perturbed1[name], perturbed2[name])
        pd.testing.assert_frame_equal(prov1, prov2)

    def test_l1_provenance_complete(self, canonical_schema):
        tables = self._make_tables()
        recipe = _recipe()
        rng = _rng()

        _, prov = apply_layer(
            tables, layer_id="L1", recipe=recipe, rng=rng,
            schema=canonical_schema, scenario_id=SCENARIO, seed=SEED,
        )
        assert len(prov) > 0
        # Check that provenance has entries for multiple operators
        operators = set(prov["operator_id"])
        assert "null_sentinel" in operators
        assert "capitalization_drift" in operators
        assert "date_format_drift" in operators

        assert prov["seed"].eq(SEED).all()
        assert not prov[prov["operator_id"] == "null_sentinel"]["reversible"].any()
        assert prov[prov["operator_id"] != "null_sentinel"]["reversible"].all()

        # Every row should have non-empty params_json
        for _, row in prov.iterrows():
            params = json.loads(row["params_json"])
            assert len(params) > 0

    def test_l1_changes_cells(self, canonical_schema):
        tables = self._make_tables()
        recipe = _recipe()
        rng = _rng()

        perturbed, _ = apply_layer(
            tables, layer_id="L1", recipe=recipe, rng=rng,
            schema=canonical_schema, scenario_id=SCENARIO, seed=SEED,
        )
        # At least some values should differ
        any_diff = False
        for name in tables:
            orig = tables[name]
            pert = perturbed[name]
            for col in orig.columns:
                for idx in orig.index:
                    o = orig.at[idx, col]
                    p = pert.at[idx, col]
                    if str(o) != str(p):
                        any_diff = True
                        break
                if any_diff:
                    break
            if any_diff:
                break
        assert any_diff, "L1 should change at least some cell values"
