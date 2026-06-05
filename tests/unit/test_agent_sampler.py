"""Tests for src.agent.sampler — diverse row selection."""

from __future__ import annotations

import pandas as pd

from src.agent.sampler import _classify_cell, select_diverse_rows


class TestClassifyCell:
    def test_sentinel_values(self):
        for val in ["--", "NA", "N/A", "None", "NULL", "missing", "", None]:
            assert _classify_cell(val) == "S", f"Expected S for {val!r}"

    def test_nan_is_sentinel(self):
        assert _classify_cell(float("nan")) == "S"

    def test_boolean_values(self):
        for val in ["Y", "N", "T", "F", "Yes", "No", "True", "False", "y", "n"]:
            assert _classify_cell(val) == "B", f"Expected B for {val!r}"

    def test_date_dd_mm_yyyy(self):
        assert _classify_cell("15/03/2024") == "D"
        assert _classify_cell("1/1/2024") == "D"

    def test_decimal_comma(self):
        assert _classify_cell("7,5") == "C"
        assert _classify_cell("-3,14") == "C"

    def test_normal_values(self):
        assert _classify_cell("hello") == "."
        assert _classify_cell("42") == "."
        assert _classify_cell("2024-01-15") == "."
        assert _classify_cell("7.5") == "."


class TestSelectDiverseRows:
    def test_small_df_returns_all(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        result = select_diverse_rows(df, n=10)
        assert len(result) == 3

    def test_returns_n_rows(self):
        df = pd.DataFrame({"a": range(100), "b": ["val"] * 100})
        result = select_diverse_rows(df, n=10)
        assert len(result) == 10

    def test_diverse_fingerprints_selected(self):
        """Rows with different noise types should all be represented."""
        df = pd.DataFrame(
            {
                "val": ["7,5", "normal", "--", "15/03/2024", "Yes"] * 4,
                "other": ["x"] * 20,
            }
        )
        result = select_diverse_rows(df, n=5, seed=42)
        # Check that diverse cell types appear in the sample
        cell_types = set()
        for v in result["val"]:
            cell_types.add(_classify_cell(v))
        # Should have at least 3 different types
        assert len(cell_types) >= 3

    def test_deterministic_with_seed(self):
        df = pd.DataFrame({"a": range(50), "b": [str(i % 5) for i in range(50)]})
        r1 = select_diverse_rows(df, n=10, seed=42)
        r2 = select_diverse_rows(df, n=10, seed=42)
        pd.testing.assert_frame_equal(r1, r2)
