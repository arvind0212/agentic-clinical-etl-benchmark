from __future__ import annotations

import pytest

from src.export.export_helpers import coalesce, extract_date, lookup_value_set, split_datetime, string_id_to_int


class TestStringIdToInt:
    def test_patient_id(self):
        assert string_id_to_int("PAT-000001") == 1

    def test_encounter_id(self):
        assert string_id_to_int("ENC-000042") == 42

    def test_lab_result_id(self):
        assert string_id_to_int("LABR-000100") == 100

    def test_med_order_id(self):
        assert string_id_to_int("MEDO-000005") == 5

    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            string_id_to_int("NO-NUMBERS")


class TestSplitDatetime:
    def test_iso_with_z(self):
        assert split_datetime("2023-01-15T10:30:00Z") == ("2023-01-15", "10:30")

    def test_iso_without_z(self):
        assert split_datetime("2023-06-01T08:00:00") == ("2023-06-01", "08:00")

    def test_none(self):
        assert split_datetime(None) == (None, None)

    def test_empty_string(self):
        assert split_datetime("") == (None, None)

    def test_nan(self):
        assert split_datetime(float("nan")) == (None, None)

    def test_date_only(self):
        assert split_datetime("2023-01-15") == ("2023-01-15", None)


class TestCoalesce:
    def test_first_non_null(self):
        assert coalesce(None, "2023-01-15") == "2023-01-15"

    def test_returns_first(self):
        assert coalesce("a", "b") == "a"

    def test_all_none(self):
        assert coalesce(None, None) is None

    def test_skips_nan(self):
        assert coalesce(float("nan"), "fallback") == "fallback"

    def test_skips_empty_string(self):
        assert coalesce("", "2023-01-15") == "2023-01-15"

    def test_skips_whitespace_string(self):
        assert coalesce("  ", "2023-01-15") == "2023-01-15"

    def test_empty_then_none_then_value(self):
        assert coalesce("", None, "fallback") == "fallback"

    def test_all_empty(self):
        assert coalesce("", "", None) is None


class TestLookupValueSet:
    def test_found(self):
        mapping = {"M": 8507, "F": 8532}
        assert lookup_value_set("M", mapping, default=0) == 8507

    def test_missing_returns_default(self):
        mapping = {"M": 8507, "F": 8532}
        assert lookup_value_set("X", mapping, default=0) == 0

    def test_none_returns_default(self):
        mapping = {"M": 8507}
        assert lookup_value_set(None, mapping, default=0) == 0

    def test_boolean_true_normalized(self):
        mapping = {"true": "Y", "false": "N"}
        assert lookup_value_set(True, mapping, default="NI") == "Y"

    def test_boolean_false_normalized(self):
        mapping = {"true": "Y", "false": "N"}
        assert lookup_value_set(False, mapping, default="NI") == "N"

    def test_empty_string_returns_default(self):
        mapping = {"M": 8507}
        assert lookup_value_set("", mapping, default=0) == 0


class TestExtractDate:
    def test_from_datetime(self):
        assert extract_date("2023-01-15T10:30:00Z") == "2023-01-15"

    def test_none(self):
        assert extract_date(None) is None
