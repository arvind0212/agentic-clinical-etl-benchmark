"""Tests for src.agent.executor — deterministic execution engine."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.agent.executor import (
    _build_concept_df,
    _eval_mapping_code,
    _replace_sentinels,
    MappingSpecValidationError,
    execute_mapping,
    validate_mapping_spec,
)


class TestReplaceSentinels:
    def test_replaces_sentinel_strings(self):
        df = pd.DataFrame({"a": ["1", "--", "3", "NA"], "b": ["x", "y", "N/A", "z"]})
        result = _replace_sentinels(df, ["--", "NA", "N/A"])
        assert pd.isna(result.at[1, "a"])  # "--"
        assert pd.isna(result.at[3, "a"])  # "NA"
        assert pd.isna(result.at[2, "b"])  # "N/A"
        assert result.at[0, "a"] == "1"
        assert result.at[1, "b"] == "y"

    def test_empty_sentinels_noop(self):
        df = pd.DataFrame({"a": ["1", "--"]})
        result = _replace_sentinels(df, [])
        assert result.at[1, "a"] == "--"


class TestEvalMappingCode:
    def test_simple_expression(self):
        df = pd.DataFrame({"col1": ["1", "2", "3"]})
        result = _eval_mapping_code("s.astype(int)", ["col1"], df, 3)
        assert list(result) == [1, 2, 3]

    def test_decimal_comma_fix(self):
        df = pd.DataFrame({"val": ["7,5", "3,14", "1,0"]})
        result = _eval_mapping_code(
            "s.str.replace(',', '.', regex=False).astype(float)", ["val"], df, 3
        )
        assert list(result) == [7.5, 3.14, 1.0]

    def test_df_multi_column(self):
        df = pd.DataFrame({"a": [1, 2], "b": [10, 20]})
        result = _eval_mapping_code('df["a"] + df["b"]', ["a", "b"], df, 2)
        assert list(result) == [11, 22]

    def test_blocked_import(self):
        df = pd.DataFrame({"a": [1]})
        result = _eval_mapping_code("import os", ["a"], df, 1)
        assert result is None

    def test_blocked_dunder(self):
        df = pd.DataFrame({"a": [1]})
        result = _eval_mapping_code("s.__class__", ["a"], df, 1)
        assert result is None

    def test_blocked_exec(self):
        df = pd.DataFrame({"a": [1]})
        result = _eval_mapping_code("exec('pass')", ["a"], df, 1)
        assert result is None

    def test_missing_source_field(self):
        df = pd.DataFrame({"a": [1]})
        # NaN series can't be cast to int, so eval fails -> returns None
        result = _eval_mapping_code("s.astype(int)", ["nonexistent"], df, 1)
        assert result is None

    def test_empty_code_returns_none(self):
        df = pd.DataFrame({"a": [1]})
        assert _eval_mapping_code("", ["a"], df, 1) is None

    def test_ndarray_converted_to_series(self):
        """numpy arrays of correct length should be accepted and converted."""
        df = pd.DataFrame({"a": [1, 2, 3]})
        result = _eval_mapping_code("np.array([10, 20, 30])", ["a"], df, 3)
        assert list(result) == [10, 20, 30]

    def test_ndarray_wrong_length_rejected(self):
        """numpy arrays of wrong length should be rejected."""
        df = pd.DataFrame({"a": [1, 2, 3]})
        result = _eval_mapping_code("np.array([10, 20])", ["a"], df, 3)
        assert result is None

    def test_scalar_broadcast(self):
        """Scalar results should be broadcast to Series of correct length."""
        df = pd.DataFrame({"a": [1, 2, 3]})
        result = _eval_mapping_code("42", ["a"], df, 3)
        assert list(result) == [42, 42, 42]

    def test_series_wrong_length_rejected(self):
        """Series of wrong length should be rejected."""
        df = pd.DataFrame({"a": [1, 2, 3]})
        result = _eval_mapping_code("pd.Series([1, 2])", ["a"], df, 3)
        assert result is None

    def test_object_builtin_available_for_safe_astype_patterns(self):
        df = pd.DataFrame({"a": ["x", None, "z"]})
        result = _eval_mapping_code("s.combine_first(s).astype(object)", ["a"], df, 3)
        assert list(result) == ["x", None, "z"]

    def test_datetimeindex_result_from_np_where_is_coerced_to_series(self):
        df = pd.DataFrame(
            {
                "collection_date": ["2024-01-01", None],
                "collection_time": ["10:00:00", None],
                "result_date": ["2024-01-01", "2024-01-02"],
                "result_time": ["11:00:00", "12:00:00"],
            }
        )
        result = _eval_mapping_code(
            "pd.to_datetime(np.where(df['collection_date'].notna(), "
            "df['collection_date'].astype(str) + ' ' + df['collection_time'].fillna('00:00:00').astype(str), "
            "df['result_date'].astype(str) + ' ' + df['result_time'].fillna('00:00:00').astype(str)), errors='coerce')",
            ["collection_date", "collection_time", "result_date", "result_time"],
            df,
            2,
        )
        assert list(result.astype(str)) == ["2024-01-01 10:00:00", "2024-01-02 12:00:00"]

    def test_datetimeindex_dt_pattern_is_retried_with_series_wrapper(self):
        df = pd.DataFrame(
            {
                "collection_date": ["2024-01-01", None],
                "collection_time": ["10:00:00", None],
                "result_date": ["2024-01-01", "2024-01-02"],
                "result_time": ["11:00:00", "12:00:00"],
            }
        )
        result = _eval_mapping_code(
            "pd.to_datetime(np.where(df['collection_date'].notna(), "
            "df['collection_date'].astype(str) + ' ' + df['collection_time'].fillna('00:00:00').astype(str), "
            "df['result_date'].astype(str) + ' ' + df['result_time'].fillna('00:00:00').astype(str)), errors='coerce').dt.date",
            ["collection_date", "collection_time", "result_date", "result_time"],
            df,
            2,
        )
        assert list(result.astype(str)) == ["2024-01-01", "2024-01-02"]


class TestBuildConceptDf:
    def test_builds_concept_table(self):
        entries = [
            {
                "concept_name": "Hemoglobin A1c",
                "vocabulary_id": "LOINC",
                "concept_code": "4548-4",
                "domain_id": "Measurement",
                "concept_class_id": "Lab Test",
            },
            {
                "concept_name": "Glucose",
                "vocabulary_id": "LOINC",
                "concept_code": "2345-7",
                "domain_id": "Measurement",
                "concept_class_id": "Lab Test",
            },
        ]
        df = _build_concept_df(entries, 2_000_000_000)
        assert len(df) == 2
        assert df.iloc[0]["concept_id"] == 2_000_000_000
        assert df.iloc[1]["concept_id"] == 2_000_000_001
        assert df.iloc[0]["concept_code"] == "4548-4"

    def test_empty_entries(self):
        df = _build_concept_df([], 2_000_000_000)
        assert len(df) == 0
        assert "concept_id" in df.columns


class TestValidateMappingSpec:
    def test_rejects_multi_statement_code(self):
        mapping_spec = {
            "null_sentinels": [],
            "column_mappings": [
                {
                    "target_field": "measurement_datetime",
                    "source_fields": ["collection_date", "collection_time"],
                    "code": "date_col = df['collection_date']; pd.to_datetime(date_col)",
                }
            ],
            "concept_entries": [],
        }
        target_schema = [
            {"name": "measurement_datetime", "type": "datetime", "required": False},
        ]

        try:
            validate_mapping_spec(mapping_spec, target_schema=target_schema)
        except MappingSpecValidationError as exc:
            assert "single expression" in str(exc)
        else:
            raise AssertionError("Expected multi-statement mapping code to be rejected.")

    def test_accepts_single_expression_code(self):
        mapping_spec = {
            "null_sentinels": [],
            "column_mappings": [
                {
                    "target_field": "measurement_datetime",
                    "source_fields": ["collection_date", "collection_time"],
                    "code": "pd.to_datetime(df['collection_date'] + ' ' + df['collection_time'])",
                }
            ],
            "concept_entries": [],
        }
        target_schema = [
            {"name": "measurement_datetime", "type": "datetime", "required": False},
        ]

        validate_mapping_spec(mapping_spec, target_schema=target_schema)


class TestExecuteMapping:
    def test_end_to_end_simple(self):
        source_df = pd.DataFrame(
            {
                "patient_id": ["PAT-001", "PAT-002"],
                "birth_year": ["1990", "1985"],
                "sex": ["M", "F"],
            }
        )
        mapping_spec = {
            "null_sentinels": [],
            "column_mappings": [
                {
                    "target_field": "year_of_birth",
                    "source_fields": ["birth_year"],
                    "code": "s.astype(int)",
                },
                {
                    "target_field": "gender_source_value",
                    "source_fields": ["sex"],
                    "code": "s",
                },
            ],
            "concept_entries": [],
        }
        target_schema = [
            {"name": "person_id", "type": "integer", "required": True},
            {"name": "year_of_birth", "type": "integer", "required": True},
            {"name": "gender_source_value", "type": "string", "required": False},
            {"name": "gender_concept_id", "type": "integer", "required": True},
        ]

        target_df, concept_df = execute_mapping(
            source_df,
            mapping_spec,
            target_schema=target_schema,
            pk_field="person_id",
            pk_source_field="patient_id",
        )

        assert len(target_df) == 2
        # PK via surrogate map: PAT-001 sorts first -> 1, PAT-002 -> 2
        assert list(target_df["person_id"]) == [1, 2]
        assert list(target_df["year_of_birth"]) == [1990, 1985]
        assert list(target_df["gender_source_value"]) == ["M", "F"]

    def test_pk_fk_consistency(self):
        """PKs and FKs for the same source ID must produce the same integer."""
        patients = pd.DataFrame({"patient_id": ["C", "A", "B"]})
        encounters = pd.DataFrame(
            {"encounter_id": ["E1", "E2", "E3"], "patient_id": ["A", "C", "B"]}
        )

        # Build PK map from patient table
        from src.export.export_helpers import build_surrogate_map

        patient_map = build_surrogate_map(patients["patient_id"])

        # Process patient table -> PK
        pat_result, _ = execute_mapping(
            patients,
            {"null_sentinels": [], "column_mappings": [], "concept_entries": []},
            target_schema=[{"name": "person_id", "type": "integer", "required": True}],
            pk_field="person_id",
            pk_source_field="patient_id",
        )

        # Process encounter table -> FK using same surrogate map
        enc_result, _ = execute_mapping(
            encounters,
            {"null_sentinels": [], "column_mappings": [], "concept_entries": []},
            target_schema=[
                {"name": "visit_id", "type": "integer", "required": True},
                {"name": "person_id", "type": "integer", "required": True},
            ],
            pk_field="visit_id",
            pk_source_field="encounter_id",
            fk_config=[
                {"target_field": "person_id", "source_field": "patient_id"},
            ],
            surrogate_maps={"patient_id": patient_map},
        )

        # Patient "A" should get the same person_id in both tables
        # In patient table: A sorts to index 0 -> person_id = 1
        a_pk = pat_result.loc[patients["patient_id"] == "A", "person_id"].iloc[0]
        # In encounter table: FK for patient_id "A" uses same map
        a_fk = enc_result.loc[encounters["patient_id"] == "A", "person_id"].iloc[0]
        assert a_pk == a_fk, f"PK {a_pk} != FK {a_fk} for patient A"

    def test_type_concept_ids_set_by_executor(self):
        """Type concept ID constants should be set by executor, not LLM."""
        source_df = pd.DataFrame({"lab_id": ["L1", "L2"], "val": ["1", "2"]})
        mapping_spec = {
            "null_sentinels": [],
            "column_mappings": [
                {
                    "target_field": "measurement_type_concept_id",
                    "source_fields": ["val"],
                    "code": "pd.Series([99999] * len(s))",  # LLM tries to set wrong value
                },
            ],
            "concept_entries": [],
        }
        target_schema = [
            {"name": "measurement_id", "type": "integer", "required": True},
            {"name": "measurement_type_concept_id", "type": "integer", "required": True},
        ]

        target_df, _ = execute_mapping(
            source_df,
            mapping_spec,
            target_schema=target_schema,
            pk_field="measurement_id",
            pk_source_field="lab_id",
            type_concept_ids={"measurement_type_concept_id": 32817},
        )

        # Executor's value wins over LLM's
        assert list(target_df["measurement_type_concept_id"]) == [32817, 32817]

    def test_string_concept_id_replaced_with_zero(self):
        """If LLM outputs string values for *_concept_id, executor replaces with 0."""
        source_df = pd.DataFrame({"id": ["1", "2"], "name": ["foo", "bar"]})
        mapping_spec = {
            "null_sentinels": [],
            "column_mappings": [
                {
                    "target_field": "test_concept_id",
                    "source_fields": ["name"],
                    "code": "s",  # passes strings — schema violation
                },
            ],
            "concept_entries": [],
        }
        target_schema = [
            {"name": "pk", "type": "integer", "required": True},
            {"name": "test_concept_id", "type": "integer", "required": True},
        ]

        target_df, _ = execute_mapping(
            source_df,
            mapping_spec,
            target_schema=target_schema,
            pk_field="pk",
        )

        assert list(target_df["test_concept_id"]) == [0, 0]

    def test_direct_concept_id_preserves_integers_and_numeric_strings(self):
        source_df = pd.DataFrame({"id": ["1", "2"], "sex": ["M", "F"]})
        mapping_spec = {
            "null_sentinels": [],
            "column_mappings": [
                {
                    "target_field": "gender_concept_id",
                    "source_fields": ["sex"],
                    "code": "s.str.upper().map({'M': 8507, 'F': '8532'})",
                },
            ],
            "concept_entries": [],
        }
        target_schema = [
            {"name": "person_id", "type": "integer", "required": True},
            {"name": "gender_concept_id", "type": "integer", "required": True},
        ]

        target_df, _ = execute_mapping(
            source_df,
            mapping_spec,
            target_schema=target_schema,
            pk_field="person_id",
            pk_source_field="id",
            direct_concept_id_fields={"gender_concept_id"},
        )

        assert list(target_df["gender_concept_id"]) == [8507, 8532]

    def test_direct_concept_id_invalid_values_fail_closed(self):
        source_df = pd.DataFrame({"id": ["1", "2", "3"], "visit_type": ["x", "y", "z"]})
        mapping_spec = {
            "null_sentinels": [],
            "column_mappings": [
                {
                    "target_field": "visit_concept_id",
                    "source_fields": ["visit_type"],
                    "code": "pd.Series(['9201', 'inpatient', '9202.5'])",
                },
            ],
            "concept_entries": [],
        }
        target_schema = [
            {"name": "visit_occurrence_id", "type": "integer", "required": True},
            {"name": "visit_concept_id", "type": "integer", "required": True},
        ]

        target_df, _ = execute_mapping(
            source_df,
            mapping_spec,
            target_schema=target_schema,
            pk_field="visit_occurrence_id",
            pk_source_field="id",
            direct_concept_id_fields=["visit_concept_id"],
        )

        assert list(target_df["visit_concept_id"]) == [9201, 0, 0]

    def test_direct_concept_fields_do_not_block_loinc_concept_entry_linking(self):
        source_df = pd.DataFrame({"lab_id": ["L1", "L2"], "lab_code": ["4548-4", "2339-0"]})
        mapping_spec = {
            "null_sentinels": [],
            "column_mappings": [
                {
                    "target_field": "measurement_concept_id",
                    "source_fields": ["lab_code"],
                    "code": "pd.Series([0] * len(s))",
                },
                {
                    "target_field": "measurement_source_value",
                    "source_fields": ["lab_code"],
                    "code": "s",
                },
            ],
            "concept_entries": [
                {
                    "concept_name": "Hemoglobin A1c",
                    "vocabulary_id": "LOINC",
                    "concept_code": "4548-4",
                    "domain_id": "Measurement",
                    "concept_class_id": "Lab Test",
                },
                {
                    "concept_name": "Glucose",
                    "vocabulary_id": "LOINC",
                    "concept_code": "2339-0",
                    "domain_id": "Measurement",
                    "concept_class_id": "Lab Test",
                },
            ],
        }
        target_schema = [
            {"name": "measurement_id", "type": "integer", "required": True},
            {"name": "measurement_concept_id", "type": "integer", "required": True},
            {"name": "measurement_source_value", "type": "string", "required": True},
        ]

        target_df, _ = execute_mapping(
            source_df,
            mapping_spec,
            target_schema=target_schema,
            pk_field="measurement_id",
            pk_source_field="lab_id",
            direct_concept_id_fields={"gender_concept_id", "visit_concept_id"},
        )

        assert list(target_df["measurement_concept_id"]) == [2_000_000_000, 2_000_000_001]

    def test_fixed_value_fields_override_model_output(self):
        source_df = pd.DataFrame({"patient_id": ["PAT-1"], "race": ["White"]})
        mapping_spec = {
            "null_sentinels": [],
            "column_mappings": [
                {
                    "target_field": "race_concept_id",
                    "source_fields": ["race"],
                    "code": "8527",
                }
            ],
            "concept_entries": [],
        }
        target_schema = [
            {"name": "person_id", "type": "integer", "required": True},
            {"name": "race_concept_id", "type": "integer", "required": True},
        ]

        target_df, _ = execute_mapping(
            source_df,
            mapping_spec,
            target_schema=target_schema,
            pk_field="person_id",
            pk_source_field="patient_id",
            fixed_value_fields={"race_concept_id": 0},
        )

        assert list(target_df["race_concept_id"]) == [0]
