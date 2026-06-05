from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.eval.axes.measurement.unit_value import build_measurement_unit_axis


def test_measurement_unit_axis_accepts_reviewed_unit_alias_equivalence(
    tmp_path: Path,
) -> None:
    _write_term_map(
        tmp_path,
        benchmark_run_id="bench",
        rows=[
            {
                "local_code": "LAB-000001",
                "standard_code": "6690-2",
                "standard_system": "LOINC",
                "item_type": "lab",
                "local_name": "WBC",
            }
        ],
    )

    truth_df = pd.DataFrame(
        [
            {
                "measurement_id": "1",
                "unit_source_value": "10*3/uL",
                "value_as_number": "9.3",
                "range_low": "4.5",
                "range_high": "11.0",
                "value_source_value": "9.3",
            }
        ]
    )
    agent_df = pd.DataFrame(
        [
            {
                "measurement_id": "1",
                "unit_source_value": "10^9/L",
                "value_as_number": "9.3",
                "range_low": "4.5",
                "range_high": "11.0",
                "value_source_value": "9.3 10^9/L",
            }
        ]
    )
    canonical_df = pd.DataFrame(
        [
            {
                "lab_result_id": "LABR-000001",
                "test_code": "LAB-000001",
                "test_name": "WBC",
            }
        ]
    )

    result = build_measurement_unit_axis(
        agent_df=agent_df,
        truth_df=truth_df,
        canonical_lab_result_df=canonical_df,
        benchmark_run_id="bench",
        ground_truth_root=tmp_path / "ground_truth",
    )

    axis = result["axis"]
    diffs = result["diffs"]

    assert axis["semantic_equivalent_rows"] == 1
    assert axis["accepted_row_match_rate"] == 1.0
    assert axis["exact_row_match_rate"] == 0.0
    assert axis["fields"]["unit_source_value"]["semantic_equivalent_matches"] == 1
    assert axis["fields"]["value_source_value"]["semantic_equivalent_matches"] == 1
    assert set(diffs["outcome"]) == {"semantic_equivalent"}


def test_measurement_unit_axis_accepts_reviewed_scale_conversion(
    tmp_path: Path,
) -> None:
    _write_term_map(
        tmp_path,
        benchmark_run_id="bench",
        rows=[
            {
                "local_code": "LAB-000079",
                "standard_code": "38483-4",
                "standard_system": "LOINC",
                "item_type": "lab",
                "local_name": "Creatinine",
            }
        ],
    )

    truth_df = pd.DataFrame(
        [
            {
                "measurement_id": "1",
                "unit_source_value": "mg/dL",
                "value_as_number": "0.7",
                "range_low": "0.7",
                "range_high": "1.3",
                "value_source_value": "<1.1",
            }
        ]
    )
    agent_df = pd.DataFrame(
        [
            {
                "measurement_id": "1",
                "unit_source_value": "umol/L",
                "value_as_number": "61.88",
                "range_low": "61.88",
                "range_high": "114.92",
                "value_source_value": "<97.24 umol/L",
            }
        ]
    )
    canonical_df = pd.DataFrame(
        [
            {
                "lab_result_id": "LABR-000001",
                "test_code": "LAB-000079",
                "test_name": "Creatinine",
            }
        ]
    )

    result = build_measurement_unit_axis(
        agent_df=agent_df,
        truth_df=truth_df,
        canonical_lab_result_df=canonical_df,
        benchmark_run_id="bench",
        ground_truth_root=tmp_path / "ground_truth",
    )

    axis = result["axis"]

    assert axis["semantic_equivalent_rows"] == 1
    assert axis["accepted_row_match_rate"] == 1.0
    assert axis["fields"]["value_as_number"]["semantic_equivalent_matches"] == 1
    assert axis["fields"]["range_low"]["semantic_equivalent_matches"] == 1
    assert axis["fields"]["range_high"]["semantic_equivalent_matches"] == 1
    assert axis["fields"]["value_source_value"]["semantic_equivalent_matches"] == 1
    assert axis["applied_rule_counts"] == {"creatinine_mgdl_to_umoll": 1}


def test_measurement_unit_axis_keeps_unsupported_unit_changes_as_mismatches(
    tmp_path: Path,
) -> None:
    _write_term_map(
        tmp_path,
        benchmark_run_id="bench",
        rows=[
            {
                "local_code": "LAB-000002",
                "standard_code": "4548-4",
                "standard_system": "LOINC",
                "item_type": "lab",
                "local_name": "HbA1c",
            }
        ],
    )

    truth_df = pd.DataFrame(
        [
            {
                "measurement_id": "1",
                "unit_source_value": "%",
                "value_as_number": "6.5",
                "range_low": "4.0",
                "range_high": "6.0",
                "value_source_value": "6.5",
            }
        ]
    )
    agent_df = pd.DataFrame(
        [
            {
                "measurement_id": "1",
                "unit_source_value": "mg/dL",
                "value_as_number": "6.5",
                "range_low": "4.0",
                "range_high": "6.0",
                "value_source_value": "6.5 mg/dL",
            }
        ]
    )
    canonical_df = pd.DataFrame(
        [
            {
                "lab_result_id": "LABR-000001",
                "test_code": "LAB-000002",
                "test_name": "HbA1c",
            }
        ]
    )

    result = build_measurement_unit_axis(
        agent_df=agent_df,
        truth_df=truth_df,
        canonical_lab_result_df=canonical_df,
        benchmark_run_id="bench",
        ground_truth_root=tmp_path / "ground_truth",
    )

    axis = result["axis"]
    diffs = result["diffs"]

    assert axis["mismatched_rows"] == 1
    assert axis["accepted_row_match_rate"] == 0.0
    assert axis["fields"]["unit_source_value"]["mismatches"] == 1
    assert axis["fields"]["value_source_value"]["mismatches"] == 1
    assert "mismatch" in set(diffs["outcome"])


def _write_term_map(tmp_path: Path, *, benchmark_run_id: str, rows: list[dict[str, str]]) -> None:
    ground_truth_dir = tmp_path / "ground_truth" / benchmark_run_id
    ground_truth_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ground_truth_dir / "term_map.csv", index=False)
