"""Unit tests for source-side terminology artifact helpers."""

from __future__ import annotations

from src.perturb.scenario_artifacts import (
    append_source_term_row,
    init_source_term_rows,
    source_term_map_to_dataframe,
)


def test_source_term_map_helpers_emit_stable_sorted_rows() -> None:
    rows = init_source_term_rows()
    append_source_term_row(
        rows,
        scenario_id="run_L1+L2+L3",
        source_table="med_order",
        source_field="medication",
        source_value_type="name",
        source_value="HCTZ 25 mg tab",
        source_code_system="",
        canonical_table="canonical_med_order",
        canonical_code_field="drug_code",
        canonical_local_code="MED-000005",
        canonical_display_name="Hydrochlorothiazide 25 MG Oral Tablet",
        standard_code="310798",
        standard_system="RxNorm",
        item_type="med",
        relationship_type="brand_generic",
        reversible=True,
        notes="test row",
    )
    append_source_term_row(
        rows,
        scenario_id="run_L1+L2+L3",
        source_table="lab_result",
        source_field="lab_code",
        source_value_type="code",
        source_value="CHEM-701",
        source_code_system="LIS",
        canonical_table="canonical_lab_result",
        canonical_code_field="test_code",
        canonical_local_code="LAB-000001",
        canonical_display_name="Hemoglobin A1c/Hemoglobin.total in Blood",
        standard_code="4548-4",
        standard_system="LOINC",
        item_type="lab",
        relationship_type="code_substitution",
        reversible=True,
        notes="test row",
    )

    df = source_term_map_to_dataframe(rows)

    assert list(df.columns) == [
        "scenario_id",
        "source_table",
        "source_field",
        "source_value_type",
        "source_value",
        "source_code_system",
        "canonical_table",
        "canonical_code_field",
        "canonical_local_code",
        "canonical_display_name",
        "standard_code",
        "standard_system",
        "item_type",
        "relationship_type",
        "reversible",
        "classification_hint",
        "accepted_alternate_codes",
        "notes",
    ]
    assert list(df["source_table"]) == ["lab_result", "med_order"]
    assert df.iloc[0]["source_field"] == "lab_code"
    assert df.iloc[1]["canonical_local_code"] == "MED-000005"
