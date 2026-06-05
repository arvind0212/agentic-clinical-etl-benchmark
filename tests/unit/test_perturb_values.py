"""Unit tests for L4 value perturbation operators."""

from __future__ import annotations

import json

import pandas as pd
import numpy as np

from src.perturb.builder import apply_layer, load_layer_recipes
from src.perturb.scenario_artifacts import (
    scenario_attainability_map_to_dataframe,
    append_source_term_row,
    init_scenario_transform_rows,
    init_source_term_rows,
    scenario_transform_map_to_dataframe,
)
from src.perturb.value_operators import (
    apply_lab_unit_alias_substitution,
    build_l4_scenario_attainability_rows,
    _classify_raw_numeric_style,
    _parse_localized_numeric,
    _parse_reference_range,
    _resolve_lab_term_meta,
)

SEED = 42
SCENARIO = "test-l4"


def _rng(seed: int = SEED) -> np.random.Generator:
    return np.random.default_rng(seed)


def _recipe() -> dict:
    return load_layer_recipes("configs/perturbations/layer_recipes.yaml")


def _make_l3_tables() -> dict[str, pd.DataFrame]:
    patient = pd.DataFrame(
        {
            "patient_id": ["P1"],
            "dob": ["1990-01-01"],
            "gender_code": ["Male"],
            "race_text": ["White"],
        }
    )
    encounter = pd.DataFrame(
        {
            "encounter_id": ["E1"],
            "patient_id": ["P1"],
            "visit_type": ["Outpatient"],
            "admit_date": ["2024-03-15"],
            "admit_time": ["10:00:00"],
            "discharge_date": [pd.NA],
            "discharge_time": [pd.NA],
            "care_unit": ["General Medicine"],
        }
    )
    lab_result = pd.DataFrame(
        {
            "lab_result_id": [
                "LG1",
                "LC1",
                "LB1",
                "LCA1",
                "LF1",
                "LNP1",
                "LTN1",
                "LW1",
                "LP1",
                "LR1",
                "LRDW1",
                "LNYHA1",
                "LNULL1",
                "LAMB1",
                "LMISS1",
            ],
            "patient_id": ["P1"] * 15,
            "encounter_id": ["E1"] * 15,
            "lab_code": [
                "CHEM-100",
                "CHEM-200",
                "CHEM-300",
                "CHEM-400",
                "CHEM-500",
                "CARD-600",
                "CARD-700",
                "HEM-800",
                "HEM-900",
                "HEM-910",
                "HEM-920",
                "SCORE-930",
                "CHEM-940",
                "CHEM-950",
                "CHEM-960",
            ],
            "lab_name": [
                "Glucose, WB",
                "Creatinine, serum",
                "BUN, serum",
                "Calcium, serum",
                "Ferritin",
                "NT-proBNP, serum",
                "hs-TnI, serum",
                "WBC",
                "Plt",
                "RBC",
                "RDW, WB",
                "NYHA class",
                "Glucose, WB",
                "Glucose, serum",
                "Glucose, serum",
            ],
            "result_date": ["2024-03-15"] * 15,
            "result_time": ["10:30:00"] * 15,
            "specimen_type": ["Blood"] * 15,
            "collection_date": ["2024-03-15"] * 15,
            "collection_time": ["10:15:00"] * 15,
            "result_num": [
                "126,0",
                "1,2",
                "28,0",
                "9,2",
                "120,0",
                "350,0",
                "0,0",
                "6,5",
                "250,0",
                "4,7",
                "13,5",
                "3",
                "missing",
                "110,0",
                "108,0",
            ],
            "result_text": [
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                pd.NA,
                "Class III",
                pd.NA,
                pd.NA,
                pd.NA,
            ],
            "result_value_raw": [
                "126.0",
                "<1.2",
                "28.0",
                "9.2",
                "120.0",
                "350.0",
                "<0.0",
                "6.5",
                "250.0",
                "4.7",
                "13.5",
                "Class III",
                "missing",
                "110.0",
                "108.0",
            ],
            "value_code": [pd.NA] * 15,
            "value_code_system": [pd.NA] * 15,
            "unit": [
                "mg/dL",
                "mg/dL",
                "mg/dL",
                "mg/dL",
                "ug/L",
                "pg/mL",
                "pg/mL",
                "10*3/uL",
                "10*3/uL",
                "10*6/uL",
                "%",
                "",
                "mg/dL",
                "mg/dL",
                "mg/dL",
            ],
            "reference_range_text": [
                "70,0 - 100,0",
                "0,7 - 1,3",
                "7,0 - 20,0",
                "8,6 - 10,2",
                "30,0 - 400,0",
                "0,0 - 125,0",
                "0,0 - 14,0",
                "4,0 - 11,0",
                "150,0 - 450,0",
                "4,2 - 5,8",
                "11,0 - 15,0",
                "",
                "70,0 - 100,0",
                "70,0 - 100,0",
                "70,0 - 100,0",
            ],
            "abnormal_flag": [pd.NA] * 15,
            "result_status": ["Final"] * 15,
            "priority": ["Routine"] * 15,
            "comments": [pd.NA] * 15,
        }
    )
    med_order = pd.DataFrame(
        {
            "med_order_id": ["MO1"],
            "patient_id": ["P1"],
            "encounter_id": ["E1"],
            "med_code": ["FORM-0001"],
            "medication": ["HCTZ 25 mg tab"],
            "start_date": ["2024-03-15"],
            "start_time": ["11:00:00"],
            "generic_name": ["HCTZ"],
            "strength": ["25 mg"],
            "prn_flag": ["N"],
            "order_date": ["2024-03-15"],
            "order_time": ["10:45:00"],
            "stop_date": [pd.NA],
            "stop_time": [pd.NA],
            "status_text": ["Active"],
            "indication": [pd.NA],
            "quantity": ["30"],
            "days_supply": ["30"],
            "refills": ["1"],
            "sig": ["25 mg oral daily tablet"],
        }
    )
    med_admin = pd.DataFrame(
        {
            "med_admin_id": ["MA1"],
            "patient_id": ["P1"],
            "encounter_id": ["E1"],
            "med_code": ["FORM-0001"],
            "medication": ["HCTZ 25 mg tab"],
            "admin_date": ["2024-03-15"],
            "admin_time": ["12:00:00"],
            "linked_order_id": ["MO1"],
            "admin_end_date": [pd.NA],
            "admin_end_time": [pd.NA],
            "administered_dose": ["25 mg"],
            "route": ["Oral"],
            "infusion_rate": [pd.NA],
            "infusion_rate_unit": [pd.NA],
            "admin_type": ["Bolus"],
        }
    )
    return {
        "canonical_patient": patient,
        "canonical_encounter": encounter,
        "canonical_lab_result": lab_result,
        "canonical_med_order": med_order,
        "canonical_med_admin": med_admin,
    }


def _make_source_term_rows(*, include_ambiguous: bool = True) -> list[dict]:
    rows = init_source_term_rows()
    mappings = [
        ("CHEM-100", "LAB-000101", "2339-0", "Glucose [Mass/volume] in Blood"),
        ("CHEM-200", "LAB-000102", "2160-0", "Creatinine [Mass/volume] in Serum or Plasma"),
        ("CHEM-300", "LAB-000103", "3094-0", "Urea nitrogen [Mass/volume] in Serum or Plasma"),
        ("CHEM-400", "LAB-000104", "17861-6", "Calcium [Mass/volume] in Serum or Plasma"),
        ("CHEM-500", "LAB-000105", "2276-4", "Ferritin [Mass/volume] in Serum or Plasma"),
        ("CARD-600", "LAB-000106", "33762-6", "Natriuretic peptide.B prohormone N-Terminal [Mass/volume] in Serum or Plasma"),
        ("CARD-700", "LAB-000107", "89579-7", "Troponin I.cardiac [Mass/volume] in Serum or Plasma by High sensitivity method"),
        ("HEM-800", "LAB-000108", "6690-2", "Leukocytes [#/volume] in Blood by Automated count"),
        ("HEM-900", "LAB-000109", "777-3", "Platelets [#/volume] in Blood by Automated count"),
        ("HEM-910", "LAB-000110", "789-8", "Erythrocytes [#/volume] in Blood by Automated count"),
        ("HEM-920", "LAB-000111", "788-0", "Erythrocyte distribution width [Ratio] by Automated count"),
        ("SCORE-930", "LAB-000112", "88020-3", "New York Heart Association functional classification"),
        ("CHEM-940", "LAB-000113", "2339-0", "Glucose [Mass/volume] in Blood"),
    ]
    for source_value, local_code, standard_code, local_name in mappings:
        append_source_term_row(
            rows,
            scenario_id=SCENARIO,
            source_table="lab_result",
            source_field="lab_code",
            source_value_type="code",
            source_value=source_value,
            source_code_system="LIS",
            canonical_table="canonical_lab_result",
            canonical_code_field="test_code",
            canonical_local_code=local_code,
            canonical_display_name=local_name,
            standard_code=standard_code,
            standard_system="LOINC",
            item_type="lab",
            relationship_type="code_substitution",
            reversible=True,
            notes="test row",
        )
    if include_ambiguous:
        append_source_term_row(
            rows,
            scenario_id=SCENARIO,
            source_table="lab_result",
            source_field="lab_code",
            source_value_type="code",
            source_value="CHEM-950",
            source_code_system="LIS",
            canonical_table="canonical_lab_result",
            canonical_code_field="test_code",
            canonical_local_code="LAB-000114",
            canonical_display_name="Glucose [Mass/volume] in Blood",
            standard_code="2339-0",
            standard_system="LOINC",
            item_type="lab",
            relationship_type="code_substitution",
            reversible=True,
            notes="ambiguous test row",
        )
        append_source_term_row(
            rows,
            scenario_id=SCENARIO,
            source_table="lab_result",
            source_field="lab_code",
            source_value_type="code",
            source_value="CHEM-950",
            source_code_system="LIS",
            canonical_table="canonical_lab_result",
            canonical_code_field="test_code",
            canonical_local_code="LAB-000115",
            canonical_display_name="Glucose [Mass/volume] in Serum or Plasma",
            standard_code="2345-7",
            standard_system="LOINC",
            item_type="lab",
            relationship_type="code_substitution",
            reversible=True,
            notes="ambiguous test row",
        )
    return rows


def _apply_l4(
    seed: int = SEED,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    source_term_rows = _make_source_term_rows()
    scenario_transform_rows = init_scenario_transform_rows()
    before_tables = _make_l3_tables()
    perturbed, prov = apply_layer(
        before_tables,
        layer_id="L4",
        recipe=_recipe(),
        rng=_rng(seed),
        schema={},
        scenario_id=SCENARIO,
        seed=seed,
        source_term_rows=source_term_rows,
        scenario_transform_rows=scenario_transform_rows,
    )
    attainability = scenario_attainability_map_to_dataframe(
        build_l4_scenario_attainability_rows(
            before_tables=before_tables,
            after_tables=perturbed,
            layer_config=_recipe()["layers"]["L4"],
            source_term_rows=source_term_rows,
            scenario_id=SCENARIO,
        )
    )
    return (
        perturbed,
        prov,
        scenario_transform_map_to_dataframe(scenario_transform_rows),
        attainability,
    )


def test_resolve_lab_term_meta_requires_exact_mapping() -> None:
    source_term_rows = _make_source_term_rows()

    unique = _resolve_lab_term_meta(source_term_rows, lab_code="CHEM-100")
    missing = _resolve_lab_term_meta(source_term_rows, lab_code="CHEM-960")
    ambiguous = _resolve_lab_term_meta(source_term_rows, lab_code="CHEM-950")

    assert unique is not None
    assert unique["standard_code"] == "2339-0"
    assert missing is None
    assert ambiguous is None


def test_parse_localized_numeric_accepts_decimal_comma_and_rejects_non_numeric() -> None:
    assert _parse_localized_numeric("7,1") == 7.1
    assert _parse_localized_numeric("105") == 105.0
    assert _parse_localized_numeric("0,0") == 0.0
    assert _parse_localized_numeric("--") is None
    assert _parse_localized_numeric("NULL") is None
    assert _parse_localized_numeric("Class III") is None
    assert _parse_localized_numeric("<7.1") is None


def test_parse_reference_range_requires_exact_low_high_pair() -> None:
    assert _parse_reference_range("4,0 - 6,0") == (4.0, 6.0)
    assert _parse_reference_range("70,0 - 100,0") == (70.0, 100.0)
    assert _parse_reference_range("4,0") is None
    assert _parse_reference_range("4,0 to 6,0") is None
    assert _parse_reference_range("<5,0 - 9,0") is None


def test_classify_raw_numeric_style_distinguishes_plain_and_comparator() -> None:
    assert _classify_raw_numeric_style("7.1") == "raw_numeric_plain"
    assert _classify_raw_numeric_style("105") == "raw_numeric_plain"
    assert _classify_raw_numeric_style("<7.1") == "raw_numeric_comparator"
    assert _classify_raw_numeric_style("<=5.0") == "raw_numeric_comparator"
    assert _classify_raw_numeric_style("Class III") is None
    assert _classify_raw_numeric_style("7.1 mg/dL") is None


def test_l4_is_deterministic_with_fixed_seed() -> None:
    first_tables, first_prov, first_transforms, first_attainability = _apply_l4()
    second_tables, second_prov, second_transforms, second_attainability = _apply_l4()

    for table_name in first_tables:
        pd.testing.assert_frame_equal(first_tables[table_name], second_tables[table_name])
    pd.testing.assert_frame_equal(first_prov, second_prov)
    pd.testing.assert_frame_equal(first_transforms, second_transforms)
    pd.testing.assert_frame_equal(first_attainability, second_attainability)


def test_l4_preserves_row_counts_and_column_sets() -> None:
    original = _make_l3_tables()
    perturbed, _, _, _ = _apply_l4()

    for table_name, original_df in original.items():
        assert len(perturbed[table_name]) == len(original_df)
        assert list(perturbed[table_name].columns) == list(original_df.columns)


def test_l4_each_unit_alias_rule_rewrites_only_unit() -> None:
    perturbed = apply_lab_unit_alias_substitution(
        _make_l3_tables(),
        config=_recipe()["layers"]["L4"]["operators"][0],
        schema={},
        rng=_rng(),
        provenance=[],
        scenario_id=SCENARIO,
        seed=SEED,
        source_term_rows=_make_source_term_rows(),
        scenario_transform_rows=init_scenario_transform_rows(),
    )
    original = _make_l3_tables()["canonical_lab_result"].set_index("lab_result_id")
    lab = perturbed["canonical_lab_result"].set_index("lab_result_id")

    expected_units = {
        "LF1": "ng/mL",
        "LNP1": "ng/L",
        "LTN1": "ng/L",
        "LW1": "10^9/L",
        "LP1": "10^9/L",
        "LR1": "10^12/L",
    }
    for row_id, expected_unit in expected_units.items():
        assert lab.at[row_id, "unit"] == expected_unit
        assert lab.at[row_id, "result_num"] == original.at[row_id, "result_num"]
        assert lab.at[row_id, "reference_range_text"] == original.at[row_id, "reference_range_text"]
        assert lab.at[row_id, "result_value_raw"] == original.at[row_id, "result_value_raw"]


def test_l4_each_scale_rule_rewrites_numeric_unit_range_and_raw_value() -> None:
    perturbed, _, _, _ = _apply_l4()
    lab = perturbed["canonical_lab_result"].set_index("lab_result_id")

    assert lab.at["LG1", "result_num"] == "6,992929"
    assert lab.at["LG1", "unit"] == "mmol/L"
    assert lab.at["LG1", "reference_range_text"] == "3,884961 - 5,549944"
    assert lab.at["LG1", "result_value_raw"] == "6.992929 mmol/L"

    assert lab.at["LC1", "result_num"] == "106,08"
    assert lab.at["LC1", "unit"] == "umol/L"
    assert lab.at["LC1", "reference_range_text"] == "61,88 - 114,92"
    assert lab.at["LC1", "result_value_raw"] == "<106.08 umol/L"

    assert lab.at["LB1", "result_num"] == "9,996"
    assert lab.at["LB1", "unit"] == "mmol/L"
    assert lab.at["LB1", "reference_range_text"] == "2,499 - 7,14"
    assert lab.at["LB1", "result_value_raw"] == "9.996 mmol/L"

    assert lab.at["LCA1", "result_num"] == "2,2954"
    assert lab.at["LCA1", "unit"] == "mmol/L"
    assert lab.at["LCA1", "reference_range_text"] == "2,1457 - 2,5449"
    assert lab.at["LCA1", "result_value_raw"] == "2.2954 mmol/L"
    assert lab.at["LTN1", "unit"] == "ng/L"
    assert lab.at["LTN1", "result_value_raw"] == "<0.0"


def test_l4_skips_blacklisted_ambiguous_missing_and_unparseable_rows() -> None:
    original = _make_l3_tables()["canonical_lab_result"].set_index("lab_result_id")
    perturbed, _, transforms, _ = _apply_l4()
    lab = perturbed["canonical_lab_result"].set_index("lab_result_id")

    for row_id in ["LRDW1", "LNYHA1", "LNULL1", "LAMB1", "LMISS1"]:
        assert lab.loc[row_id].equals(original.loc[row_id])

    assert "788-0" not in transforms["params_json"].astype(str).str.cat(sep=" ")
    assert not transforms["rule_id"].duplicated().any()


def test_l4_medication_tables_are_strict_noops() -> None:
    original = _make_l3_tables()
    perturbed, _, _, _ = _apply_l4()

    pd.testing.assert_frame_equal(
        perturbed["canonical_med_order"],
        original["canonical_med_order"],
    )
    pd.testing.assert_frame_equal(
        perturbed["canonical_med_admin"],
        original["canonical_med_admin"],
    )


def test_l4_provenance_rows_and_transform_rows_are_present_and_reversible() -> None:
    _, prov, transforms, _ = _apply_l4()

    assert set(prov["operator_id"]) == {
        "lab_unit_alias_substitution",
        "lab_scale_drift",
        "lab_numeric_plus_unit_raw_rendering",
        "lab_censored_numeric_raw_rendering",
    }
    assert prov["reversible"].all()
    assert prov["seed"].eq(SEED).all()
    assert transforms["rule_id"].tolist() == [
        "bun_mgdl_to_mmoll",
        "calcium_mgdl_to_mmoll",
        "count_103uL_to_109L",
        "creatinine_mgdl_to_umoll",
        "ferritin_ugL_to_ngmL",
        "glucose_mgdl_to_mmoll",
        "ntprobnp_pgml_to_ngL",
        "rbc_106uL_to_1012L",
        "troponin_pgml_to_ngL",
    ]


def test_l4_scale_transform_rows_emit_exact_inverse_round_trip_contract() -> None:
    _, _, transforms, _ = _apply_l4()

    glucose_params = json.loads(
        transforms.loc[transforms["rule_id"] == "glucose_mgdl_to_mmoll", "params_json"].item()
    )

    assert glucose_params["reversibility_contract"] == "exact_source_string_via_inverse_rounding"
    assert glucose_params["emitted_format_by_field"]["result_num"]["precision"] == 6
    assert glucose_params["source_format_by_field"]["result_num"]["precision"] == 1
    assert glucose_params["source_format_by_field"]["reference_range_text"]["separator"] == " - "
    assert round(3.884961 * glucose_params["inverse_factor"], 1) == 70.0


def test_l4_attainability_rows_mark_applied_and_explicit_abstention_cases() -> None:
    _, _, _, attainability = _apply_l4()

    assert list(attainability.columns) == [
        "scenario_id",
        "layer",
        "source_table",
        "source_record_id_field",
        "source_record_id",
        "source_code_field",
        "source_code_value",
        "standard_code",
        "standard_system",
        "rule_id",
        "attainable",
        "reason_code",
        "notes",
    ]
    assert attainability["attainable"].sum() == 10
    assert len(attainability[~attainability["attainable"]]) == 4
    assert set(attainability[~attainability["attainable"]]["reason_code"]) == {
        "ambiguous_term_mapping",
        "blacklisted_standard_code",
        "non_numeric_result_num",
    }
    assert attainability.loc[
        attainability["source_record_id"] == "LG1", "reason_code"
    ].item() == "rule_applied"
    assert attainability.loc[
        attainability["source_record_id"] == "LRDW1", "reason_code"
    ].item() == "blacklisted_standard_code"
    assert attainability.loc[
        attainability["source_record_id"] == "LNULL1", "reason_code"
    ].item() == "non_numeric_result_num"
    assert attainability.loc[
        attainability["source_record_id"] == "LAMB1", "reason_code"
    ].item() == "ambiguous_term_mapping"
    assert "LMISS1" not in set(attainability["source_record_id"])
