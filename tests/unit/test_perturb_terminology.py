"""Unit tests for L3 terminology perturbation operators."""

from __future__ import annotations

import pandas as pd
import numpy as np

from src.perturb.builder import apply_layer, load_layer_recipes
from src.perturb.scenario_artifacts import init_source_term_rows, source_term_map_to_dataframe

SEED = 42
SCENARIO = "test-l3"


def _rng(seed: int = SEED) -> np.random.Generator:
    return np.random.default_rng(seed)


def _recipe() -> dict:
    return load_layer_recipes("configs/perturbations/layer_recipes.yaml")


def _make_term_map() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "local_code": "LAB-000001",
                "standard_code": "2339-0",
                "standard_system": "LOINC",
                "item_type": "lab",
                "local_name": "Glucose [Mass/volume] in Blood",
            },
            {
                "local_code": "LAB-000002",
                "standard_code": "2345-7",
                "standard_system": "LOINC",
                "item_type": "lab",
                "local_name": "Glucose [Mass/volume] in Serum or Plasma",
            },
            {
                "local_code": "LAB-000003",
                "standard_code": "33914-3",
                "standard_system": "LOINC",
                "item_type": "lab",
                "local_name": "Glomerular filtration rate/1.73 sq M.predicted [Volume Rate/Area] in Serum or Plasma by Creatinine-based formula (MDRD)",
            },
            {
                "local_code": "LAB-000004",
                "standard_code": "32623-1",
                "standard_system": "LOINC",
                "item_type": "lab",
                "local_name": "Platelet [Entitic mean volume] in Blood by Automated count",
            },
            {
                "local_code": "LAB-000005",
                "standard_code": "788-0",
                "standard_system": "LOINC",
                "item_type": "lab",
                "local_name": "Erythrocyte [DistWidth] in Blood by Automated count",
            },
            {
                "local_code": "MED-000001",
                "standard_code": "351137",
                "standard_system": "RxNorm",
                "item_type": "med",
                "local_name": "albuterol 0.21 MG/ML Inhalation Solution",
            },
            {
                "local_code": "MED-000002",
                "standard_code": "573621",
                "standard_system": "RxNorm",
                "item_type": "med",
                "local_name": "albuterol 90 MCG/ACTUAT Inhalation Aerosol",
            },
            {
                "local_code": "MED-000003",
                "standard_code": "4603",
                "standard_system": "RxNorm",
                "item_type": "med",
                "local_name": "furosemide 40 MG Oral Tablet",
            },
            {
                "local_code": "MED-000004",
                "standard_code": "1719286",
                "standard_system": "RxNorm",
                "item_type": "med",
                "local_name": "10 ML furosemide 10 MG/ML Injection",
            },
            {
                "local_code": "MED-000005",
                "standard_code": "310798",
                "standard_system": "RxNorm",
                "item_type": "med",
                "local_name": "Hydrochlorothiazide 25 MG Oral Tablet",
            },
            {
                "local_code": "MED-000006",
                "standard_code": "895994",
                "standard_system": "RxNorm",
                "item_type": "med",
                "local_name": "120 ACTUAT fluticasone propionate 0.044 MG/ACTUAT Metered Dose Inhaler",
            },
            {
                "local_code": "MED-000007",
                "standard_code": "895999",
                "standard_system": "RxNorm",
                "item_type": "med",
                "local_name": "120 ACTUAT fluticasone propionate 0.11 MG/ACTUAT Metered Dose Inhaler",
            },
            {
                "local_code": "MED-000008",
                "standard_code": "1998774",
                "standard_system": "RxNorm",
                "item_type": "med",
                "local_name": "Breath-Actuated 120 ACTUAT beclomethasone dipropionate 0.04 MG/ACTUAT Metered Dose Inhaler [Qvar]",
            },
            {
                "local_code": "MED-000009",
                "standard_code": "745752",
                "standard_system": "RxNorm",
                "item_type": "med",
                "local_name": "NDA021457 200 ACTUAT albuterol 0.09 MG/ACTUAT Metered Dose Inhaler [ProAir]",
            },
            {
                "local_code": "MED-000010",
                "standard_code": "859088",
                "standard_system": "RxNorm",
                "item_type": "med",
                "local_name": "NDA020983 200 ACTUAT albuterol 0.09 MG/ACTUAT Metered Dose Inhaler [Ventolin]",
            },
            {
                "local_code": "MED-000011",
                "standard_code": "895996",
                "standard_system": "RxNorm",
                "item_type": "med",
                "local_name": "120 ACTUAT fluticasone propionate 0.044 MG/ACTUAT Metered Dose Inhaler [Flovent]",
            },
            {
                "local_code": "MED-000012",
                "standard_code": "896001",
                "standard_system": "RxNorm",
                "item_type": "med",
                "local_name": "120 ACTUAT fluticasone propionate 0.11 MG/ACTUAT Metered Dose Inhaler [Flovent]",
            },
        ]
    )


def _make_l2_tables() -> dict[str, pd.DataFrame]:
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
            "lab_result_id": ["L1", "L2", "L3", "L4", "L5"],
            "patient_id": ["P1", "P1", "P1", "P1", "P1"],
            "encounter_id": ["E1", "E1", "E1", "E1", "E1"],
            "lab_code": ["LAB-000001", "LAB-000002", "LAB-000003", "LAB-000004", "LAB-000005"],
            "lab_name": [
                "Glucose [Mass/volume] in Blood",
                "Glucose [Mass/volume] in Serum or Plasma",
                "Glomerular filtration rate/1.73 sq M.predicted [Volume Rate/Area] in Serum or Plasma by Creatinine-based formula (MDRD)",
                "Platelet [Entitic mean volume] in Blood by Automated count",
                "Erythrocyte [DistWidth] in Blood by Automated count",
            ],
            "result_date": ["2024-03-15"] * 5,
            "result_time": ["10:30:00", "10:35:00", "10:40:00", "10:45:00", "10:50:00"],
        }
    )
    med_order = pd.DataFrame(
        {
            "med_order_id": ["MO1", "MO2", "MO3", "MO4", "MO5", "MO6", "MO7", "MO8", "MO9", "MO10", "MO11", "MO12"],
            "patient_id": ["P1"] * 12,
            "encounter_id": ["E1"] * 12,
            "med_code": [
                "MED-000001",
                "MED-000002",
                "MED-000003",
                "MED-000004",
                "MED-000005",
                "MED-000006",
                "MED-000007",
                "MED-000008",
                "MED-000009",
                "MED-000010",
                "MED-000011",
                "MED-000012",
            ],
            "medication": [
                "albuterol 0.21 MG/ML Inhalation Solution",
                "albuterol 90 MCG/ACTUAT Inhalation Aerosol",
                "furosemide 40 MG Oral Tablet",
                "10 ML furosemide 10 MG/ML Injection",
                "Hydrochlorothiazide 25 MG Oral Tablet",
                "120 ACTUAT fluticasone propionate 0.044 MG/ACTUAT Metered Dose Inhaler",
                "120 ACTUAT fluticasone propionate 0.11 MG/ACTUAT Metered Dose Inhaler",
                "Breath-Actuated 120 ACTUAT beclomethasone dipropionate 0.04 MG/ACTUAT Metered Dose Inhaler [Qvar]",
                "NDA021457 200 ACTUAT albuterol 0.09 MG/ACTUAT Metered Dose Inhaler [ProAir]",
                "NDA020983 200 ACTUAT albuterol 0.09 MG/ACTUAT Metered Dose Inhaler [Ventolin]",
                "120 ACTUAT fluticasone propionate 0.044 MG/ACTUAT Metered Dose Inhaler [Flovent]",
                "120 ACTUAT fluticasone propionate 0.11 MG/ACTUAT Metered Dose Inhaler [Flovent]",
            ],
            "generic_name": [
                "albuterol",
                "albuterol",
                "furosemide",
                "furosemide",
                "hydrochlorothiazide",
                "fluticasone",
                "fluticasone",
                "beclomethasone",
                "albuterol",
                "albuterol",
                "fluticasone",
                "fluticasone",
            ],
        }
    )
    med_admin = pd.DataFrame(
        {
            "med_admin_id": ["MA1", "MA2", "MA3", "MA4", "MA5", "MA6", "MA7", "MA8", "MA9", "MA10", "MA11", "MA12"],
            "patient_id": ["P1"] * 12,
            "encounter_id": ["E1"] * 12,
            "med_code": med_order["med_code"].tolist(),
            "medication": med_order["medication"].tolist(),
            "admin_date": ["2024-03-15"] * 12,
            "admin_time": ["11:00:00"] * 12,
            "linked_order_id": med_order["med_order_id"].tolist(),
        }
    )
    return {
        "canonical_patient": patient,
        "canonical_encounter": encounter,
        "canonical_lab_result": lab_result,
        "canonical_med_order": med_order,
        "canonical_med_admin": med_admin,
    }


def _apply_l3(seed: int = SEED) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    source_term_rows = init_source_term_rows()
    perturbed, prov = apply_layer(
        _make_l2_tables(),
        layer_id="L3",
        recipe=_recipe(),
        rng=_rng(seed),
        schema={},
        scenario_id=SCENARIO,
        seed=seed,
        term_map_df=_make_term_map(),
        source_term_rows=source_term_rows,
    )
    return perturbed, prov, source_term_map_to_dataframe(source_term_rows)


def test_l3_is_deterministic_with_fixed_seed() -> None:
    first_tables, first_prov, first_terms = _apply_l3()
    second_tables, second_prov, second_terms = _apply_l3()

    for table_name in first_tables:
        pd.testing.assert_frame_equal(first_tables[table_name], second_tables[table_name])
    pd.testing.assert_frame_equal(first_prov, second_prov)
    pd.testing.assert_frame_equal(first_terms, second_terms)


def test_l3_preserves_row_counts_and_column_sets() -> None:
    original = _make_l2_tables()
    perturbed, _, _ = _apply_l3()

    for table_name, original_df in original.items():
        assert len(perturbed[table_name]) == len(original_df)
        assert list(perturbed[table_name].columns) == list(original_df.columns)


def test_l3_emits_unique_code_substitutions() -> None:
    _, _, source_term_map = _apply_l3()

    code_rows = source_term_map[source_term_map["source_value_type"] == "code"]
    duplicates = code_rows.duplicated(subset=["source_table", "source_field", "source_value"], keep=False)
    assert not duplicates.any()


def test_l3_preserves_specimen_cues_for_protected_labs() -> None:
    perturbed, _, source_term_map = _apply_l3()

    lab = perturbed["canonical_lab_result"].set_index("lab_result_id")
    assert "wb" in lab.at["L1", "lab_name"].lower() or "blood" in lab.at["L1", "lab_name"].lower()
    assert "serum" in lab.at["L2", "lab_name"].lower() or "plasma" in lab.at["L2", "lab_name"].lower()
    assert lab.at["L1", "lab_name"] != lab.at["L2", "lab_name"]
    assert lab.at["L3", "lab_name"] == "eGFR MDRD"
    assert "creatinine" not in lab.at["L3", "lab_name"].lower()

    protected = source_term_map[
        (source_term_map["source_table"] == "lab_result")
        & (source_term_map["source_field"] == "lab_name")
        & (source_term_map["canonical_local_code"].isin(["LAB-000001", "LAB-000002"]))
    ]
    assert len(protected) == 2
    assert protected["source_value"].nunique() == 2


def test_l3_curated_hematology_aliases_preserve_lab_semantics() -> None:
    perturbed, _, source_term_map = _apply_l3()

    lab = perturbed["canonical_lab_result"].set_index("lab_result_id")
    assert lab.at["L4", "lab_name"] == "MPV, whole blood"
    assert lab.at["L5", "lab_name"] == "RDW, whole blood"

    curated = source_term_map[
        (source_term_map["source_table"] == "lab_result")
        & (source_term_map["source_field"] == "lab_name")
        & (source_term_map["canonical_local_code"].isin(["LAB-000004", "LAB-000005"]))
    ].set_index("canonical_local_code")
    assert curated.at["LAB-000004", "source_value"] == "MPV, whole blood"
    assert curated.at["LAB-000005", "source_value"] == "RDW, whole blood"


def test_l3_keeps_med_code_and_medication_aliases_consistent_across_tables() -> None:
    perturbed, _, source_term_map = _apply_l3()

    med_order = perturbed["canonical_med_order"].set_index("med_order_id")
    med_admin = perturbed["canonical_med_admin"].set_index("linked_order_id")
    for order_id in med_order.index:
        assert med_order.at[order_id, "med_code"] == med_admin.at[order_id, "med_code"]
        assert med_order.at[order_id, "medication"] == med_admin.at[order_id, "medication"]

    med_code_rows = source_term_map[source_term_map["source_field"] == "med_code"]
    med_name_rows = source_term_map[source_term_map["source_field"] == "medication"]
    assert med_code_rows.groupby("canonical_local_code")["source_value"].nunique().eq(1).all()
    assert med_name_rows.groupby("canonical_local_code")["source_value"].nunique().eq(1).all()


def test_l3_preserves_product_detail_for_multi_product_meds() -> None:
    perturbed, _, _ = _apply_l3()
    med_order = perturbed["canonical_med_order"].set_index("med_order_id")

    albuterol_aliases = {
        med_order.at["MO1", "medication"],
        med_order.at["MO2", "medication"],
    }
    furosemide_aliases = {
        med_order.at["MO3", "medication"],
        med_order.at["MO4", "medication"],
    }
    fluticasone_aliases = {
        med_order.at["MO6", "medication"],
        med_order.at["MO7", "medication"],
    }
    assert len(albuterol_aliases) == 2
    assert len(furosemide_aliases) == 2
    assert len(fluticasone_aliases) == 2
    assert all("albuterol" in value.lower() for value in albuterol_aliases)
    assert any("inj" in value.lower() for value in furosemide_aliases)
    assert any("tab" in value.lower() for value in furosemide_aliases)


def test_l3_uses_curated_brand_shorthand_for_inhaler_products() -> None:
    perturbed, _, source_term_map = _apply_l3()
    med_order = perturbed["canonical_med_order"].set_index("med_order_id")

    assert med_order.at["MO8", "medication"] == "Qvar 40 mcg inhaler"
    assert med_order.at["MO9", "medication"] == "ProAir HFA 90 mcg inhaler"
    assert med_order.at["MO10", "medication"] == "Ventolin HFA 90 mcg inhaler"
    assert med_order.at["MO11", "medication"] == "Flovent 44 mcg inhaler"
    assert med_order.at["MO12", "medication"] == "Flovent 110 mcg inhaler"

    inhaler_rows = source_term_map[
        (source_term_map["source_field"] == "medication")
        & (source_term_map["canonical_local_code"].isin(["MED-000008", "MED-000009", "MED-000010", "MED-000011", "MED-000012"]))
    ]
    assert not inhaler_rows["source_value"].str.contains("nda0", case=False, regex=False).any()
    assert not inhaler_rows["source_value"].str.contains("actuat", case=False, regex=False).any()


def test_l3_generic_name_aliases_stay_ingredient_like() -> None:
    perturbed, _, source_term_map = _apply_l3()

    med_order = perturbed["canonical_med_order"].set_index("med_order_id")
    assert med_order.at["MO5", "generic_name"] == "HCTZ"
    assert med_order.at["MO1", "generic_name"] == "Albuterol"
    assert med_order.at["MO3", "generic_name"] == "Furosemide"
    assert med_order.at["MO6", "generic_name"] == "Fluticasone"
    assert all(
        token not in med_order.at["MO5", "generic_name"].lower()
        for token in ["tab", "inj", "inhaler"]
    )

    generic_rows = source_term_map[source_term_map["source_field"] == "generic_name"]
    assert set(generic_rows["relationship_type"]) == {"ingredient_alias"}
    generic_rows = generic_rows.set_index("canonical_local_code")
    assert generic_rows.at["MED-000001", "accepted_alternate_codes"] == "435"
    assert generic_rows.at["MED-000005", "accepted_alternate_codes"] == "5487"
    assert generic_rows.at["MED-000011", "accepted_alternate_codes"] == "41126,50121"
    assert generic_rows.at["MED-000008", "accepted_alternate_codes"] == "1347,1348"


def test_l3_medication_name_rows_emit_brand_generic_product_alternates() -> None:
    _, _, source_term_map = _apply_l3()

    medication_rows = source_term_map[source_term_map["source_field"] == "medication"]
    assert set(medication_rows["relationship_type"]) == {"brand_generic"}
    medication_rows = medication_rows.drop_duplicates(
        subset=["canonical_local_code", "accepted_alternate_codes"]
    ).set_index("canonical_local_code")
    assert medication_rows.at["MED-000008", "accepted_alternate_codes"] == "1998773"
    assert medication_rows.at["MED-000009", "accepted_alternate_codes"] == "2123072"
    assert medication_rows.at["MED-000011", "accepted_alternate_codes"] == "895994"


def test_l3_provenance_rows_are_present_and_reversible() -> None:
    _, prov, source_term_map = _apply_l3()

    assert set(prov["operator_id"]) == {
        "lab_name_alias_substitution",
        "medication_name_drift",
        "generic_name_alias_substitution",
        "local_lab_code_substitution",
        "local_med_formulary_code_substitution",
    }
    assert prov["reversible"].all()
    assert prov["seed"].eq(SEED).all()
    assert {"lab_code", "lab_name", "med_code", "medication", "generic_name"} <= set(
        source_term_map["source_field"]
    )
