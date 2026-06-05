from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.eval.terminology.review import (
    CLASSIFICATION_ACCEPTABLE_ALTERNATE,
    CLASSIFICATION_LIKELY_WRONG,
    ReviewChannel,
    build_terminology_review,
)


def test_build_drug_terminology_review_classifies_acceptable_alternate_and_likely_wrong(
    tmp_path: Path,
) -> None:
    source_dir = tmp_path / "noisy" / "bench" / "L1+L2+L3"
    source_dir.mkdir(parents=True)
    source_path = source_dir / "L1+L2+L3_med_order.csv"
    pd.DataFrame(
        [
            {
                "med_order_id": "MEDO-1",
                "generic_name": "HCTZ",
                "medication": "HCTZ 25 mg tab",
                "med_code": "FORM-001",
            },
            {
                "med_order_id": "MEDO-2",
                "generic_name": "Albuterol",
                "medication": "Ventolin HFA 90 mcg inhaler",
                "med_code": "FORM-002",
            },
        ]
    ).to_csv(source_path, index=False)

    pd.DataFrame(
        [
            {
                "source_table": "med_order",
                "source_field": "generic_name",
                "source_value_type": "name",
                "source_value": "HCTZ",
                "canonical_display_name": "Hydrochlorothiazide 25 MG Oral Tablet",
                "standard_code": "310798",
                "classification_hint": "",
                "accepted_alternate_codes": "5487",
                "relationship_type": "ingredient_alias",
            },
            {
                "source_table": "med_order",
                "source_field": "medication",
                "source_value_type": "name",
                "source_value": "Ventolin HFA 90 mcg inhaler",
                "canonical_display_name": "NDA020983 200 ACTUAT albuterol 0.09 MG/ACTUAT Metered Dose Inhaler [Ventolin]",
                "standard_code": "859088",
                "classification_hint": "",
                "accepted_alternate_codes": "",
                "relationship_type": "brand_generic",
            },
        ]
    ).to_csv(source_dir / "source_term_map.csv", index=False)

    canonical_df = pd.DataFrame(
        [
            {"med_order_id": "MEDO-1", "drug_exposure_id": "1", "drug_code": "MED-000001"},
            {"med_order_id": "MEDO-2", "drug_exposure_id": "2", "drug_code": "MED-000002"},
        ]
    )
    agent_df = pd.DataFrame(
        [
            {"drug_exposure_id": "1", "drug_source_value": "5487"},
            {"drug_exposure_id": "2", "drug_source_value": "435"},
        ]
    )
    spec_path = tmp_path / "drug_exposure_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "concept_entries": [
                    {
                        "concept_name": "Hydrochlorothiazide",
                        "concept_code": "5487",
                    },
                    {
                        "concept_name": "albuterol",
                        "concept_code": "435",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    result = build_terminology_review(
        agent_df=agent_df,
        canonical_source_df=canonical_df,
        source_file=source_path,
        benchmark_run_id="bench",
        spec_file=spec_path,
        pk_field="drug_exposure_id",
        source_id_field="med_order_id",
        source_table="med_order",
        chosen_code_field="drug_source_value",
        item_type="med",
        review_channels=[
            ReviewChannel(
                source_field="generic_name",
                source_value_type="name",
                relationship_types=("ingredient_alias",),
                match_policy="any_matching_truth",
            ),
            ReviewChannel(
                source_field="medication",
                source_value_type="name",
                relationship_types=("brand_generic",),
                match_policy="row_specific",
            ),
        ],
    )

    review = result["review"]
    diffs = result["diffs"]

    assert review["reviewed_source_labels"] == 2
    assert review["exact_source_labels"] == 0
    assert review["mismatched_source_labels"] == 2
    assert review["classification_counts"][CLASSIFICATION_ACCEPTABLE_ALTERNATE] == 1
    assert review["classification_counts"][CLASSIFICATION_LIKELY_WRONG] == 1

    hctz_row = diffs.loc[diffs["source_label"] == "HCTZ"].iloc[0]
    ventolin_row = diffs.loc[diffs["source_label"] == "Ventolin HFA 90 mcg inhaler"].iloc[0]
    assert hctz_row["classification"] == CLASSIFICATION_ACCEPTABLE_ALTERNATE
    assert ventolin_row["classification"] == CLASSIFICATION_LIKELY_WRONG


def test_build_drug_terminology_review_accepts_brand_generic_product_counterpart(
    tmp_path: Path,
) -> None:
    source_dir = tmp_path / "noisy" / "bench" / "L1+L2+L3"
    source_dir.mkdir(parents=True)
    source_path = source_dir / "L1+L2+L3_med_order.csv"
    pd.DataFrame(
        [
            {
                "med_order_id": "MEDO-1",
                "medication": "Ventolin HFA 90 mcg inhaler",
            }
        ]
    ).to_csv(source_path, index=False)

    pd.DataFrame(
        [
            {
                "source_table": "med_order",
                "source_field": "medication",
                "source_value_type": "name",
                "source_value": "Ventolin HFA 90 mcg inhaler",
                "canonical_display_name": "NDA020983 200 ACTUAT albuterol 0.09 MG/ACTUAT Metered Dose Inhaler [Ventolin]",
                "standard_code": "859088",
                "classification_hint": "",
                "accepted_alternate_codes": "2123076",
                "relationship_type": "brand_generic",
            },
        ]
    ).to_csv(source_dir / "source_term_map.csv", index=False)

    canonical_df = pd.DataFrame(
        [
            {"med_order_id": "MEDO-1", "drug_exposure_id": "1", "drug_code": "MED-000001"},
        ]
    )
    agent_df = pd.DataFrame(
        [
            {"drug_exposure_id": "1", "drug_source_value": "2123076"},
        ]
    )
    spec_path = tmp_path / "drug_exposure_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "concept_entries": [
                    {
                        "concept_name": "NDA020983 200 ACTUAT albuterol 0.09 MG/ACTUAT Metered Dose Inhaler",
                        "concept_code": "2123076",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    result = build_terminology_review(
        agent_df=agent_df,
        canonical_source_df=canonical_df,
        source_file=source_path,
        benchmark_run_id="bench",
        spec_file=spec_path,
        pk_field="drug_exposure_id",
        source_id_field="med_order_id",
        source_table="med_order",
        chosen_code_field="drug_source_value",
        item_type="med",
        review_channels=[
            ReviewChannel(
                source_field="medication",
                source_value_type="name",
                relationship_types=("brand_generic",),
                match_policy="row_specific",
            ),
        ],
    )

    review = result["review"]
    diffs = result["diffs"]

    assert review["reviewed_source_labels"] == 1
    assert review["exact_source_labels"] == 0
    assert review["classification_counts"][CLASSIFICATION_ACCEPTABLE_ALTERNATE] == 1
    assert diffs.loc[0, "classification"] == CLASSIFICATION_ACCEPTABLE_ALTERNATE


def test_build_drug_terminology_review_covers_pre_l2_drug_name_and_code_channels(
    tmp_path: Path,
) -> None:
    source_dir = tmp_path / "noisy" / "bench" / "L1"
    source_dir.mkdir(parents=True)
    source_path = source_dir / "L1_med_order.csv"
    pd.DataFrame(
        [
            {
                "med_order_id": "MEDO-1",
                "drug_name": "Hydrochlorothiazide 25 MG Oral Tablet",
                "drug_code": "MED-000001",
            }
        ]
    ).to_csv(source_path, index=False)

    truth_dir = tmp_path / "ground_truth" / "bench"
    truth_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "item_type": "med",
                "local_code": "MED-000001",
                "local_name": "Hydrochlorothiazide 25 MG Oral Tablet",
                "standard_code": "310798",
                "classification_hint": "",
                "accepted_alternate_codes": "",
            }
        ]
    ).to_csv(truth_dir / "term_map.csv", index=False)

    canonical_df = pd.DataFrame(
        [
            {
                "med_order_id": "MEDO-1",
                "drug_exposure_id": "1",
                "drug_code": "MED-000001",
                "drug_name": "Hydrochlorothiazide 25 MG Oral Tablet",
            }
        ]
    )
    agent_df = pd.DataFrame([{"drug_exposure_id": "1", "drug_source_value": "310798"}])

    result = build_terminology_review(
        agent_df=agent_df,
        canonical_source_df=canonical_df,
        source_file=source_path,
        benchmark_run_id="bench",
        ground_truth_root=tmp_path / "ground_truth",
        pk_field="drug_exposure_id",
        source_id_field="med_order_id",
        source_table="med_order",
        chosen_code_field="drug_source_value",
        item_type="med",
        review_channels=[
            ReviewChannel(source_field="drug_name", source_value_type="name"),
            ReviewChannel(source_field="drug_code", source_value_type="code"),
        ],
    )

    review = result["review"]
    diffs = result["diffs"]

    assert review["reviewed_source_labels"] == 2
    assert review["exact_source_labels"] == 2
    assert review["mismatched_source_labels"] == 0
    assert diffs.empty


def test_build_drug_terminology_review_allows_any_matching_truth_for_generic_name(
    tmp_path: Path,
) -> None:
    source_dir = tmp_path / "noisy" / "bench" / "L1+L2+L3"
    source_dir.mkdir(parents=True)
    source_path = source_dir / "L1+L2+L3_med_order.csv"
    pd.DataFrame(
        [
            {"med_order_id": "MEDO-1", "generic_name": "Albuterol"},
            {"med_order_id": "MEDO-2", "generic_name": "Albuterol"},
        ]
    ).to_csv(source_path, index=False)

    pd.DataFrame(
        [
            {
                "source_table": "med_order",
                "source_field": "generic_name",
                "source_value_type": "name",
                "source_value": "Albuterol",
                "canonical_code_field": "drug_code",
                "canonical_local_code": "MED-000001",
                "canonical_display_name": "albuterol 5 MG/ML Inhalation Solution",
                "standard_code": "245314",
                "classification_hint": "",
                "accepted_alternate_codes": "",
                "relationship_type": "ingredient_alias",
            },
            {
                "source_table": "med_order",
                "source_field": "generic_name",
                "source_value_type": "name",
                "source_value": "Albuterol",
                "canonical_code_field": "drug_code",
                "canonical_local_code": "MED-000002",
                "canonical_display_name": "albuterol 0.09 MG/ACTUAT Metered Dose Inhaler [Ventolin]",
                "standard_code": "859088",
                "classification_hint": "",
                "accepted_alternate_codes": "",
                "relationship_type": "ingredient_alias",
            },
        ]
    ).to_csv(source_dir / "source_term_map.csv", index=False)

    canonical_df = pd.DataFrame(
        [
            {"med_order_id": "MEDO-1", "drug_exposure_id": "1", "drug_code": "MED-000001"},
            {"med_order_id": "MEDO-2", "drug_exposure_id": "2", "drug_code": "MED-000002"},
        ]
    )
    agent_df = pd.DataFrame(
        [
            {"drug_exposure_id": "1", "drug_source_value": "859088"},
            {"drug_exposure_id": "2", "drug_source_value": "859088"},
        ]
    )

    result = build_terminology_review(
        agent_df=agent_df,
        canonical_source_df=canonical_df,
        source_file=source_path,
        benchmark_run_id="bench",
        pk_field="drug_exposure_id",
        source_id_field="med_order_id",
        source_table="med_order",
        chosen_code_field="drug_source_value",
        item_type="med",
        review_channels=[
            ReviewChannel(
                source_field="generic_name",
                source_value_type="name",
                relationship_types=("ingredient_alias",),
                match_policy="any_matching_truth",
            )
        ],
    )

    review = result["review"]
    diffs = result["diffs"]

    assert review["reviewed_source_labels"] == 1
    assert review["exact_source_labels"] == 1
    assert review["mismatched_source_labels"] == 0
    assert diffs.empty
