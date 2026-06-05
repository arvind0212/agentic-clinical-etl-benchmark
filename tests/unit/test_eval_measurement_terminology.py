from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.eval.terminology.review import (
    CLASSIFICATION_AMBIGUOUS_ALIAS,
    CLASSIFICATION_LIKELY_WRONG,
    ReviewChannel,
    build_terminology_review,
    write_terminology_review,
)


def test_build_measurement_terminology_review_classifies_likely_wrong_and_ambiguous(
    tmp_path: Path,
) -> None:
    source_dir = tmp_path / "noisy" / "bench" / "L1+L2+L3"
    source_dir.mkdir(parents=True)
    source_path = source_dir / "L1+L2+L3_lab_result.csv"
    pd.DataFrame(
        [
            {"lab_result_id": "LABR-1", "lab_name": "CO2 total, WB"},
            {"lab_result_id": "LABR-2", "lab_name": "LDL-C"},
        ]
    ).to_csv(source_path, index=False)

    pd.DataFrame(
        [
            {
                "source_table": "lab_result",
                "source_field": "lab_name",
                "source_value_type": "name",
                "source_value": "CO2 total, WB",
                "standard_code": "20565-8",
                "canonical_display_name": "Carbon dioxide, total [Moles/volume] in Blood",
                "classification_hint": "",
                "accepted_alternate_codes": "",
            },
            {
                "source_table": "lab_result",
                "source_field": "lab_name",
                "source_value_type": "name",
                "source_value": "LDL-C",
                "standard_code": "18262-6",
                "canonical_display_name": "Cholesterol in LDL [Mass/volume] in Serum or Plasma by Direct assay",
                "classification_hint": "ambiguous_alias",
                "accepted_alternate_codes": "",
            },
        ]
    ).to_csv(source_dir / "source_term_map.csv", index=False)

    canonical_df = pd.DataFrame(
        [
            {"lab_result_id": "LABR-1", "measurement_id": "1"},
            {"lab_result_id": "LABR-2", "measurement_id": "2"},
        ]
    )
    agent_df = pd.DataFrame(
        [
            {"measurement_id": "1", "measurement_source_value": "2028-9"},
            {"measurement_id": "2", "measurement_source_value": "13457-7"},
        ]
    )
    spec_path = tmp_path / "measurement_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "concept_entries": [
                    {
                        "concept_name": "Carbon dioxide, total [Moles/volume] in Serum or Plasma",
                        "concept_code": "2028-9",
                    },
                    {
                        "concept_name": "Cholesterol in LDL [Mass/volume] in Serum or Plasma by calculation",
                        "concept_code": "13457-7",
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
        pk_field="measurement_id",
        source_id_field="lab_result_id",
        source_table="lab_result",
        chosen_code_field="measurement_source_value",
        item_type="lab",
        review_channels=[
            ReviewChannel(
                source_field="lab_name",
                source_value_type="name",
                relationship_types=(),
            )
        ],
    )

    review = result["review"]
    diffs = result["diffs"]

    assert review["reviewed_source_labels"] == 2
    assert review["exact_source_labels"] == 0
    assert review["mismatched_source_labels"] == 2
    assert review["classification_counts"][CLASSIFICATION_LIKELY_WRONG] == 1
    assert review["classification_counts"][CLASSIFICATION_AMBIGUOUS_ALIAS] == 1

    co2_row = diffs.loc[diffs["source_label"] == "CO2 total, WB"].iloc[0]
    ldl_row = diffs.loc[diffs["source_label"] == "LDL-C"].iloc[0]
    assert co2_row["classification"] == CLASSIFICATION_LIKELY_WRONG
    assert ldl_row["classification"] == CLASSIFICATION_AMBIGUOUS_ALIAS


def test_write_measurement_terminology_review_writes_expected_artifacts(tmp_path: Path) -> None:
    result = {
        "review": {
            "source_file": "source.csv",
            "truth_source": "truth.csv",
            "label_field": "lab_name",
            "reviewed_source_labels": 1,
            "exact_source_labels": 0,
            "mismatched_source_labels": 1,
            "affected_rows_total": 7,
            "classification_counts": {
                CLASSIFICATION_LIKELY_WRONG: 1,
                "acceptable_alternate": 0,
                CLASSIFICATION_AMBIGUOUS_ALIAS: 0,
            },
        },
        "diffs": pd.DataFrame(
            [
                {
                    "source_label": "CO2 total, WB",
                    "chosen_code": "2028-9",
                    "chosen_concept_name": "Carbon dioxide, total [Moles/volume] in Serum or Plasma",
                    "expected_code": "20565-8",
                    "expected_display_name": "Carbon dioxide, total [Moles/volume] in Blood",
                    "classification": CLASSIFICATION_LIKELY_WRONG,
                    "affected_rows": 7,
                    "note": "Specimen cue lost.",
                }
            ]
        ),
    }

    write_terminology_review(result, tmp_path)

    assert (tmp_path / "terminology_review.json").exists()
    assert (tmp_path / "terminology_diffs.csv").exists()
