from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.agent.runner import _build_fk_surrogate_maps
from src.export.export_helpers import build_surrogate_map


def test_build_fk_surrogate_maps_uses_authoritative_benchmark_tables(tmp_path: Path) -> None:
    canonical_root = tmp_path / "canonical"
    benchmark_dir = canonical_root / "fixture-benchmark"
    benchmark_dir.mkdir(parents=True)

    pd.DataFrame(
        {
            "patient_id": ["PAT-000003", "PAT-000001", "PAT-000002"],
        }
    ).to_csv(benchmark_dir / "canonical_patient.csv", index=False)
    pd.DataFrame(
        {
            "encounter_id": ["ENC-000003", "ENC-000001", "ENC-000002"],
            "patient_id": ["PAT-000003", "PAT-000001", "PAT-000002"],
        }
    ).to_csv(benchmark_dir / "canonical_encounter.csv", index=False)

    source_df = pd.DataFrame(
        {
            "patient_id": ["PAT-000002", "PAT-000003"],
            "encounter_id": ["ENC-000002", "ENC-000003"],
        }
    )
    fk_config = [
        {
            "target_field": "person_id",
            "source_field": "patient_id",
            "surrogate_map_key": "patient_id",
        },
        {
            "target_field": "visit_occurrence_id",
            "source_field": "encounter_id",
            "surrogate_map_key": "encounter_id",
        },
    ]

    surrogate_maps = _build_fk_surrogate_maps(
        source_df,
        fk_config,
        benchmark_run_id="fixture-benchmark",
        canonical_root=canonical_root,
    )

    assert surrogate_maps["patient_id"] == build_surrogate_map(
        pd.Series(["PAT-000003", "PAT-000001", "PAT-000002"])
    )
    assert surrogate_maps["encounter_id"] == build_surrogate_map(
        pd.Series(["ENC-000003", "ENC-000001", "ENC-000002"])
    )


def test_build_fk_surrogate_maps_falls_back_to_source_slice_without_benchmark() -> None:
    source_df = pd.DataFrame(
        {
            "patient_id": ["PAT-000003", "PAT-000001"],
            "encounter_id": ["ENC-000003", "ENC-000001"],
        }
    )
    fk_config = [
        {
            "target_field": "person_id",
            "source_field": "patient_id",
            "surrogate_map_key": "patient_id",
        },
        {
            "target_field": "visit_occurrence_id",
            "source_field": "encounter_id",
            "surrogate_map_key": "encounter_id",
        },
    ]

    surrogate_maps = _build_fk_surrogate_maps(source_df, fk_config)

    assert surrogate_maps["patient_id"] == build_surrogate_map(source_df["patient_id"])
    assert surrogate_maps["encounter_id"] == build_surrogate_map(source_df["encounter_id"])
