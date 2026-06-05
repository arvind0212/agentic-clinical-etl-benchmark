from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.eval.registry import (
    judge_review_tables,
    registered_tables,
    resolve,
)
from src.eval.saved_run import score_saved_run


def _write_run_metadata(agent_output_dir: Path, benchmark_run_id: str, target_table: str) -> None:
    payload = {
        "architecture": "a",
        "run_id": "agent-run",
        "benchmark_run_id": benchmark_run_id,
        "target_table": target_table,
        "output_dir": str(agent_output_dir),
        "status": "ok",
    }
    (agent_output_dir / "run_metadata.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


def test_person_and_visit_specs_register_without_judge_review() -> None:
    tables = registered_tables()
    assert "person" in tables
    assert "visit_occurrence" in tables
    assert "person" not in judge_review_tables()
    assert "visit_occurrence" not in judge_review_tables()

    person_spec = resolve("person")
    assert person_spec.pk_field == "person_id"
    assert person_spec.canonical is None
    assert person_spec.fk_references == {}
    assert [b.id for b in person_spec.axis_builders] == [
        "integrity",
        "direct_concept_terminology",
    ]
    assert person_spec.judge_review is not None
    assert person_spec.judge_review.enabled is False

    visit_spec = resolve("visit_occurrence")
    assert visit_spec.pk_field == "visit_occurrence_id"
    assert visit_spec.canonical is None
    assert list(visit_spec.fk_references) == ["person_id"]
    assert [b.id for b in visit_spec.axis_builders] == [
        "integrity",
        "temporal",
        "direct_concept_terminology",
    ]
    assert visit_spec.fields_in_axis("temporal") == (
        "visit_start_date",
        "visit_start_datetime",
        "visit_end_date",
        "visit_end_datetime",
    )
    assert visit_spec.judge_review.enabled is False


def _person_row(**overrides) -> dict[str, str]:
    row = {
        "person_id": "1",
        "gender_concept_id": "8507",
        "year_of_birth": "1980",
        "month_of_birth": "5",
        "day_of_birth": "12",
        "birth_datetime": "1980-05-12T00:00:00Z",
        "race_concept_id": "8527",
        "ethnicity_concept_id": "38003564",
        "person_source_value": "PAT-000001",
        "gender_source_value": "M",
        "race_source_value": "white",
        "ethnicity_source_value": "non_hispanic",
    }
    row.update(overrides)
    return row


def _visit_row(**overrides) -> dict[str, str]:
    row = {
        "visit_occurrence_id": "1",
        "person_id": "1",
        "visit_concept_id": "9201",
        "visit_start_date": "2023-01-15",
        "visit_start_datetime": "2023-01-15T08:00:00Z",
        "visit_end_date": "2023-01-16",
        "visit_end_datetime": "2023-01-16T10:00:00Z",
        "visit_type_concept_id": "32817",
        "visit_source_value": "ENC-000001",
    }
    row.update(overrides)
    return row


def test_score_saved_run_person_integrity_only(tmp_path: Path) -> None:
    benchmark_run_id = "synthetic-run"
    target_dir = tmp_path / "data" / "target" / benchmark_run_id / "omop"
    agent_output_dir = tmp_path / "agent_output" / "run-1"
    target_dir.mkdir(parents=True)
    agent_output_dir.mkdir(parents=True)

    truth_df = pd.DataFrame([_person_row(), _person_row(person_id="2")])
    agent_df = pd.DataFrame(
        [_person_row(), _person_row(person_id="2", gender_concept_id="8532")]
    )
    truth_df.to_csv(target_dir / "person.csv", index=False)
    agent_df.to_csv(agent_output_dir / "person.csv", index=False)

    _write_run_metadata(agent_output_dir, benchmark_run_id, "person")

    result = score_saved_run(
        agent_output_dir,
        target_root=tmp_path / "data" / "target",
    )

    assert result["target_table"] == "person"
    axis_metrics_path = Path(result["artifact_paths"]["axis_metrics_path"])
    axis_metrics = json.loads(axis_metrics_path.read_text(encoding="utf-8"))
    assert set(axis_metrics.keys()) == {"pk_fk_axis", "person_terminology_axis"}
    integrity = axis_metrics["pk_fk_axis"]
    assert integrity["missing_pk_count"] == 0
    assert integrity["unexpected_pk_count"] == 0
    assert integrity["fk_invalid_counts"] == {}
    assert integrity["field_names"] == ["person_id"]
    assert integrity["eligible_comparisons"] == 2
    assert integrity["accepted_matches"] == 2

    terminology = axis_metrics["person_terminology_axis"]
    assert terminology["status"] == "supplemental_review_only"
    assert terminology["field_names"] == ["gender_concept_id"]
    assert terminology["eligible_comparisons"] == 2
    assert terminology["exact_matches"] == 1
    assert terminology["accepted_match_rate"] == 0.5

    metrics = result["metrics"]
    assert metrics["fields"]["gender_concept_id"]["status"] == "review_only"
    assert metrics["fields"]["gender_source_value"]["status"] == "scored"
    assert metrics["scored_field_count"] == 11
    assert metrics["eligible_comparisons"] == 22


def test_score_saved_run_visit_occurrence_integrity_and_temporal(tmp_path: Path) -> None:
    benchmark_run_id = "synthetic-run"
    target_dir = tmp_path / "data" / "target" / benchmark_run_id / "omop"
    agent_output_dir = tmp_path / "agent_output" / "run-1"
    target_dir.mkdir(parents=True)
    agent_output_dir.mkdir(parents=True)

    pd.DataFrame([_person_row()]).to_csv(target_dir / "person.csv", index=False)

    truth_df = pd.DataFrame(
        [
            _visit_row(),
            _visit_row(
                visit_occurrence_id="2",
                visit_start_date="2023-02-01",
                visit_start_datetime="2023-02-01T08:00:00Z",
                visit_end_date="2023-02-02",
                visit_end_datetime="2023-02-02T10:00:00Z",
            ),
        ]
    )
    agent_df = pd.DataFrame(
        [
            _visit_row(),
            _visit_row(
                visit_occurrence_id="2",
                visit_start_date="2023-02-01",
                visit_start_datetime="2023-02-01T08:00:00Z",
                visit_end_date="2023-02-03",
                visit_end_datetime="2023-02-03T10:00:00Z",
            ),
        ]
    )
    truth_df.to_csv(target_dir / "visit_occurrence.csv", index=False)
    agent_df.to_csv(agent_output_dir / "visit_occurrence.csv", index=False)

    _write_run_metadata(agent_output_dir, benchmark_run_id, "visit_occurrence")

    result = score_saved_run(
        agent_output_dir,
        target_root=tmp_path / "data" / "target",
    )

    assert result["target_table"] == "visit_occurrence"
    axis_metrics_path = Path(result["artifact_paths"]["axis_metrics_path"])
    axis_metrics = json.loads(axis_metrics_path.read_text(encoding="utf-8"))
    assert set(axis_metrics.keys()) == {
        "pk_fk_axis",
        "temporal_axis",
        "visit_terminology_axis",
    }

    integrity = axis_metrics["pk_fk_axis"]
    assert integrity["missing_pk_count"] == 0
    assert integrity["unexpected_pk_count"] == 0
    assert integrity["fk_invalid_counts"] == {"person_id": 0}
    assert set(integrity["field_names"]) == {"visit_occurrence_id", "person_id"}

    temporal = axis_metrics["temporal_axis"]
    assert set(temporal["field_names"]) == {
        "visit_start_date",
        "visit_start_datetime",
        "visit_end_date",
        "visit_end_datetime",
    }
    assert temporal["mismatches"] == 2
    assert temporal["accepted_matches"] == 6
    assert temporal["eligible_comparisons"] == 8
    assert "duplicate_pk_count" not in temporal

    terminology = axis_metrics["visit_terminology_axis"]
    assert terminology["status"] == "supplemental_review_only"
    assert terminology["field_names"] == ["visit_concept_id"]
    assert terminology["eligible_comparisons"] == 2
    assert terminology["exact_matches"] == 2
    assert terminology["accepted_match_rate"] == 1.0

    metrics = result["metrics"]
    assert metrics["fields"]["visit_concept_id"]["status"] == "review_only"
    assert metrics["fields"]["visit_source_value"]["status"] == "scored"
    assert metrics["scored_field_count"] == 8
    assert metrics["eligible_comparisons"] == 16
