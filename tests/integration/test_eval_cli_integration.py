from __future__ import annotations

import json
from pathlib import Path

import yaml

from src.eval.cli import main
from src.export.omop_exporter import export_omop
from src.fabricator.enrichment import enrich_dataset, load_enrichment_rules
from src.fabricator.synthea_converter import convert_synthea_csv_dir


def _load_target_config() -> dict:
    path = Path("configs/generator/target_schemas.yaml")
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def test_eval_cli_scores_saved_run_and_persists_benchmark_run_id(
    tmp_path: Path,
    synthea_fixture_dir: Path,
    canonical_schema: dict,
    capsys,
) -> None:
    dataset = convert_synthea_csv_dir(
        synthea_fixture_dir / "csv",
        schema=canonical_schema,
        strict=True,
    )
    rules = load_enrichment_rules(Path("configs/generator/enrichment_rules.yaml"))
    enriched = enrich_dataset(
        dataset.tables,
        dataset.code_maps,
        rules=rules,
        schema=canonical_schema,
        seed=42,
    )
    omop_tables = export_omop(enriched, _load_target_config()["omop"])

    benchmark_run_id = "cli-benchmark"
    target_root = tmp_path / "target"
    canonical_root = tmp_path / "canonical"
    truth_dir = target_root / benchmark_run_id / "omop"
    canonical_dir = canonical_root / benchmark_run_id
    truth_dir.mkdir(parents=True, exist_ok=True)
    canonical_dir.mkdir(parents=True, exist_ok=True)

    for name, df in omop_tables.items():
        df.to_csv(truth_dir / f"{name}.csv", index=False)
    enriched["canonical_med_order"].to_csv(canonical_dir / "canonical_med_order.csv", index=False)

    agent_output_dir = tmp_path / "agent_output" / "saved-drug-run"
    agent_output_dir.mkdir(parents=True, exist_ok=True)
    omop_tables["drug_exposure"].to_csv(agent_output_dir / "drug_exposure.csv", index=False)
    (agent_output_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "target_table": "drug_exposure",
                "output_dir": str(agent_output_dir),
                "run_id": "saved-drug-run",
                "status": "ok",
            }
        ),
        encoding="utf-8",
    )

    main(
        [
            "--agent-output-dir",
            str(agent_output_dir),
            "--benchmark-run-id",
            benchmark_run_id,
            "--target-root",
            str(target_root),
            "--canonical-root",
            str(canonical_root),
        ]
    )

    artifact_dir = agent_output_dir / "evaluation" / "drug_exposure"
    assert (artifact_dir / "metrics.json").exists()
    assert (artifact_dir / "field_diffs.csv").exists()
    assert (artifact_dir / "exceptions_applied.csv").exists()

    persisted_metadata = json.loads(
        (agent_output_dir / "run_metadata.json").read_text(encoding="utf-8")
    )
    assert persisted_metadata["benchmark_run_id"] == benchmark_run_id
    assert persisted_metadata["evaluation"]["drug_exposure"]["artifact_dir"] == str(artifact_dir)

    stdout = capsys.readouterr().out
    summary = json.loads(stdout)
    assert summary["target_table"] == "drug_exposure"
    assert summary["benchmark_run_id"] == benchmark_run_id
    assert summary["metrics"]["accepted_match_rate"] == 1.0
