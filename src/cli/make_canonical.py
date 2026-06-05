from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from src.fabricator.enrichment import enrich_dataset, load_enrichment_rules
from src.fabricator.synthea_converter import convert_synthea_csv_dir
from src.ground_truth.attainable_mask import build_attainable_mask
from src.ground_truth.schema_map import build_schema_map
from src.ground_truth.term_map import build_term_map
from src.ground_truth.transform_map import build_transform_map
from src.utils.config import resolve_from_root
from src.utils.referential_integrity import validate_referential_integrity
from src.utils.schema_validator import validate_dataset


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert + enrich Synthea CSVs into canonical tables.")
    parser.add_argument("--input", type=str, required=True, help="Path to Synthea CSV directory or run root.")
    parser.add_argument("--output", type=str, default="data/canonical", help="Base output directory.")
    parser.add_argument(
        "--enrichment-config",
        type=str,
        default="configs/generator/enrichment_rules.yaml",
        help="Path to enrichment_rules.yaml",
    )
    parser.add_argument("--run-id", type=str, default=None, help="Run identifier (defaults to timestamp).")
    parser.add_argument(
        "--ground-truth-output",
        type=str,
        default="data/ground_truth",
        help="Base output directory for ground-truth artifacts.",
    )
    parser.add_argument(
        "--no-ground-truth",
        action="store_true",
        help="Skip writing ground-truth artifacts.",
    )
    parser.add_argument("--no-validate", action="store_true", help="Skip schema and FK validation.")
    return parser.parse_args(argv)


def _resolve_csv_dir(input_path: Path) -> Path:
    if (input_path / "csv").exists():
        return input_path / "csv"
    return input_path


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv or sys.argv[1:])

    input_path = resolve_from_root(args.input)
    csv_dir = _resolve_csv_dir(input_path)
    if not csv_dir.exists():
        raise FileNotFoundError(f"Input CSV directory not found: {csv_dir}")

    run_id = args.run_id or datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    output_base = resolve_from_root(args.output)
    output_dir = output_base / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    schema_path = resolve_from_root("configs/generator/canonical_schema.yaml")
    with schema_path.open("r", encoding="utf-8") as handle:
        import yaml

        schema = yaml.safe_load(handle)

    rules = load_enrichment_rules(resolve_from_root(args.enrichment_config))

    ds = convert_synthea_csv_dir(csv_dir, schema=schema, strict=True)
    enriched = enrich_dataset(ds.tables, ds.code_maps, rules=rules, schema=schema)

    if not args.no_validate:
        schema_violations = validate_dataset(enriched, schema=schema)
        if schema_violations:
            raise ValueError(f"Schema validation failed with {len(schema_violations)} violations.")
        integrity_violations = validate_referential_integrity(enriched, schema=schema)
        if integrity_violations:
            raise ValueError(f"Referential integrity failed with {len(integrity_violations)} violations.")

    for table_name, df in enriched.items():
        filename = f"{table_name}.csv"
        df.to_csv(output_dir / filename, index=False)

    if not args.no_ground_truth:
        gt_base = resolve_from_root(args.ground_truth_output)
        gt_dir = gt_base / run_id
        gt_dir.mkdir(parents=True, exist_ok=True)

        term_map = build_term_map(enriched, ds.code_maps)
        schema_map = build_schema_map(schema)
        transform_map = build_transform_map()
        attainable_mask = build_attainable_mask(schema)

        term_map.to_csv(gt_dir / "term_map.csv", index=False)
        schema_map.to_csv(gt_dir / "schema_map.csv", index=False)
        transform_map.to_csv(gt_dir / "transform_map.csv", index=False)
        attainable_mask.to_csv(gt_dir / "attainable_mask.csv", index=False)

        provenance = _build_provenance(
            enrichment_config=resolve_from_root(args.enrichment_config),
            seed=rules.get("seed"),
        )
        provenance.to_csv(gt_dir / "provenance.transforms.csv", index=False)

    return 0


def _build_provenance(*, enrichment_config: Path, seed: int | None):
    import json

    import pandas as pd

    config_hash = _hash_file(enrichment_config)
    rows = [
        {
            "step": "convert_synthea_csv_dir",
            "parameters_json": json.dumps({}, sort_keys=True),
            "seed": seed,
        },
        {
            "step": "enrich_dataset",
            "parameters_json": json.dumps(
                {"enrichment_config": str(enrichment_config), "config_hash": config_hash},
                sort_keys=True,
            ),
            "seed": seed,
        },
        {
            "step": "generate_med_admins",
            "parameters_json": json.dumps({"max_admin_days": "from_config"}, sort_keys=True),
            "seed": seed,
        },
    ]
    return pd.DataFrame(rows)


def _hash_file(path: Path) -> str | None:
    import hashlib

    try:
        data = path.read_bytes()
    except OSError:
        return None
    return hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
