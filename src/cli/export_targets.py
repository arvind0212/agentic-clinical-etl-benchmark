from __future__ import annotations

import argparse
import sys

import pandas as pd
import yaml

from src.export.omop_exporter import export_omop
from src.export.pcornet_exporter import export_pcornet
from src.utils.config import resolve_from_root


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export canonical tables to OMOP and PCORnet target CSVs.")
    parser.add_argument("--input", type=str, required=True, help="Path to canonical CSV directory (run-specific).")
    parser.add_argument(
        "--ground-truth",
        type=str,
        required=True,
        help="Path to ground-truth directory containing term_map.csv.",
    )
    parser.add_argument("--output", type=str, default="data/target", help="Base output directory.")
    parser.add_argument("--run-id", type=str, required=True, help="Run identifier.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv or sys.argv[1:])

    input_dir = resolve_from_root(args.input)
    gt_dir = resolve_from_root(args.ground_truth)
    output_base = resolve_from_root(args.output)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    # Load canonical tables
    tables: dict[str, pd.DataFrame] = {}
    for name in ["canonical_patient", "canonical_encounter", "canonical_lab_result", "canonical_med_order"]:
        path = input_dir / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing canonical table: {path}")
        tables[name] = pd.read_csv(path)

    # Med admin is optional (only needed for PCORnet)
    med_admin_path = input_dir / "canonical_med_admin.csv"
    if med_admin_path.exists():
        tables["canonical_med_admin"] = pd.read_csv(med_admin_path)

    # Load term_map for PCORnet standard code resolution
    term_map_path = gt_dir / "term_map.csv"
    if not term_map_path.exists():
        raise FileNotFoundError(f"Missing term_map: {term_map_path}")
    term_map = pd.read_csv(term_map_path)

    # Load target schema config
    config_path = resolve_from_root("configs/generator/target_schemas.yaml")
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    # Export OMOP
    omop_config = config.get("omop", {})
    omop_tables = export_omop(tables, omop_config)

    omop_dir = output_base / args.run_id / "omop"
    omop_dir.mkdir(parents=True, exist_ok=True)
    for name, df in omop_tables.items():
        df.to_csv(omop_dir / f"{name}.csv", index=False)

    # Export PCORnet
    pcornet_config = config.get("pcornet", {})
    pcornet_tables = export_pcornet(tables, term_map, pcornet_config)

    pcornet_dir = output_base / args.run_id / "pcornet"
    pcornet_dir.mkdir(parents=True, exist_ok=True)
    for name, df in pcornet_tables.items():
        df.to_csv(pcornet_dir / f"{name}.csv", index=False)

    print(f"OMOP tables written to {omop_dir} ({len(omop_tables)} files)")
    print(f"PCORnet tables written to {pcornet_dir} ({len(pcornet_tables)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
