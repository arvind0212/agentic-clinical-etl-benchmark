"""CLI: apply perturbation layers to canonical tables, producing noisy source extracts."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
import yaml

from src.perturb.builder import apply_layer, load_layer_recipes
from src.perturb.scenario_artifacts import (
    build_scenario_manifest,
    init_scenario_transform_rows,
    init_source_schema_rows,
    init_source_term_rows,
    scenario_attainability_map_to_dataframe,
    scenario_transform_map_to_dataframe,
    source_schema_map_to_dataframe,
    source_term_map_to_dataframe,
)
from src.perturb.temporal_operators import build_l5_manifest_summary
from src.perturb.value_operators import build_l4_scenario_attainability_rows
from src.utils.config import resolve_from_root

_CANONICAL_TABLES = [
    "canonical_patient",
    "canonical_encounter",
    "canonical_lab_result",
    "canonical_med_order",
    "canonical_med_admin",
]


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply perturbation layers to canonical CSVs, producing noisy datasets with provenance.",
    )
    parser.add_argument("--input", type=str, required=True, help="Path to canonical CSV directory.")
    parser.add_argument("--output", type=str, default="data/noisy", help="Base output directory.")
    parser.add_argument("--run-id", type=str, required=True, help="Run identifier.")
    parser.add_argument(
        "--layers",
        type=str,
        default="L1",
        help="Comma-separated layers to apply cumulatively (e.g. L1 or L1,L2).",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed.")
    parser.add_argument(
        "--ground-truth",
        type=str,
        default=None,
        help="Path to canonical ground-truth directory containing term_map.csv. Required for L3.",
    )
    parser.add_argument(
        "--term-map",
        type=str,
        default=None,
        help="Path to canonical term_map.csv. Overrides --ground-truth when both are provided.",
    )
    parser.add_argument(
        "--recipe",
        type=str,
        default="configs/perturbations/layer_recipes.yaml",
        help="Path to layer recipe config.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv or sys.argv[1:])

    input_dir = resolve_from_root(args.input)
    output_base = resolve_from_root(args.output)
    recipe_path = resolve_from_root(args.recipe)
    ground_truth_dir = resolve_from_root(args.ground_truth) if args.ground_truth else None
    term_map_path = resolve_from_root(args.term_map) if args.term_map else None

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    # Load canonical tables
    tables: dict[str, pd.DataFrame] = {}
    for name in _CANONICAL_TABLES:
        path = input_dir / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing canonical table: {path}")
        tables[name] = pd.read_csv(path)

    # Load schema and recipe
    schema_path = resolve_from_root("configs/generator/canonical_schema.yaml")
    with schema_path.open("r", encoding="utf-8") as f:
        schema = yaml.safe_load(f)

    layer_ids = [lid.strip() for lid in args.layers.split(",")]
    if any(not layer_id for layer_id in layer_ids):
        raise ValueError(f"Invalid --layers value: {args.layers!r}")
    if "L5" in layer_ids and layer_ids != ["L1", "L2", "L3", "L4", "L5"]:
        raise ValueError(
            "The initial L5 slice only supports cumulative --layers L1,L2,L3,L4,L5 "
            "because it operates on the emitted L4 field and artifact contract."
        )
    if "L4" in layer_ids and "L5" not in layer_ids and layer_ids != ["L1", "L2", "L3", "L4"]:
        raise ValueError(
            "The initial L4 slice only supports cumulative --layers L1,L2,L3,L4 "
            "because it operates on the emitted L3 field contract and terminology artifacts."
        )
    if "L3" in layer_ids and "L4" not in layer_ids and layer_ids != ["L1", "L2", "L3"]:
        raise ValueError(
            "The initial L3 slice only supports cumulative --layers L1,L2,L3 "
            "because it operates on the L2 field contract."
        )

    term_map_df: pd.DataFrame | None = None
    if "L3" in layer_ids:
        if term_map_path is None and ground_truth_dir is None:
            raise ValueError(
                "L3 requires canonical terminology input. Provide --ground-truth "
                "or --term-map so make_noisy_dataset can load term_map.csv."
            )
        resolved_term_map = term_map_path or (ground_truth_dir / "term_map.csv")
        if not resolved_term_map.exists():
            raise FileNotFoundError(f"term_map.csv not found: {resolved_term_map}")
        term_map_df = pd.read_csv(resolved_term_map)

    recipe = load_layer_recipes(recipe_path)
    rng = np.random.default_rng(args.seed)
    schema_rows = init_source_schema_rows(schema)
    source_term_rows = init_source_term_rows()
    scenario_transform_rows = init_scenario_transform_rows()

    # Apply layers cumulatively
    layer_tag = "+".join(layer_ids)
    scenario_id = f"{args.run_id}_{layer_tag}"

    current_tables = tables
    all_provenance: list[pd.DataFrame] = []
    l4_input_tables: dict[str, pd.DataFrame] | None = None
    l5_input_tables: dict[str, pd.DataFrame] | None = None
    table_null_sentinels: dict[str, str] = {}

    for layer_id in layer_ids:
        if layer_id == "L4":
            l4_input_tables = {name: df.copy() for name, df in current_tables.items()}
        if layer_id == "L5":
            l5_input_tables = {name: df.copy() for name, df in current_tables.items()}
        current_tables, prov_df = apply_layer(
            current_tables,
            layer_id=layer_id,
            recipe=recipe,
            rng=rng,
            schema=schema,
            scenario_id=scenario_id,
            seed=args.seed,
            schema_rows=schema_rows,
            term_map_df=term_map_df,
            source_term_rows=source_term_rows,
            scenario_transform_rows=scenario_transform_rows if layer_id in {"L4", "L5"} else None,
            table_null_sentinels=table_null_sentinels if layer_id == "L5" else None,
        )
        if layer_id == "L1":
            table_null_sentinels = _collect_table_null_sentinels(prov_df)
        all_provenance.append(prov_df)

    # Merge provenance across layers
    provenance = pd.concat(all_provenance, ignore_index=True) if all_provenance else pd.DataFrame()
    source_schema_map = source_schema_map_to_dataframe(schema_rows)
    source_term_map = source_term_map_to_dataframe(source_term_rows)
    scenario_transform_map = scenario_transform_map_to_dataframe(scenario_transform_rows)
    scenario_attainability_map = pd.DataFrame()
    extra_summary = None
    if "L4" in layer_ids:
        scenario_attainability_map = scenario_attainability_map_to_dataframe(
            build_l4_scenario_attainability_rows(
                before_tables=l4_input_tables or {},
                after_tables=current_tables,
                layer_config=recipe["layers"]["L4"],
                source_term_rows=source_term_rows,
                scenario_id=scenario_id,
            )
        )
        extra_summary = _build_l4_summary(
            provenance=provenance,
            scenario_transform_map=scenario_transform_map,
            scenario_attainability_map=scenario_attainability_map,
            l4_rule_ids=_collect_l4_rule_ids(recipe["layers"]["L4"]),
        )
    if "L5" in layer_ids:
        l5_summary = build_l5_manifest_summary(
            before_tables=l5_input_tables or {},
            after_tables=current_tables,
            layer_config=recipe["layers"]["L5"],
            scenario_transform_map=scenario_transform_map,
        )
        extra_summary = {**(extra_summary or {}), **l5_summary}
    if "L4" in layer_ids or "L5" in layer_ids:
        extra_summary = {
            **(extra_summary or {}),
            "scenario_transform_rule_rows": int(len(scenario_transform_map)),
        }
    manifest = build_scenario_manifest(
        run_id=args.run_id,
        scenario_id=scenario_id,
        layer_ids=layer_ids,
        recipe=recipe,
        tables=current_tables,
        canonical_input_tables=sorted(tables.keys()),
        seed=args.seed,
        notes=(
            "Standalone noisy dataset emitted via make_noisy_dataset. "
            "Benchmark-oriented make_source_extracts and data/source layout are deferred."
        ),
        term_map_rows=len(source_term_map) if "L3" in layer_ids else None,
        extra_summary=extra_summary,
    )

    # Write output
    out_dir = output_base / args.run_id / layer_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    for table_name, df in current_tables.items():
        suffix = table_name.removeprefix("canonical_")
        filename = f"{layer_tag}_{suffix}.csv"
        df.to_csv(out_dir / filename, index=False)

    prov_filename = f"provenance.{layer_tag}.csv"
    provenance.to_csv(out_dir / prov_filename, index=False)
    source_schema_map.to_csv(out_dir / "source_schema_map.csv", index=False)
    if "L3" in layer_ids:
        source_term_map.to_csv(out_dir / "source_term_map.csv", index=False)
    if "L4" in layer_ids or "L5" in layer_ids:
        scenario_transform_map.to_csv(out_dir / "transform_map.scenario.csv", index=False)
    if "L4" in layer_ids:
        scenario_attainability_map.to_csv(out_dir / "attainable_mask.scenario.csv", index=False)
    with (out_dir / "scenario_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # Summary
    total_rows = sum(len(df) for df in current_tables.values())
    print(f"Noisy dataset written to {out_dir}")
    print(f"  Tables: {len(current_tables)} files, {total_rows} total rows")
    print(f"  Provenance: {len(provenance)} rows → {prov_filename}")
    print(f"  Source schema map: {len(source_schema_map)} rows → source_schema_map.csv")
    if "L3" in layer_ids:
        print(f"  Source term map: {len(source_term_map)} rows → source_term_map.csv")
    if "L4" in layer_ids:
        print(
            "  L4 summary: "
            f"{manifest['l4_eligible_lab_rows']} eligible labs, "
            f"{manifest['l4_scale_rows']} scale, "
            f"{manifest['l4_unit_alias_rows']} unit alias, "
            f"{manifest['l4_raw_numeric_rows']} raw plain, "
            f"{manifest['l4_raw_comparator_rows']} raw comparator, "
            f"{manifest['transform_map_rows']} L4 transform rules, "
            f"{manifest['l4_unattainable_rows']} explicit abstentions"
        )
    if "L5" in layer_ids:
        print(
            "  L5 summary: "
            f"{manifest['l5_measurement_rows']} measurement rows, "
            f"{manifest['l5_drug_exposure_rows']} drug rows, "
            f"{manifest['l5_secondary_offset_rows']} offset, "
            f"{manifest['l5_secondary_time_redaction_rows']} time-redacted, "
            f"{manifest['scenario_transform_rule_rows']} total transform rules"
        )
    print(f"  Layers applied: {layer_tag}  |  Seed: {args.seed}")

    return 0


def _build_l4_summary(
    *,
    provenance: pd.DataFrame,
    scenario_transform_map: pd.DataFrame,
    scenario_attainability_map: pd.DataFrame,
    l4_rule_ids: set[str],
) -> dict[str, object]:
    l4_transform_map = _filter_transform_rows(scenario_transform_map, rule_ids=l4_rule_ids)
    unattainable = (
        scenario_attainability_map[~scenario_attainability_map["attainable"]]
        if not scenario_attainability_map.empty
        else pd.DataFrame(columns=["reason_code"])
    )
    return {
        "transform_map_rows": int(len(l4_transform_map)),
        "value_rule_ids": (
            sorted(l4_transform_map["rule_id"].astype(str).tolist())
            if not l4_transform_map.empty
            else []
        ),
        "attainability_rows": int(len(scenario_attainability_map)),
        "l4_attainable_rows": (
            int(scenario_attainability_map["attainable"].sum())
            if not scenario_attainability_map.empty
            else 0
        ),
        "l4_unattainable_rows": int(len(unattainable)),
        "l4_unattainable_reason_counts": (
            {
                str(reason): int(count)
                for reason, count in unattainable["reason_code"]
                .astype(str)
                .value_counts()
                .sort_index()
                .items()
            }
            if not unattainable.empty
            else {}
        ),
        "l4_eligible_lab_rows": _sum_cells(
            provenance,
            operator_ids={"lab_unit_alias_substitution", "lab_scale_drift"},
            source_field="unit",
        ),
        "l4_scale_rows": _sum_cells(
            provenance,
            operator_ids={"lab_scale_drift"},
            source_field="result_num",
        ),
        "l4_unit_alias_rows": _sum_cells(
            provenance,
            operator_ids={"lab_unit_alias_substitution"},
            source_field="unit",
        ),
        "l4_raw_numeric_rows": _sum_cells(
            provenance,
            operator_ids={"lab_numeric_plus_unit_raw_rendering"},
            source_field="result_value_raw",
        ),
        "l4_raw_comparator_rows": _sum_cells(
            provenance,
            operator_ids={"lab_censored_numeric_raw_rendering"},
            source_field="result_value_raw",
        ),
    }


def _sum_cells(
    provenance: pd.DataFrame,
    *,
    operator_ids: set[str],
    source_field: str,
) -> int:
    if provenance.empty:
        return 0
    mask = provenance["operator_id"].isin(operator_ids) & provenance["source_field"].eq(source_field)
    if not mask.any():
        return 0
    return int(provenance.loc[mask, "cells_affected"].sum())


def _collect_l4_rule_ids(layer_cfg: dict) -> set[str]:
    return {
        str(rule["rule_id"])
        for operator_cfg in layer_cfg.get("operators") or []
        for rule in operator_cfg.get("rules") or []
        if rule.get("rule_id")
    }


def _filter_transform_rows(
    scenario_transform_map: pd.DataFrame,
    *,
    rule_ids: set[str],
) -> pd.DataFrame:
    if scenario_transform_map.empty or not rule_ids:
        return pd.DataFrame(columns=scenario_transform_map.columns)
    return scenario_transform_map[scenario_transform_map["rule_id"].isin(rule_ids)].copy()


def _collect_table_null_sentinels(provenance: pd.DataFrame) -> dict[str, str]:
    if provenance.empty:
        return {}

    l1_null_rows = provenance[
        provenance["layer"].eq("L1") & provenance["operator_id"].eq("null_sentinel")
    ]
    if l1_null_rows.empty:
        return {}

    sentinels: dict[str, str] = {}
    for table_name, group in l1_null_rows.groupby("source_table", sort=True):
        table_sentinels = {
            str(json.loads(params_json)["sentinel"])
            for params_json in group["params_json"].astype(str)
            if json.loads(params_json).get("sentinel") is not None
        }
        if not table_sentinels:
            continue
        if len(table_sentinels) != 1:
            raise ValueError(
                "Expected one L1 null sentinel per table, "
                f"found {sorted(table_sentinels)} for {table_name}."
            )
        sentinels[str(table_name)] = next(iter(table_sentinels))
    return sentinels


if __name__ == "__main__":
    raise SystemExit(main())
