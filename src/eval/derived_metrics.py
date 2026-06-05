"""Compile saved ETL-agent runs into thesis-ready derived metrics."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.eval.cost import compute_cost, load_pricing

CELL_KEYS = [
    "benchmark_run_id",
    "target_table",
    "noise_layer",
    "architecture",
    "model_deployment",
]
PAIR_KEYS = ["benchmark_run_id", "target_table", "noise_layer", "model_deployment"]
LAYER_ORDER = {
    "L0": 0,
    "L1": 1,
    "L1+L2": 2,
    "L1+L2+L3": 3,
    "L1+L2+L3+L4": 4,
    "L1+L2+L3+L4+L5": 5,
}
LAYER_BY_COMPACT = {
    "l0": "L0",
    "l1": "L1",
    "l1l2": "L1+L2",
    "l1l2l3": "L1+L2+L3",
    "l1l2l3l4": "L1+L2+L3+L4",
    "l1l2l3l4l5": "L1+L2+L3+L4+L5",
}
FIELD_FAMILIES = {
    "terminology": {
        "measurement_concept_id",
        "measurement_source_concept_id",
        "measurement_source_value",
        "drug_concept_id",
        "drug_source_concept_id",
        "drug_source_value",
        "gender_concept_id",
        "visit_concept_id",
        "visit_source_concept_id",
    },
    "unit_or_value": {
        "value_as_number",
        "value_source_value",
        "unit_source_value",
        "unit_concept_id",
        "range_low",
        "range_high",
    },
    "time": {
        "measurement_date",
        "measurement_datetime",
        "drug_exposure_start_date",
        "drug_exposure_start_datetime",
        "drug_exposure_end_date",
        "drug_exposure_end_datetime",
        "visit_start_date",
        "visit_start_datetime",
        "visit_end_date",
        "visit_end_datetime",
    },
    "dose": {"quantity", "days_supply", "refills", "sig"},
    "route": {"route_source_value"},
    "identity": {
        "person_id",
        "visit_occurrence_id",
        "measurement_id",
        "drug_exposure_id",
        "care_site_id",
        "provider_id",
    },
}


def compile_derived_metrics(
    *,
    runs_root: str | Path,
    pricing_path: str | Path,
    output_root: str | Path,
    bootstrap_reps: int = 10_000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    runs_root = Path(runs_root)
    output_root = Path(output_root)
    pricing = load_pricing(pricing_path)

    run_records = discover_runs(runs_root, pricing)
    run_metrics = _rows_with_metrics(run_records)
    run_axes = _axis_rows(run_records)
    cost_rows = _cost_rows(run_records, pricing)

    tables = {
        "run_inventory": run_records,
        "accuracy_headline": _accuracy_headline(run_records),
        "per_axis": _per_axis(run_axes),
        "layer_marginal_drop": [],
        "robustness_ratio": [],
        "stability": _stability(run_records),
        "failure_taxonomy": _failure_taxonomy(run_records),
        "cost": cost_rows,
        "tool_use": _tool_use(run_records),
        "field_error_concentration": _field_error_concentration(run_records),
        "terminology_classification_mix": _terminology_classification_mix(run_records),
        "uncertainty_by_cell": _uncertainty_by_cell(
            run_metrics, cost_rows, bootstrap_reps=bootstrap_reps, seed=bootstrap_seed
        ),
        "pairwise_inference": _pairwise_inference(
            run_metrics, bootstrap_reps=bootstrap_reps, seed=bootstrap_seed
        ),
        "sensitivity_checks": [],
        "clinical_error_summary": [],
    }
    tables["layer_marginal_drop"] = _layer_marginal_drop(tables["accuracy_headline"])
    tables["robustness_ratio"] = _robustness_ratio(tables["accuracy_headline"])
    tables["sensitivity_checks"] = _sensitivity_checks(run_records, cost_rows)
    tables["clinical_error_summary"] = _clinical_error_summary(
        tables["field_error_concentration"]
    )

    metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(Path.cwd()),
        "runs_root": str(runs_root),
        "pricing_path": str(pricing_path),
        "pricing_effective_date": pricing.get("effective_date"),
        "bootstrap_reps": bootstrap_reps,
        "bootstrap_seed": bootstrap_seed,
        "run_count": len(run_records),
    }
    write_outputs(output_root, tables, metadata)
    return {"metadata": metadata, "tables": tables}


def discover_runs(runs_root: str | Path, pricing: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for metadata_path in sorted(Path(runs_root).rglob("run_metadata.json")):
        metadata = _load_json(metadata_path)
        agent_output_dir = metadata_path.parent
        target_table = _clean(metadata.get("target_table"))
        architecture = _normalize_architecture(metadata.get("architecture"), agent_output_dir)
        run_id = _clean(metadata.get("run_id")) or _infer_run_id(agent_output_dir, architecture)
        source_file = _clean(metadata.get("source_file"))
        noise_layer = _infer_noise_layer(source_file, run_id)
        model_deployment = _infer_model_deployment(metadata, run_id)
        benchmark_run_id = _clean(metadata.get("benchmark_run_id"))
        replicate = _infer_replicate(run_id, metadata_path)
        status = _clean(metadata.get("status")) or "unknown"
        source_rows = _int_or_none(metadata.get("source_rows"))
        if source_rows is None and source_file:
            source_rows = _count_csv_rows(Path(source_file))

        paths = _artifact_paths(agent_output_dir, target_table, metadata)
        parse_issues = []
        for field_name, value in (
            ("target_table", target_table),
            ("architecture", architecture),
            ("noise_layer", noise_layer),
            ("model_deployment", model_deployment),
            ("benchmark_run_id", benchmark_run_id),
        ):
            if not value:
                parse_issues.append(field_name)

        record = {
            "run_id": run_id,
            "architecture": architecture,
            "model_deployment": model_deployment,
            "target_table": target_table,
            "benchmark_run_id": benchmark_run_id,
            "noise_layer": noise_layer,
            "replicate": replicate,
            "status": status,
            "parse_status": "ok" if not parse_issues else "needs_review",
            "parse_issues": ";".join(parse_issues),
            "failure_type": _classify_failure(metadata),
            "failure_message": _clean(metadata.get("error")),
            "source_file": source_file,
            "source_rows": source_rows,
            "target_rows": _int_or_none(metadata.get("target_rows")),
            "agent_output_dir": str(agent_output_dir),
            "run_metadata_path": str(metadata_path),
            **paths,
            "has_metrics": Path(paths["metrics_path"]).exists(),
            "has_axis_metrics": Path(paths["axis_metrics_path"]).exists(),
            "has_field_diffs": Path(paths["field_diffs_path"]).exists(),
            "has_llm_usage": bool(metadata.get("llm_usage")),
            "has_command_trace": Path(paths["command_trace_path"]).exists(),
            "has_terminology_evidence": Path(paths["terminology_evidence_path"]).exists(),
            "_metadata": metadata,
        }
        records.append(record)
    return records


def write_outputs(
    output_root: str | Path,
    tables: dict[str, list[dict[str, Any]]],
    metadata: dict[str, Any],
) -> None:
    output_root = Path(output_root)
    tables_dir = output_root / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        _write_csv(tables_dir / f"{name}.csv", rows)
    summary = {"metadata": metadata, "tables": tables}
    (output_root / "derived_metrics_summary.json").write_text(
        json.dumps(_json_safe(summary), indent=2), encoding="utf-8"
    )


def _rows_with_metrics(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        metrics_path = Path(record["metrics_path"])
        if not metrics_path.exists():
            continue
        metrics = _load_json(metrics_path)
        rows.append(
            {
                **_cell_id(record),
                "replicate": record.get("replicate"),
                "run_id": record.get("run_id"),
                "status": record.get("status"),
                "exact_match_rate": _float_or_none(metrics.get("exact_match_rate")),
                "accepted_match_rate": _float_or_none(metrics.get("accepted_match_rate")),
                "row_count_expected": _int_or_none(metrics.get("row_count_expected")),
                "row_count_actual": _int_or_none(metrics.get("row_count_actual")),
                "missing_pk_count": _int_or_none(metrics.get("missing_pk_count")),
                "unexpected_pk_count": _int_or_none(metrics.get("unexpected_pk_count")),
                "duplicate_pk_count": _int_or_none(metrics.get("duplicate_pk_count")),
            }
        )
    return rows


def _accuracy_headline(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metric_rows = _rows_with_metrics(records)
    requested = Counter(_cell_tuple(record) for record in records)
    failed = Counter(_cell_tuple(record) for record in records if record.get("status") != "ok")
    grouped = _group_rows(metric_rows, CELL_KEYS)
    output = []
    for key, rows in sorted(grouped.items(), key=_sort_group_key):
        exact = [_float(row.get("exact_match_rate")) for row in rows]
        accepted = [_float(row.get("accepted_match_rate")) for row in rows]
        output.append(
            {
                **dict(zip(CELL_KEYS, key, strict=True)),
                "n_requested": requested[key],
                "n_success": len(rows),
                "n_failed": failed[key],
                "exact_mean": _mean(exact),
                "exact_median": _median(exact),
                "exact_iqr": _iqr(exact),
                "accepted_mean": _mean(accepted),
                "accepted_median": _median(accepted),
                "accepted_iqr": _iqr(accepted),
                "row_count_expected": _first_present(rows, "row_count_expected"),
                "row_count_actual_mean": _mean(
                    [_float(row.get("row_count_actual")) for row in rows]
                ),
                "missing_pk_mean": _mean([_float(row.get("missing_pk_count")) for row in rows]),
                "unexpected_pk_mean": _mean(
                    [_float(row.get("unexpected_pk_count")) for row in rows]
                ),
            }
        )
    return output


def _axis_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        axis_path = Path(record["axis_metrics_path"])
        if not axis_path.exists():
            continue
        axis_metrics = _load_json(axis_path)
        for axis, data in axis_metrics.items():
            if not isinstance(data, dict):
                continue
            rows.append(
                {
                    **_cell_id(record),
                    "replicate": record.get("replicate"),
                    "run_id": record.get("run_id"),
                    "axis": axis,
                    "axis_status": data.get("status"),
                    "exact_match_rate": _axis_rate(data, "exact"),
                    "accepted_match_rate": _axis_rate(data, "accepted"),
                    "eligible_comparisons": _int_or_none(data.get("eligible_comparisons")),
                    "eligible_rows": _int_or_none(data.get("eligible_rows")),
                    "mismatches": _int_or_none(data.get("mismatches")),
                    "n_unattainable": _int_or_none(data.get("unattainable_rows")),
                }
            )
    return rows


def _per_axis(axis_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for key, rows in sorted(
        _group_rows(axis_rows, [*CELL_KEYS, "axis"]).items(), key=_sort_group_key
    ):
        output.append(
            {
                **dict(zip([*CELL_KEYS, "axis"], key, strict=True)),
                "axis_status": _first_present(rows, "axis_status"),
                "exact_mean": _mean([_float(row.get("exact_match_rate")) for row in rows]),
                "accepted_mean": _mean([_float(row.get("accepted_match_rate")) for row in rows]),
                "n_evaluable": _sum_int(rows, "eligible_comparisons"),
                "n_unattainable": _sum_int(rows, "n_unattainable"),
                "n_success": len(rows),
            }
        )
    return output


def _layer_marginal_drop(headline_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    base_keys = ["benchmark_run_id", "target_table", "architecture", "model_deployment"]
    grouped = _group_rows(headline_rows, base_keys)
    output = []
    for key, rows in sorted(grouped.items(), key=_sort_group_key):
        by_layer = {row.get("noise_layer"): row for row in rows}
        ordered = [layer for layer in LAYER_ORDER if layer in by_layer]
        for left, right in zip(ordered, ordered[1:]):
            left_row, right_row = by_layer[left], by_layer[right]
            output.append(
                {
                    **dict(zip(base_keys, key, strict=True)),
                    "from_layer": left,
                    "to_layer": right,
                    "accepted_from": left_row.get("accepted_mean"),
                    "accepted_to": right_row.get("accepted_mean"),
                    "accepted_drop": _safe_sub(
                        left_row.get("accepted_mean"), right_row.get("accepted_mean")
                    ),
                    "exact_drop": _safe_sub(
                        left_row.get("exact_mean"), right_row.get("exact_mean")
                    ),
                }
            )
    return output


def _robustness_ratio(headline_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    base_keys = ["benchmark_run_id", "target_table", "architecture", "model_deployment"]
    output = []
    for key, rows in sorted(_group_rows(headline_rows, base_keys).items(), key=_sort_group_key):
        by_layer = {row.get("noise_layer"): row for row in rows}
        if "L1" not in by_layer:
            continue
        stress_layer = "L1+L2+L3+L4+L5" if "L1+L2+L3+L4+L5" in by_layer else None
        if stress_layer is None:
            known = sorted(by_layer, key=lambda layer: LAYER_ORDER.get(str(layer), -1))
            stress_layer = known[-1] if known else None
        if stress_layer is None or stress_layer == "L1":
            continue
        base = by_layer["L1"]
        stress = by_layer[stress_layer]
        output.append(
            {
                **dict(zip(base_keys, key, strict=True)),
                "baseline_layer": "L1",
                "stress_layer": stress_layer,
                "accepted_ratio": _safe_div(stress.get("accepted_mean"), base.get("accepted_mean")),
                "exact_ratio": _safe_div(stress.get("exact_mean"), base.get("exact_mean")),
                "absolute_drop": _safe_sub(base.get("accepted_mean"), stress.get("accepted_mean")),
            }
        )
    return output


def _stability(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metric_rows = _rows_with_metrics(records)
    hash_by_run = {record["run_id"]: _output_hash(record) for record in records}
    output = []
    for key, rows in sorted(_group_rows(metric_rows, CELL_KEYS).items(), key=_sort_group_key):
        accepted = [_float(row.get("accepted_match_rate")) for row in rows]
        exact = [_float(row.get("exact_match_rate")) for row in rows]
        hashes = [hash_by_run.get(row["run_id"]) for row in rows if hash_by_run.get(row["run_id"])]
        mode_count = Counter(hashes).most_common(1)[0][1] if hashes else 0
        output.append(
            {
                **dict(zip(CELL_KEYS, key, strict=True)),
                "accepted_std": _std(accepted),
                "accepted_min": _min(accepted),
                "accepted_max": _max(accepted),
                "accepted_range": _safe_sub(_max(accepted), _min(accepted)),
                "exact_std": _std(exact),
                "determinism_rate": _safe_div(mode_count, len(hashes)) if hashes else "",
                "output_hash_mode_share": _safe_div(mode_count, len(hashes)) if hashes else "",
                "n_hashed_outputs": len(hashes),
            }
        )
    return output


def _failure_taxonomy(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    grouped = _group_rows(records, [*CELL_KEYS, "failure_type"])
    requested = Counter(_cell_tuple(record) for record in records)
    for key, rows in sorted(grouped.items(), key=_sort_group_key):
        if key[-1] in {"", "none"}:
            continue
        cell_key = key[: len(CELL_KEYS)]
        output.append(
            {
                **dict(zip([*CELL_KEYS, "failure_type"], key, strict=True)),
                "failure_count": len(rows),
                "failure_rate": _safe_div(len(rows), requested[cell_key]),
                "example_run_id": rows[0].get("run_id"),
                "example_message": rows[0].get("failure_message"),
            }
        )
    return output


def _cost_rows(records: list[dict[str, Any]], pricing: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        usage = record.get("_metadata", {}).get("llm_usage")
        cost = compute_cost(usage, pricing)
        metrics = _load_json(Path(record["metrics_path"])) if Path(record["metrics_path"]).exists() else {}
        source_rows = _int_or_none(record.get("source_rows"))
        accepted = _float_or_none(metrics.get("accepted_match_rate"))
        total_usd = _float_or_none(cost.get("total_usd"))
        total_tokens = _int_or_none(cost.get("input_tokens"))
        if total_tokens is not None:
            total_tokens += _int_or_none(cost.get("output_tokens")) or 0
        rows.append(
            {
                **_cell_id(record),
                "replicate": record.get("replicate"),
                "run_id": record.get("run_id"),
                "status": record.get("status"),
                "cost_status": cost.get("cost_status"),
                "currency": cost.get("currency"),
                "input_tokens": cost.get("input_tokens"),
                "cached_input_tokens": cost.get("cached_input_tokens"),
                "uncached_input_tokens": cost.get("uncached_input_tokens"),
                "output_tokens": cost.get("output_tokens"),
                "total_tokens": total_tokens,
                "uncached_input_usd": cost.get("uncached_input_usd"),
                "cached_input_usd": cost.get("cached_input_usd"),
                "output_usd": cost.get("output_usd"),
                "total_usd": total_usd,
                "source_rows": source_rows,
                "tokens_per_source_row": _safe_div(total_tokens, source_rows),
                "usd_per_source_row": _safe_div(total_usd, source_rows),
                "usd_per_1k_source_rows": (
                    _safe_div(total_usd, source_rows) * 1000
                    if _safe_div(total_usd, source_rows) != ""
                    else ""
                ),
                "usd_per_successful_run": total_usd if record.get("status") == "ok" else "",
                "accepted_match_rate": accepted,
                "usd_per_accepted_point": _safe_div(total_usd, accepted),
            }
        )
    return rows


def _tool_use(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        terminology = _count_terminology_tools(Path(record["terminology_evidence_path"]))
        commands = _count_command_trace(Path(record["command_trace_path"]))
        source_rows = _int_or_none(record.get("source_rows"))
        total_calls = terminology["tool_calls_total"] + commands["sandbox_command_count"]
        rows.append(
            {
                **_cell_id(record),
                "replicate": record.get("replicate"),
                "run_id": record.get("run_id"),
                "tool_calls_per_source_row": _safe_div(total_calls, source_rows),
                **terminology,
                **commands,
                "tool_calls_total": total_calls,
                "max_tool_calls_hit": "max_tool_calls" in str(record.get("failure_message", "")),
            }
        )
    return rows


def _field_error_concentration(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped_counts: dict[tuple[Any, ...], Counter[str]] = defaultdict(Counter)
    for record in records:
        path = Path(record["field_diffs_path"])
        if not path.exists():
            continue
        cell = _cell_tuple(record)
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("outcome") == "mismatch":
                    grouped_counts[cell][row.get("field") or ""] += 1

    output = []
    for cell, counts in sorted(grouped_counts.items(), key=_sort_group_key):
        total = sum(counts.values())
        cumulative = 0
        for rank, (field, count) in enumerate(counts.most_common(), start=1):
            cumulative += count
            output.append(
                {
                    **dict(zip(CELL_KEYS, cell, strict=True)),
                    "field_name": field,
                    "clinical_error_family": _clinical_family(field),
                    "diff_count": count,
                    "diff_share": _safe_div(count, total),
                    "cumulative_diff_share": _safe_div(cumulative, total),
                    "rank": rank,
                }
            )
    return output


def _terminology_classification_mix(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for record in records:
        path = Path(record["terminology_review_path"])
        if not path.exists():
            continue
        review = _load_json(path)
        counts = Counter(review.get("classification_counts") or {})
        exact_count = _int_or_none(review.get("exact_source_labels")) or 0
        if exact_count:
            counts["exact"] += exact_count
        total = sum(counts.values())
        for classification, count in sorted(counts.items()):
            output.append(
                {
                    **_cell_id(record),
                    "replicate": record.get("replicate"),
                    "run_id": record.get("run_id"),
                    "classification": classification,
                    "count": count,
                    "share": _safe_div(count, total),
                }
            )
    return output


def _uncertainty_by_cell(
    metric_rows: list[dict[str, Any]],
    cost_rows: list[dict[str, Any]],
    *,
    bootstrap_reps: int,
    seed: int,
) -> list[dict[str, Any]]:
    value_rows = []
    for row in metric_rows:
        for metric in ("exact_match_rate", "accepted_match_rate"):
            value_rows.append({**_subset(row, CELL_KEYS), "metric": metric, "value": row.get(metric)})
    for row in cost_rows:
        if row.get("cost_status") != "ok":
            continue
        for metric in ("tokens_per_source_row", "usd_per_1k_source_rows"):
            value_rows.append({**_subset(row, CELL_KEYS), "metric": metric, "value": row.get(metric)})

    output = []
    for key, rows in sorted(_group_rows(value_rows, [*CELL_KEYS, "metric"]).items(), key=_sort_group_key):
        values = [_float(row.get("value")) for row in rows]
        ci_low, ci_high = _bootstrap_ci(values, bootstrap_reps=bootstrap_reps, seed=seed)
        output.append(
            {
                **dict(zip([*CELL_KEYS, "metric"], key, strict=True)),
                "mean": _mean(values),
                "median": _median(values),
                "std": _std(values),
                "iqr": _iqr(values),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "bootstrap_replicates": bootstrap_reps,
                "n": len(_clean_values(values)),
            }
        )
    return output


def _pairwise_inference(
    metric_rows: list[dict[str, Any]],
    *,
    bootstrap_reps: int,
    seed: int,
) -> list[dict[str, Any]]:
    output = []
    for metric in ("exact_match_rate", "accepted_match_rate"):
        grouped = _group_rows(metric_rows, PAIR_KEYS)
        for key, rows in sorted(grouped.items(), key=_sort_group_key):
            by_arch: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in rows:
                by_arch[str(row.get("architecture"))].append(row)
            for left, right in (("a", "b"), ("b", "c"), ("a", "c")):
                if left not in by_arch or right not in by_arch:
                    continue
                left_values, right_values, pairing_status = _paired_values(
                    by_arch[left], by_arch[right], metric
                )
                if not left_values or not right_values:
                    continue
                diffs = _bootstrap_diffs(
                    left_values,
                    right_values,
                    paired=pairing_status == "paired",
                    bootstrap_reps=bootstrap_reps,
                    seed=seed,
                )
                point = _mean(right_values) - _mean(left_values)
                ci_low, ci_high = _percentile(diffs, 2.5), _percentile(diffs, 97.5)
                p_one_sided = _one_sided_p(diffs, point)
                output.append(
                    {
                        **dict(zip(PAIR_KEYS, key, strict=True)),
                        "architecture_left": left,
                        "architecture_right": right,
                        "contrast": f"{right}-{left}",
                        "metric": metric,
                        "left_mean": _mean(left_values),
                        "right_mean": _mean(right_values),
                        "difference": point,
                        "ci_low": ci_low,
                        "ci_high": ci_high,
                        "p_one_sided": p_one_sided,
                        "significance": _significance(ci_low, ci_high, p_one_sided),
                        "pairing_status": pairing_status,
                        "n_left": len(left_values),
                        "n_right": len(right_values),
                        "bootstrap_replicates": bootstrap_reps,
                    }
                )
    return output


def _sensitivity_checks(
    records: list[dict[str, Any]],
    cost_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    metric_rows = _rows_with_metrics(records)
    output = []
    for key, rows in sorted(
        _group_rows(metric_rows, ["benchmark_run_id", "target_table", "model_deployment"]).items(),
        key=_sort_group_key,
    ):
        primary = _ranking(rows, "accepted_match_rate")
        exact = _ranking(rows, "exact_match_rate")
        output.append(
            {
                **dict(zip(["benchmark_run_id", "target_table", "model_deployment"], key, strict=True)),
                "sensitivity_name": "accepted_vs_exact",
                "ranking_primary": primary,
                "ranking_sensitivity": exact,
                "ranking_changed": primary != exact,
                "largest_delta": _largest_rank_metric_delta(rows),
                "interpretation": "Checks whether strict exact scoring changes architecture ordering.",
            }
        )

    for key, rows in sorted(
        _group_rows(records, ["benchmark_run_id", "target_table", "noise_layer", "model_deployment"]).items(),
        key=_sort_group_key,
    ):
        primary_rows = []
        penalized_rows = []
        for record in rows:
            metrics_path = Path(record["metrics_path"])
            accepted = None
            if metrics_path.exists():
                accepted = _load_json(metrics_path).get("accepted_match_rate")
            primary_rows.append({**record, "accepted_match_rate": accepted})
            penalized_rows.append(
                {**record, "accepted_match_rate": accepted if record.get("status") == "ok" else 0.0}
            )
        primary = _ranking(primary_rows, "accepted_match_rate")
        penalized = _ranking(penalized_rows, "accepted_match_rate")
        output.append(
            {
                **dict(
                    zip(
                        ["benchmark_run_id", "target_table", "noise_layer", "model_deployment"],
                        key,
                        strict=True,
                    )
                ),
                "sensitivity_name": "successful_only_vs_failure_penalized",
                "ranking_primary": primary,
                "ranking_sensitivity": penalized,
                "ranking_changed": primary != penalized,
                "largest_delta": _largest_rank_metric_delta(penalized_rows),
                "interpretation": "Checks whether failed runs alter architecture ordering when scored as zero.",
            }
        )

    ok_cost = [row for row in cost_rows if row.get("cost_status") == "ok"]
    if ok_cost:
        primary = _ranking(ok_cost, "usd_per_1k_source_rows", descending=False)
        no_discount_rows = []
        for row in ok_cost:
            input_rate_cost = (_float(row.get("input_tokens")) / 1000) * _safe_rate(row)
            output_cost = _float(row.get("output_usd"))
            source_rows = _float(row.get("source_rows"))
            no_discount_per_row = _safe_div(input_rate_cost + output_cost, source_rows)
            no_discount_rows.append(
                {
                    **row,
                    "usd_per_1k_source_rows": (
                        no_discount_per_row * 1000 if no_discount_per_row != "" else ""
                    ),
                }
            )
        no_discount = _ranking(no_discount_rows, "usd_per_1k_source_rows", descending=False)
        output.append(
            {
                "benchmark_run_id": "all",
                "target_table": "all",
                "model_deployment": "all",
                "sensitivity_name": "with_vs_without_cached_discount",
                "ranking_primary": primary,
                "ranking_sensitivity": no_discount,
                "ranking_changed": primary != no_discount,
                "largest_delta": _largest_rank_metric_delta(no_discount_rows),
                "interpretation": "Checks whether cost ranking depends on cached-token discounts.",
            }
        )
    return output


def _clinical_error_summary(field_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], int] = defaultdict(int)
    examples: dict[tuple[Any, ...], str] = {}
    totals: Counter[tuple[Any, ...]] = Counter()
    for row in field_rows:
        cell = tuple(row.get(key, "") for key in CELL_KEYS)
        family = row.get("clinical_error_family") or "other"
        key = (*cell, family)
        count = _int_or_none(row.get("diff_count")) or 0
        grouped[key] += count
        totals[cell] += count
        examples.setdefault(key, row.get("field_name", ""))
    output = []
    for key, count in sorted(grouped.items(), key=_sort_group_key):
        cell = key[: len(CELL_KEYS)]
        output.append(
            {
                **dict(zip(CELL_KEYS, cell, strict=True)),
                "clinical_error_family": key[-1],
                "error_count": count,
                "error_share": _safe_div(count, totals[cell]),
                "accepted_error_count": "",
                "unaccepted_error_count": count,
                "example_field": examples.get(key),
                "example_run_id": "",
            }
        )
    return output


def _artifact_paths(
    agent_output_dir: Path,
    target_table: str,
    metadata: dict[str, Any],
) -> dict[str, str]:
    evaluation = metadata.get("evaluation") or {}
    table_eval = (evaluation.get(target_table) if isinstance(evaluation, dict) else {}) or {}
    artifact_dir = Path(table_eval.get("artifact_dir") or agent_output_dir / "evaluation" / target_table)
    return {
        "metrics_path": str(table_eval.get("metrics_path") or artifact_dir / "metrics.json"),
        "axis_metrics_path": str(table_eval.get("axis_metrics_path") or artifact_dir / "axis_metrics.json"),
        "field_diffs_path": str(table_eval.get("field_diffs_path") or artifact_dir / "field_diffs.csv"),
        "terminology_review_path": str(
            table_eval.get("terminology_review_path") or artifact_dir / "terminology_review.json"
        ),
        "terminology_diffs_path": str(
            table_eval.get("terminology_diffs_path") or artifact_dir / "terminology_diffs.csv"
        ),
        "terminology_evidence_path": str(
            metadata.get("terminology_trace_file") or agent_output_dir / "terminology_evidence.jsonl"
        ),
        "command_trace_path": str(agent_output_dir / "command_trace.jsonl"),
    }


def _count_terminology_tools(path: Path) -> dict[str, Any]:
    counts = Counter()
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                counts[row.get("tool_name") or "unknown"] += 1
    search = sum(count for name, count in counts.items() if "search" in name)
    evidence = sum(count for name, count in counts.items() if "evidence" in name or "lookup" in name)
    total = sum(counts.values())
    return {
        "terminology_tool_calls": total,
        "terminology_search_calls": search,
        "terminology_evidence_calls": evidence,
        "evidence_escalation_rate": _safe_div(evidence, search),
        "tool_calls_total": total,
    }


def _count_command_trace(path: Path) -> dict[str, Any]:
    counts = Counter()
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                counts[row.get("tool_name") or "unknown"] += 1
    validator = sum(count for name, count in counts.items() if "valid" in name)
    return {
        "sandbox_command_count": sum(counts.values()),
        "validator_iteration_count": validator,
    }


def _paired_values(
    left_rows: list[dict[str, Any]],
    right_rows: list[dict[str, Any]],
    metric: str,
) -> tuple[list[float], list[float], str]:
    left_by_rep = {row.get("replicate"): _float(row.get(metric)) for row in left_rows if row.get("replicate")}
    right_by_rep = {
        row.get("replicate"): _float(row.get(metric)) for row in right_rows if row.get("replicate")
    }
    common = sorted(set(left_by_rep) & set(right_by_rep))
    if common:
        return [left_by_rep[rep] for rep in common], [right_by_rep[rep] for rep in common], "paired"
    return (
        [_float(row.get(metric)) for row in left_rows],
        [_float(row.get(metric)) for row in right_rows],
        "unpaired",
    )


def _bootstrap_ci(values: list[Any], *, bootstrap_reps: int, seed: int) -> tuple[Any, Any]:
    clean = _clean_values(values)
    if not clean:
        return "", ""
    if len(clean) == 1:
        return clean[0], clean[0]
    rng = np.random.default_rng(seed)
    arr = np.array(clean, dtype=float)
    means = np.mean(rng.choice(arr, size=(bootstrap_reps, len(arr)), replace=True), axis=1)
    return _percentile(means, 2.5), _percentile(means, 97.5)


def _bootstrap_diffs(
    left: list[float],
    right: list[float],
    *,
    paired: bool,
    bootstrap_reps: int,
    seed: int,
) -> list[float]:
    rng = np.random.default_rng(seed)
    left_arr = np.array(_clean_values(left), dtype=float)
    right_arr = np.array(_clean_values(right), dtype=float)
    if paired:
        diffs = right_arr - left_arr
        if len(diffs) == 1:
            return [float(diffs[0])]
        return list(np.mean(rng.choice(diffs, size=(bootstrap_reps, len(diffs)), replace=True), axis=1))
    if len(left_arr) == 1 and len(right_arr) == 1:
        return [float(right_arr[0] - left_arr[0])]
    left_samples = np.mean(
        rng.choice(left_arr, size=(bootstrap_reps, len(left_arr)), replace=True), axis=1
    )
    right_samples = np.mean(
        rng.choice(right_arr, size=(bootstrap_reps, len(right_arr)), replace=True), axis=1
    )
    return list(right_samples - left_samples)


def _infer_model_deployment(metadata: dict[str, Any], run_id: str) -> str:
    explicit = _clean(metadata.get("model_deployment"))
    if explicit:
        return explicit
    usage = metadata.get("llm_usage") or {}
    usage_model = _clean(usage.get("model_deployment"))
    if usage_model:
        return usage_model
    lowered = run_id.lower()
    if "kimi26" in lowered or "kimi-k2.6" in lowered:
        return "Kimi-K2.6"
    if "gpt55" in lowered or "gpt-5.5" in lowered:
        return "gpt-5.5"
    if "gpt54" in lowered or "gpt-5.4" in lowered:
        return "gpt-5.4"
    return ""


def _infer_noise_layer(source_file: str, run_id: str) -> str:
    haystack = f"{source_file} {run_id}"
    explicit = re.findall(r"L1(?:\+L2)?(?:\+L3)?(?:\+L4)?(?:\+L5)?|L0", haystack, re.I)
    if explicit:
        layers = [_normalize_layer(layer) for layer in explicit]
        return max(layers, key=lambda layer: LAYER_ORDER.get(layer, -1))
    compact_haystack = re.sub(r"[^a-z0-9]", "", haystack.lower())
    for compact, layer in sorted(LAYER_BY_COMPACT.items(), key=lambda item: len(item[0]), reverse=True):
        if compact in compact_haystack:
            return layer
    return ""


def _infer_replicate(run_id: str, metadata_path: Path) -> str:
    for text in (run_id, str(metadata_path)):
        match = re.search(r"rep(?:licate)?[-_]?0*([0-9]+)", text, re.I)
        if match:
            return str(int(match.group(1)))
    return ""


def _normalize_architecture(value: Any, agent_output_dir: Path) -> str:
    text = _clean(value).lower().replace("arch_", "")
    if text in {"a", "b", "c"}:
        return text
    for part in agent_output_dir.parts:
        if part in {"arch_a", "arch_b", "arch_c"}:
            return part[-1]
    return text


def _normalize_layer(layer: str) -> str:
    upper = layer.upper()
    if upper == "L0":
        return "L0"
    parts = re.findall(r"L[1-5]", upper)
    return "+".join(parts)


def _classify_failure(metadata: dict[str, Any]) -> str:
    if metadata.get("status") == "ok":
        return "none"
    text = f"{metadata.get('error_type', '')} {metadata.get('error', '')}".lower()
    if "rate" in text and "limit" in text:
        return "rate_limit"
    if "timeout" in text or "timed out" in text:
        return "timeout"
    if "toolpolicy" in text or "tool_policy" in text or "max_tool_calls" in text:
        return "tool_policy"
    if "valid" in text:
        return "validator"
    if "executor" in text or "execution" in text:
        return "executor"
    if "json" in text or "parse" in text:
        return "parse_or_json"
    if "missing" in text and "artifact" in text:
        return "missing_artifact"
    return "unknown"


def _clinical_family(field: str) -> str:
    for family, fields in FIELD_FAMILIES.items():
        if field in fields:
            return family
    return "administrative" if field.endswith("_type_concept_id") else "other"


def _output_hash(record: dict[str, Any]) -> str:
    target_file = record.get("_metadata", {}).get("target_file")
    if target_file and Path(target_file).exists():
        return _sha256(Path(target_file))
    target_table = record.get("target_table")
    candidate = Path(record["agent_output_dir"]) / f"{target_table}.csv"
    return _sha256(candidate) if candidate.exists() else ""


def _ranking(rows: list[dict[str, Any]], metric: str, *, descending: bool = True) -> str:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        arch = row.get("architecture")
        value = _float_or_none(row.get(metric))
        if arch and value is not None:
            grouped[str(arch)].append(value)
    scores = [(arch, _mean(values)) for arch, values in grouped.items() if values]
    scores.sort(key=lambda item: item[1], reverse=descending)
    return ">".join(f"{arch}:{score:.6g}" for arch, score in scores)


def _largest_rank_metric_delta(rows: list[dict[str, Any]]) -> Any:
    values = [
        _float_or_none(row.get("accepted_match_rate", row.get("usd_per_1k_source_rows")))
        for row in rows
    ]
    clean = [value for value in values if value is not None]
    return max(clean) - min(clean) if clean else ""


def _safe_rate(row: dict[str, Any]) -> float:
    total_uncached = _float(row.get("uncached_input_usd"))
    uncached_tokens = _float(row.get("uncached_input_tokens"))
    rate = _safe_div(total_uncached, uncached_tokens / 1000)
    return float(rate) if rate != "" else 0.0


def _axis_rate(data: dict[str, Any], kind: str) -> Any:
    return _float_or_none(
        data.get(f"{kind}_match_rate")
        if data.get(f"{kind}_match_rate") is not None
        else data.get(f"{kind}_row_match_rate")
    )


def _cell_id(record: dict[str, Any]) -> dict[str, Any]:
    return {key: record.get(key, "") for key in CELL_KEYS}


def _cell_tuple(record: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(record.get(key, "") for key in CELL_KEYS)


def _subset(row: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    return {key: row.get(key, "") for key in keys}


def _group_rows(rows: list[dict[str, Any]], keys: list[str]) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(key, "") for key in keys)].append(row)
    return grouped


def _sort_group_key(item: Any) -> Any:
    key = item[0] if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], tuple) else item
    if not isinstance(key, tuple):
        key = (key,)
    return tuple(
        f"{LAYER_ORDER[part]:02d}:{part}" if part in LAYER_ORDER else str(part)
        for part in key
    )


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    public_rows = [{k: v for k, v in row.items() if not k.startswith("_")} for row in rows]
    fieldnames = sorted({key for row in public_rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(public_rows)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_safe(val) for key, val in value.items() if not str(key).startswith("_")}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _count_csv_rows(path: Path) -> int | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8", newline="") as handle:
        return max(sum(1 for _ in handle) - 1, 0)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _infer_run_id(agent_output_dir: Path, architecture: str) -> str:
    if agent_output_dir.name == f"arch_{architecture}":
        return agent_output_dir.parent.name
    return agent_output_dir.name


def _git_sha(cwd: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return ""


def _clean(value: Any) -> str:
    return str(value or "").strip()


def _int_or_none(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _float_or_none(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(result) else result


def _float(value: Any) -> float:
    return _float_or_none(value) or 0.0


def _clean_values(values: list[Any]) -> list[float]:
    clean = []
    for value in values:
        parsed = _float_or_none(value)
        if parsed is not None:
            clean.append(parsed)
    return clean


def _mean(values: list[Any]) -> Any:
    clean = _clean_values(values)
    return float(np.mean(clean)) if clean else ""


def _median(values: list[Any]) -> Any:
    clean = _clean_values(values)
    return float(np.median(clean)) if clean else ""


def _std(values: list[Any]) -> Any:
    clean = _clean_values(values)
    return float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0 if clean else ""


def _iqr(values: list[Any]) -> Any:
    clean = _clean_values(values)
    return float(np.percentile(clean, 75) - np.percentile(clean, 25)) if clean else ""


def _min(values: list[Any]) -> Any:
    clean = _clean_values(values)
    return min(clean) if clean else ""


def _max(values: list[Any]) -> Any:
    clean = _clean_values(values)
    return max(clean) if clean else ""


def _percentile(values: list[Any] | np.ndarray, percentile: float) -> Any:
    clean = _clean_values(list(values))
    return float(np.percentile(clean, percentile)) if clean else ""


def _sum_int(rows: list[dict[str, Any]], key: str) -> int:
    return sum(_int_or_none(row.get(key)) or 0 for row in rows)


def _first_present(rows: list[dict[str, Any]], key: str) -> Any:
    for row in rows:
        value = row.get(key)
        if value not in (None, ""):
            return value
    return ""


def _safe_div(numerator: Any, denominator: Any) -> Any:
    num = _float_or_none(numerator)
    den = _float_or_none(denominator)
    if num is None or den in (None, 0):
        return ""
    return num / den


def _safe_sub(left: Any, right: Any) -> Any:
    left_float = _float_or_none(left)
    right_float = _float_or_none(right)
    if left_float is None or right_float is None:
        return ""
    return left_float - right_float


def _one_sided_p(diffs: list[float], point: float) -> Any:
    clean = _clean_values(diffs)
    if not clean:
        return ""
    arr = np.array(clean)
    if point >= 0:
        return float(np.mean(arr <= 0))
    return float(np.mean(arr >= 0))


def _significance(ci_low: Any, ci_high: Any, p_value: Any) -> str:
    low = _float_or_none(ci_low)
    high = _float_or_none(ci_high)
    p = _float_or_none(p_value)
    if low is None or high is None or low <= 0 <= high:
        return "ns"
    if p is not None and p < 0.01:
        return "**"
    if p is not None and p < 0.05:
        return "*"
    return "ns"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compile saved ETL-agent runs into derived thesis metrics."
    )
    parser.add_argument("--runs-root", type=Path, default=Path("data/agent_output"))
    parser.add_argument("--pricing", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("results"))
    parser.add_argument("--bootstrap-reps", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    result = compile_derived_metrics(
        runs_root=args.runs_root,
        pricing_path=args.pricing,
        output_root=args.output_root,
        bootstrap_reps=args.bootstrap_reps,
        bootstrap_seed=args.bootstrap_seed,
    )
    print(
        json.dumps(
            {
                "output_root": str(args.output_root),
                "run_count": result["metadata"]["run_count"],
                "table_count": len(result["tables"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
