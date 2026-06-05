from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.agent.llm_client import call_llm, create_client, load_env, resolve_model_deployment

SCHEMA_VERSION = "1.0"
DEFAULT_MAX_DIFF_ROWS = 40
DEFAULT_PREVIEW_ROWS = 5
_FINDING_ID_PATTERN = re.compile(r"^F[0-9]{3}$")
_BRD_ID_PATTERN = re.compile(r"^BRD[0-9]{3}$")
_FINDING_KINDS = {
    "failure",
    "benchmark_reference_difference",
    "review_only_difference",
    "observation",
}
_FAILURE_CATEGORIES = {"agent", "harness", "shared", "ambiguous"}
_OVERALL_STATUSES = {
    "supports_official_metrics",
    "supports_official_metrics_with_harness_caveat",
    "supports_official_metrics_with_benchmark_reference_caveat",
    "supports_official_metrics_with_mixed_caveats",
    "inconclusive",
}
_CONFIDENCE_LEVELS = {"high", "medium", "low"}
_SEVERITIES = {"critical", "high", "medium", "low", "info"}
_OFFICIAL_METRIC_EFFECTS = {
    "none",
    "explains_existing_mismatch",
    "candidate_exception_rule",
    "candidate_truth_fix",
    "review_only_context",
}
_BRD_SUGGESTED_RESOLUTIONS = {
    "leave_as_documented_caveat",
    "propose_exception_rule",
    "fix_truth_pipeline",
    "move_to_review_only",
}
_PROHIBITED_ACTIONS = {
    "overwrite_metrics",
    "silently_relabel_mismatch_as_match",
    "delete_diff_rows",
    "patch_exception_policy_in_place",
}
_ACTION_OWNERS = {"agent", "harness", "benchmark"}
_ACTION_PRIORITIES = {"high", "medium", "low"}
_METRIC_SNAPSHOT_KEYS = (
    "row_count_expected",
    "row_count_actual",
    "missing_pk_count",
    "unexpected_pk_count",
    "exact_match_rate",
    "accepted_match_rate",
)

JUDGE_REVIEW_SYSTEM_PROMPT = """You are the audit-only LLM judge layer for a
deterministic OMOP ETL benchmark.

Your job is to explain and classify the official deterministic result without changing it.

Non-negotiable rules:
- Return exactly one JSON object and nothing else.
- The JSON must conform to the supplied schema and field constraints.
- Treat the provided deterministic metrics and diff artifacts as authoritative
  for official scoring state.
- Never overwrite, rescore, or reinterpret official metrics as changed.
- If the evidence is insufficient, say so explicitly and use an inconclusive conclusion.
- Prefer precise, file-backed findings over broad narrative claims.
"""


@dataclass(frozen=True)
class JudgeReviewRequest:
    system_prompt: str
    user_prompt: str
    benchmark_run_id: str
    target_table: str
    agent_output_dir: Path
    evaluation_dir: Path
    run_metadata: dict[str, Any]
    metrics: dict[str, Any]
    field_diffs: pd.DataFrame
    exceptions_applied: pd.DataFrame
    artifact_paths: dict[str, str | None]


JudgeReviewResponder = Callable[[JudgeReviewRequest], dict[str, Any]]


def build_judge_review_schema() -> dict[str, Any]:
    from src.eval.registry import judge_review_tables

    table_enum = list(judge_review_tables())
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "judge_review.schema.json",
        "title": "JudgeReview",
        "type": "object",
        "additionalProperties": False,
        "required": [
            "schema_version",
            "run",
            "inputs_used",
            "official_score",
            "overall_conclusion",
            "summary",
            "findings",
            "benchmark_reference_differences",
            "metric_change_prohibition",
            "recommended_actions",
        ],
        "properties": {
            "schema_version": {"type": "string", "const": SCHEMA_VERSION},
            "run": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "benchmark_run_id",
                    "agent_run_id",
                    "target_table",
                    "agent_output_dir",
                ],
                "properties": {
                    "benchmark_run_id": {"type": "string", "minLength": 1},
                    "agent_run_id": {"type": "string", "minLength": 1},
                    "target_table": {"type": "string", "enum": table_enum},
                    "agent_output_dir": {"type": "string", "minLength": 1},
                },
            },
            "inputs_used": {
                "type": "object",
                "additionalProperties": False,
                "required": ["required_artifacts", "optional_artifacts"],
                "properties": {
                    "required_artifacts": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                    "optional_artifacts": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 1},
                    },
                },
            },
            "official_score": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "metrics_path",
                    "field_diffs_path",
                    "exceptions_applied_path",
                    "metric_snapshot",
                    "judge_may_change_metrics",
                ],
                "properties": {
                    "metrics_path": {"type": "string", "minLength": 1},
                    "field_diffs_path": {"type": "string", "minLength": 1},
                    "exceptions_applied_path": {"type": "string", "minLength": 1},
                    "metric_snapshot": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": list(_METRIC_SNAPSHOT_KEYS),
                        "properties": {
                            "row_count_expected": {"type": "integer", "minimum": 0},
                            "row_count_actual": {"type": "integer", "minimum": 0},
                            "missing_pk_count": {"type": "integer", "minimum": 0},
                            "unexpected_pk_count": {"type": "integer", "minimum": 0},
                            "exact_match_rate": {
                                "type": "number",
                                "minimum": 0,
                                "maximum": 1,
                            },
                            "accepted_match_rate": {
                                "type": "number",
                                "minimum": 0,
                                "maximum": 1,
                            },
                        },
                    },
                    "judge_may_change_metrics": {"type": "boolean", "const": False},
                },
            },
            "overall_conclusion": {
                "type": "object",
                "additionalProperties": False,
                "required": ["status", "confidence", "summary"],
                "properties": {
                    "status": {"type": "string", "enum": sorted(_OVERALL_STATUSES)},
                    "confidence": {"type": "string", "enum": sorted(_CONFIDENCE_LEVELS)},
                    "summary": {"type": "string", "minLength": 1},
                },
            },
            "summary": {
                "type": "object",
                "additionalProperties": False,
                "required": ["finding_counts", "notes"],
                "properties": {
                    "finding_counts": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": [
                            "agent_failures",
                            "harness_failures",
                            "shared_failures",
                            "ambiguous_failures",
                            "benchmark_reference_differences",
                            "review_only_differences",
                        ],
                        "properties": {
                            "agent_failures": {"type": "integer", "minimum": 0},
                            "harness_failures": {"type": "integer", "minimum": 0},
                            "shared_failures": {"type": "integer", "minimum": 0},
                            "ambiguous_failures": {"type": "integer", "minimum": 0},
                            "benchmark_reference_differences": {
                                "type": "integer",
                                "minimum": 0,
                            },
                            "review_only_differences": {"type": "integer", "minimum": 0},
                        },
                    },
                    "notes": {"type": "array", "items": {"type": "string", "minLength": 1}},
                },
            },
            "findings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "id",
                        "severity",
                        "finding_kind",
                        "failure_category",
                        "affected_table",
                        "affected_fields",
                        "affected_pks",
                        "evidence",
                        "official_metric_effect",
                        "summary",
                    ],
                    "properties": {
                        "id": {"type": "string", "pattern": _FINDING_ID_PATTERN.pattern},
                        "severity": {"type": "string", "enum": sorted(_SEVERITIES)},
                        "finding_kind": {"type": "string", "enum": sorted(_FINDING_KINDS)},
                        "failure_category": {
                            "type": ["string", "null"],
                            "enum": ["agent", "harness", "shared", "ambiguous", None],
                        },
                        "affected_table": {"type": "string", "enum": table_enum},
                        "affected_fields": {
                            "type": "array",
                            "items": {"type": "string", "minLength": 1},
                        },
                        "affected_pks": {
                            "type": "array",
                            "items": {"type": "string", "minLength": 1},
                        },
                        "evidence": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["artifact", "locator", "detail"],
                                "properties": {
                                    "artifact": {"type": "string", "minLength": 1},
                                    "locator": {"type": "string", "minLength": 1},
                                    "detail": {"type": "string", "minLength": 1},
                                },
                            },
                        },
                        "official_metric_effect": {
                            "type": "string",
                            "enum": sorted(_OFFICIAL_METRIC_EFFECTS),
                        },
                        "summary": {"type": "string", "minLength": 1},
                    },
                },
            },
            "benchmark_reference_differences": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "id",
                        "affected_table",
                        "affected_fields",
                        "description",
                        "evidence",
                        "suggested_resolution",
                    ],
                    "properties": {
                        "id": {"type": "string", "pattern": _BRD_ID_PATTERN.pattern},
                        "affected_table": {"type": "string", "enum": table_enum},
                        "affected_fields": {
                            "type": "array",
                            "items": {"type": "string", "minLength": 1},
                        },
                        "description": {"type": "string", "minLength": 1},
                        "evidence": {
                            "type": "array",
                            "items": {"type": "string", "minLength": 1},
                        },
                        "suggested_resolution": {
                            "type": "string",
                            "enum": sorted(_BRD_SUGGESTED_RESOLUTIONS),
                        },
                    },
                },
            },
            "metric_change_prohibition": {
                "type": "object",
                "additionalProperties": False,
                "required": ["official_metrics_changed", "prohibited_actions"],
                "properties": {
                    "official_metrics_changed": {"type": "boolean", "const": False},
                    "prohibited_actions": {
                        "type": "array",
                        "items": {"type": "string", "enum": sorted(_PROHIBITED_ACTIONS)},
                    },
                },
            },
            "recommended_actions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["owner", "priority", "action"],
                    "properties": {
                        "owner": {"type": "string", "enum": sorted(_ACTION_OWNERS)},
                        "priority": {"type": "string", "enum": sorted(_ACTION_PRIORITIES)},
                        "action": {"type": "string", "minLength": 1},
                    },
                },
            },
        },
    }


def build_judge_review_request(
    agent_output_dir: str | Path,
    *,
    benchmark_run_id: str,
    target_table: str,
    max_diff_rows: int = DEFAULT_MAX_DIFF_ROWS,
    preview_rows: int = DEFAULT_PREVIEW_ROWS,
) -> JudgeReviewRequest:
    output_dir = Path(agent_output_dir)
    evaluation_dir = output_dir / "evaluation" / target_table

    run_metadata_path = output_dir / "run_metadata.json"
    metrics_path = evaluation_dir / "metrics.json"
    field_diffs_path = evaluation_dir / "field_diffs.csv"
    exceptions_path = evaluation_dir / "exceptions_applied.csv"
    agent_table_path = output_dir / f"{target_table}.csv"
    mapping_spec_path = output_dir / "mapping_specs" / f"{target_table}_spec.json"

    run_metadata = _read_json(run_metadata_path)
    metrics = _read_json(metrics_path)
    field_diffs = _read_csv(field_diffs_path)
    exceptions_applied = _read_csv(exceptions_path)
    mapping_spec = _read_json(mapping_spec_path)

    source_file = str(run_metadata.get("source_file", "")).strip()
    if not source_file:
        raise ValueError("run_metadata.json must contain a non-empty source_file for judge review.")
    source_path = Path(source_file)
    if not source_path.exists():
        raise FileNotFoundError(f"Missing judge-review source CSV: {source_path}")
    if not agent_table_path.exists():
        raise FileNotFoundError(f"Missing judge-review agent output CSV: {agent_table_path}")

    concept_path = output_dir / "concept.csv"
    terminology_path = output_dir / "terminology_evidence.jsonl"

    source_df = _read_csv(source_path)
    agent_df = _read_csv(agent_table_path)
    concept_df = _read_csv(concept_path) if concept_path.exists() else None
    terminology_lines = _read_jsonl(terminology_path) if terminology_path.exists() else []

    required_artifacts = [
        str(metrics_path),
        str(field_diffs_path),
        str(exceptions_path),
        str(run_metadata_path),
        str(agent_table_path),
        str(source_path),
        str(mapping_spec_path),
    ]
    optional_artifacts = [
        str(path)
        for path in (concept_path, terminology_path)
        if path.exists()
    ]

    system_prompt = JUDGE_REVIEW_SYSTEM_PROMPT
    user_prompt = render_judge_review_prompt(
        benchmark_run_id=benchmark_run_id,
        target_table=target_table,
        agent_output_dir=output_dir,
        metrics_path=metrics_path,
        field_diffs_path=field_diffs_path,
        exceptions_path=exceptions_path,
        run_metadata_path=run_metadata_path,
        agent_table_path=agent_table_path,
        source_path=source_path,
        mapping_spec_path=mapping_spec_path,
        concept_path=concept_path if concept_path.exists() else None,
        terminology_path=terminology_path if terminology_path.exists() else None,
        metrics=metrics,
        field_diffs=field_diffs,
        exceptions_applied=exceptions_applied,
        run_metadata=run_metadata,
        mapping_spec=mapping_spec,
        source_df=source_df,
        agent_df=agent_df,
        concept_df=concept_df,
        terminology_lines=terminology_lines,
        max_diff_rows=max_diff_rows,
        preview_rows=preview_rows,
    )

    return JudgeReviewRequest(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        benchmark_run_id=benchmark_run_id,
        target_table=target_table,
        agent_output_dir=output_dir,
        evaluation_dir=evaluation_dir,
        run_metadata=run_metadata,
        metrics=metrics,
        field_diffs=field_diffs,
        exceptions_applied=exceptions_applied,
        artifact_paths={
            "metrics_path": str(metrics_path),
            "field_diffs_path": str(field_diffs_path),
            "exceptions_applied_path": str(exceptions_path),
            "run_metadata_path": str(run_metadata_path),
            "agent_table_path": str(agent_table_path),
            "source_path": str(source_path),
            "mapping_spec_path": str(mapping_spec_path),
            "concept_path": str(concept_path) if concept_path.exists() else None,
            "terminology_path": str(terminology_path) if terminology_path.exists() else None,
            "required_artifacts": required_artifacts,
            "optional_artifacts": optional_artifacts,
        },
    )


def render_judge_review_prompt(
    *,
    benchmark_run_id: str,
    target_table: str,
    agent_output_dir: Path,
    metrics_path: Path,
    field_diffs_path: Path,
    exceptions_path: Path,
    run_metadata_path: Path,
    agent_table_path: Path,
    source_path: Path,
    mapping_spec_path: Path,
    concept_path: Path | None,
    terminology_path: Path | None,
    metrics: dict[str, Any],
    field_diffs: pd.DataFrame,
    exceptions_applied: pd.DataFrame,
    run_metadata: dict[str, Any],
    mapping_spec: dict[str, Any],
    source_df: pd.DataFrame,
    agent_df: pd.DataFrame,
    concept_df: pd.DataFrame | None,
    terminology_lines: list[dict[str, Any]],
    max_diff_rows: int,
    preview_rows: int,
) -> str:
    required_artifacts = [
        str(metrics_path),
        str(field_diffs_path),
        str(exceptions_path),
        str(run_metadata_path),
        str(agent_table_path),
        str(source_path),
        str(mapping_spec_path),
    ]
    optional_artifacts = [
        str(path)
        for path in (concept_path, terminology_path)
        if path is not None
    ]

    schema = build_judge_review_schema()
    metric_snapshot = {key: metrics[key] for key in _METRIC_SNAPSHOT_KEYS}
    field_diff_summary = _summarize_field_diffs(field_diffs)
    material_diffs = _material_diff_rows(field_diffs, max_rows=max_diff_rows)
    agent_run_id = str(run_metadata.get("run_id") or agent_output_dir.name)

    prompt_payload = {
        "review_contract": {
            "benchmark_run_id": benchmark_run_id,
            "agent_run_id": agent_run_id,
            "target_table": target_table,
            "agent_output_dir": str(agent_output_dir),
            "required_artifacts": required_artifacts,
            "optional_artifacts": optional_artifacts,
            "official_score_paths": {
                "metrics_path": str(metrics_path),
                "field_diffs_path": str(field_diffs_path),
                "exceptions_applied_path": str(exceptions_path),
            },
            "metric_snapshot": metric_snapshot,
            "judge_may_change_metrics": False,
        },
        "artifact_context": {
            "run_metadata": run_metadata,
            "field_diff_summary": field_diff_summary,
            "material_diffs": material_diffs,
            "exceptions_applied": _to_json_records(exceptions_applied, max_rows=max_diff_rows),
            "mapping_spec": mapping_spec,
            "source_preview_csv": _preview_csv(source_df, preview_rows),
            "agent_output_preview_csv": _preview_csv(agent_df, preview_rows),
            "concept_preview_csv": _preview_csv(concept_df, preview_rows),
            "terminology_evidence_preview": terminology_lines[:preview_rows],
        },
        "required_output_schema": schema,
    }

    return (
        "Produce a structured judge review for the scored ETL run below.\n\n"
        "Rules you must obey:\n"
        "- Return JSON only.\n"
        "- Copy the official metric snapshot exactly.\n"
        "- Set metric_change_prohibition.official_metrics_changed to false.\n"
        "- Echo the provided artifact paths exactly in the corresponding fields.\n"
        "- Do not invent evidence outside the supplied artifacts.\n"
        "- If you cite a diff row, use locators like `pk=<value>, field=<field>`.\n"
        "- Findings with kind `failure` must use a non-null failure_category.\n"
        "- Non-failure findings must use failure_category = null.\n"
        "- The summary finding counts must exactly match the findings arrays.\n"
        "- The count of `benchmark_reference_difference` findings must match the dedicated "
        "`benchmark_reference_differences` array length.\n\n"
        "Review bundle:\n"
        f"{json.dumps(prompt_payload, indent=2, ensure_ascii=True)}\n"
    )


def run_judge_review(
    agent_output_dir: str | Path,
    *,
    benchmark_run_id: str,
    target_table: str,
    responder: JudgeReviewResponder | None = None,
    model: str | None = None,
    max_diff_rows: int = DEFAULT_MAX_DIFF_ROWS,
    preview_rows: int = DEFAULT_PREVIEW_ROWS,
) -> dict[str, Any]:
    request = build_judge_review_request(
        agent_output_dir,
        benchmark_run_id=benchmark_run_id,
        target_table=target_table,
        max_diff_rows=max_diff_rows,
        preview_rows=preview_rows,
    )

    payload = responder(request) if responder is not None else _call_llm_judge(request, model=model)
    validate_judge_review(payload, request=request)
    write_judge_review(payload, request.evaluation_dir)
    return payload


def validate_judge_review(
    payload: Mapping[str, Any],
    *,
    request: JudgeReviewRequest,
) -> None:
    review = _expect_mapping(payload, "judge_review")
    _validate_keys(
        review,
        path="judge_review",
        required={
            "schema_version",
            "run",
            "inputs_used",
            "official_score",
            "overall_conclusion",
            "summary",
            "findings",
            "benchmark_reference_differences",
            "metric_change_prohibition",
            "recommended_actions",
        },
    )
    _expect_string(review["schema_version"], "judge_review.schema_version", const=SCHEMA_VERSION)

    agent_run_id = str(request.run_metadata.get("run_id") or request.agent_output_dir.name)

    run_block = _expect_mapping(review["run"], "judge_review.run")
    _validate_keys(
        run_block,
        path="judge_review.run",
        required={"benchmark_run_id", "agent_run_id", "target_table", "agent_output_dir"},
    )
    _expect_string(
        run_block["benchmark_run_id"],
        "judge_review.run.benchmark_run_id",
        const=request.benchmark_run_id,
    )
    _expect_string(
        run_block["agent_run_id"],
        "judge_review.run.agent_run_id",
        const=agent_run_id,
    )
    _expect_string(
        run_block["target_table"],
        "judge_review.run.target_table",
        enum={request.target_table},
    )
    _expect_string(
        run_block["agent_output_dir"],
        "judge_review.run.agent_output_dir",
        const=str(request.agent_output_dir),
    )

    inputs_used = _expect_mapping(review["inputs_used"], "judge_review.inputs_used")
    _validate_keys(
        inputs_used,
        path="judge_review.inputs_used",
        required={"required_artifacts", "optional_artifacts"},
    )
    _expect_string_list(
        inputs_used["required_artifacts"],
        "judge_review.inputs_used.required_artifacts",
    )
    _expect_string_list(
        inputs_used["optional_artifacts"],
        "judge_review.inputs_used.optional_artifacts",
    )
    if list(inputs_used["required_artifacts"]) != request.artifact_paths["required_artifacts"]:
        raise ValueError(
            "judge_review.inputs_used.required_artifacts must echo the scored "
            "run inputs."
        )
    if list(inputs_used["optional_artifacts"]) != request.artifact_paths["optional_artifacts"]:
        raise ValueError(
            "judge_review.inputs_used.optional_artifacts must echo the "
            "available optional inputs."
        )

    official_score = _expect_mapping(review["official_score"], "judge_review.official_score")
    _validate_keys(
        official_score,
        path="judge_review.official_score",
        required={
            "metrics_path",
            "field_diffs_path",
            "exceptions_applied_path",
            "metric_snapshot",
            "judge_may_change_metrics",
        },
    )
    _expect_string(
        official_score["metrics_path"],
        "judge_review.official_score.metrics_path",
        const=str(request.artifact_paths["metrics_path"]),
    )
    _expect_string(
        official_score["field_diffs_path"],
        "judge_review.official_score.field_diffs_path",
        const=str(request.artifact_paths["field_diffs_path"]),
    )
    _expect_string(
        official_score["exceptions_applied_path"],
        "judge_review.official_score.exceptions_applied_path",
        const=str(request.artifact_paths["exceptions_applied_path"]),
    )
    _expect_bool(
        official_score["judge_may_change_metrics"],
        "judge_review.official_score.judge_may_change_metrics",
        const=False,
    )
    metric_snapshot = _expect_mapping(
        official_score["metric_snapshot"],
        "judge_review.official_score.metric_snapshot",
    )
    _validate_keys(
        metric_snapshot,
        path="judge_review.official_score.metric_snapshot",
        required=set(_METRIC_SNAPSHOT_KEYS),
    )
    for key in _METRIC_SNAPSHOT_KEYS:
        expected = request.metrics[key]
        actual = metric_snapshot[key]
        if isinstance(expected, float):
            _expect_number(
                actual,
                f"judge_review.official_score.metric_snapshot.{key}",
                minimum=0,
                maximum=1,
            )
        else:
            _expect_int(
                actual,
                f"judge_review.official_score.metric_snapshot.{key}",
                minimum=0,
            )
        if actual != expected:
            raise ValueError(
                f"judge_review.official_score.metric_snapshot.{key} must match "
                "metrics.json exactly."
            )

    overall = _expect_mapping(review["overall_conclusion"], "judge_review.overall_conclusion")
    _validate_keys(
        overall,
        path="judge_review.overall_conclusion",
        required={"status", "confidence", "summary"},
    )
    _expect_string(
        overall["status"],
        "judge_review.overall_conclusion.status",
        enum=_OVERALL_STATUSES,
    )
    _expect_string(
        overall["confidence"],
        "judge_review.overall_conclusion.confidence",
        enum=_CONFIDENCE_LEVELS,
    )
    _expect_string(overall["summary"], "judge_review.overall_conclusion.summary")

    summary = _expect_mapping(review["summary"], "judge_review.summary")
    _validate_keys(summary, path="judge_review.summary", required={"finding_counts", "notes"})
    finding_counts = _expect_mapping(
        summary["finding_counts"],
        "judge_review.summary.finding_counts",
    )
    _validate_keys(
        finding_counts,
        path="judge_review.summary.finding_counts",
        required={
            "agent_failures",
            "harness_failures",
            "shared_failures",
            "ambiguous_failures",
            "benchmark_reference_differences",
            "review_only_differences",
        },
    )
    for key in finding_counts:
        _expect_int(finding_counts[key], f"judge_review.summary.finding_counts.{key}", minimum=0)
    _expect_string_list(summary["notes"], "judge_review.summary.notes")

    findings = _expect_list(review["findings"], "judge_review.findings")
    benchmark_difference_findings = 0
    review_only_differences = 0
    failure_counts = {
        "agent_failures": 0,
        "harness_failures": 0,
        "shared_failures": 0,
        "ambiguous_failures": 0,
    }
    for index, finding_payload in enumerate(findings):
        finding = _expect_mapping(finding_payload, f"judge_review.findings[{index}]")
        _validate_keys(
            finding,
            path=f"judge_review.findings[{index}]",
            required={
                "id",
                "severity",
                "finding_kind",
                "failure_category",
                "affected_table",
                "affected_fields",
                "affected_pks",
                "evidence",
                "official_metric_effect",
                "summary",
            },
        )
        _expect_pattern(
            finding["id"],
            f"judge_review.findings[{index}].id",
            _FINDING_ID_PATTERN,
        )
        _expect_string(
            finding["severity"],
            f"judge_review.findings[{index}].severity",
            enum=_SEVERITIES,
        )
        finding_kind = _expect_string(
            finding["finding_kind"],
            f"judge_review.findings[{index}].finding_kind",
            enum=_FINDING_KINDS,
        )
        _expect_string(
            finding["affected_table"],
            f"judge_review.findings[{index}].affected_table",
            enum={request.target_table},
        )
        _expect_string_list(
            finding["affected_fields"],
            f"judge_review.findings[{index}].affected_fields",
        )
        _expect_string_list(
            finding["affected_pks"],
            f"judge_review.findings[{index}].affected_pks",
        )
        evidence_rows = _expect_list(
            finding["evidence"],
            f"judge_review.findings[{index}].evidence",
        )
        for evidence_index, evidence_payload in enumerate(evidence_rows):
            evidence = _expect_mapping(
                evidence_payload,
                f"judge_review.findings[{index}].evidence[{evidence_index}]",
            )
            _validate_keys(
                evidence,
                path=f"judge_review.findings[{index}].evidence[{evidence_index}]",
                required={"artifact", "locator", "detail"},
            )
            _expect_string(
                evidence["artifact"],
                f"judge_review.findings[{index}].evidence[{evidence_index}].artifact",
            )
            _expect_string(
                evidence["locator"],
                f"judge_review.findings[{index}].evidence[{evidence_index}].locator",
            )
            _expect_string(
                evidence["detail"],
                f"judge_review.findings[{index}].evidence[{evidence_index}].detail",
            )

        _expect_string(
            finding["official_metric_effect"],
            f"judge_review.findings[{index}].official_metric_effect",
            enum=_OFFICIAL_METRIC_EFFECTS,
        )
        _expect_string(finding["summary"], f"judge_review.findings[{index}].summary")

        failure_category = finding["failure_category"]
        if finding_kind == "failure":
            category = _expect_string(
                failure_category,
                f"judge_review.findings[{index}].failure_category",
                enum=_FAILURE_CATEGORIES,
            )
            failure_counts[f"{category}_failures"] += 1
        else:
            if failure_category is not None:
                raise ValueError(
                    f"judge_review.findings[{index}].failure_category must be "
                    "null for non-failure findings."
                )
            if finding_kind == "benchmark_reference_difference":
                benchmark_difference_findings += 1
            if finding_kind == "review_only_difference":
                review_only_differences += 1

    brd_entries = _expect_list(
        review["benchmark_reference_differences"],
        "judge_review.benchmark_reference_differences",
    )
    for index, brd_payload in enumerate(brd_entries):
        brd = _expect_mapping(
            brd_payload,
            f"judge_review.benchmark_reference_differences[{index}]",
        )
        _validate_keys(
            brd,
            path=f"judge_review.benchmark_reference_differences[{index}]",
            required={
                "id",
                "affected_table",
                "affected_fields",
                "description",
                "evidence",
                "suggested_resolution",
            },
        )
        _expect_pattern(
            brd["id"],
            f"judge_review.benchmark_reference_differences[{index}].id",
            _BRD_ID_PATTERN,
        )
        _expect_string(
            brd["affected_table"],
            f"judge_review.benchmark_reference_differences[{index}].affected_table",
            enum={request.target_table},
        )
        _expect_string_list(
            brd["affected_fields"],
            f"judge_review.benchmark_reference_differences[{index}].affected_fields",
        )
        _expect_string(
            brd["description"],
            f"judge_review.benchmark_reference_differences[{index}].description",
        )
        _expect_string_list(
            brd["evidence"],
            f"judge_review.benchmark_reference_differences[{index}].evidence",
        )
        _expect_string(
            brd["suggested_resolution"],
            f"judge_review.benchmark_reference_differences[{index}].suggested_resolution",
            enum=_BRD_SUGGESTED_RESOLUTIONS,
        )

    if benchmark_difference_findings != len(brd_entries):
        raise ValueError(
            "judge_review.benchmark_reference_differences must match the number "
            "of benchmark_reference_difference findings."
        )

    expected_counts = {
        **failure_counts,
        "benchmark_reference_differences": len(brd_entries),
        "review_only_differences": review_only_differences,
    }
    if dict(finding_counts) != expected_counts:
        raise ValueError("judge_review.summary.finding_counts must match the detailed findings.")

    metric_change = _expect_mapping(
        review["metric_change_prohibition"],
        "judge_review.metric_change_prohibition",
    )
    _validate_keys(
        metric_change,
        path="judge_review.metric_change_prohibition",
        required={"official_metrics_changed", "prohibited_actions"},
    )
    _expect_bool(
        metric_change["official_metrics_changed"],
        "judge_review.metric_change_prohibition.official_metrics_changed",
        const=False,
    )
    prohibited_actions = _expect_string_list(
        metric_change["prohibited_actions"],
        "judge_review.metric_change_prohibition.prohibited_actions",
        enum=_PROHIBITED_ACTIONS,
    )
    if len(set(prohibited_actions)) != len(prohibited_actions):
        raise ValueError(
            "judge_review.metric_change_prohibition.prohibited_actions must not contain duplicates."
        )

    recommended_actions = _expect_list(
        review["recommended_actions"],
        "judge_review.recommended_actions",
    )
    for index, action_payload in enumerate(recommended_actions):
        action = _expect_mapping(
            action_payload,
            f"judge_review.recommended_actions[{index}]",
        )
        _validate_keys(
            action,
            path=f"judge_review.recommended_actions[{index}]",
            required={"owner", "priority", "action"},
        )
        _expect_string(
            action["owner"],
            f"judge_review.recommended_actions[{index}].owner",
            enum=_ACTION_OWNERS,
        )
        _expect_string(
            action["priority"],
            f"judge_review.recommended_actions[{index}].priority",
            enum=_ACTION_PRIORITIES,
        )
        _expect_string(
            action["action"],
            f"judge_review.recommended_actions[{index}].action",
        )


def write_judge_review(payload: Mapping[str, Any], output_dir: str | Path) -> Path:
    artifact_dir = Path(output_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    path = artifact_dir / "judge_review.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(dict(payload), handle, indent=2)
        handle.write("\n")
    return path


def _call_llm_judge(request: JudgeReviewRequest, *, model: str | None) -> dict[str, Any]:
    load_env()
    client = create_client()
    deployment = resolve_model_deployment(model)
    return call_llm(
        client,
        request.system_prompt,
        request.user_prompt,
        deployment,
        temperature=0.0,
    )


def _summarize_field_diffs(field_diffs: pd.DataFrame) -> dict[str, Any]:
    if field_diffs.empty:
        return {
            "row_count": 0,
            "outcome_counts": {},
            "status_counts": {},
            "field_outcome_counts": {},
        }

    summary = {
        "row_count": int(len(field_diffs)),
        "outcome_counts": {
            key: int(value)
            for key, value in field_diffs["outcome"].value_counts(dropna=False).sort_index().items()
        },
        "status_counts": {
            key: int(value)
            for key, value in field_diffs["status"].value_counts(dropna=False).sort_index().items()
        },
        "field_outcome_counts": [],
    }
    grouped = (
        field_diffs.groupby(["field", "outcome"], dropna=False)
        .size()
        .reset_index(name="count")
        .sort_values(["field", "outcome"], kind="stable")
    )
    for _, row in grouped.iterrows():
        summary["field_outcome_counts"].append(
            {
                "field": row["field"],
                "outcome": row["outcome"],
                "count": int(row["count"]),
            }
        )
    return summary


def _material_diff_rows(field_diffs: pd.DataFrame, *, max_rows: int) -> list[dict[str, Any]]:
    if field_diffs.empty:
        return []

    material = field_diffs.copy()
    mask = material["outcome"] != "exact_match"
    review_only_diff = (material["status"] == "review_only") & (
        material["truth_value"] != material["agent_value"]
    )
    material = material[mask | review_only_diff]
    if material.empty:
        return []

    material = material.sort_values(["pk", "field"], kind="stable").head(max_rows)
    return _to_json_records(material)


def _preview_csv(df: pd.DataFrame | None, rows: int) -> str | None:
    if df is None or df.empty:
        return None
    return df.head(rows).to_csv(index=False)


def _to_json_records(df: pd.DataFrame, max_rows: int | None = None) -> list[dict[str, Any]]:
    if df.empty:
        return []
    view = df if max_rows is None else df.head(max_rows)
    records = view.to_dict(orient="records")
    return [{key: _json_safe(value) for key, value in row.items()} for row in records]


def _json_safe(value: Any) -> Any:
    if pd.isna(value):
        return None
    return value


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing judge-review artifact: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing judge-review artifact: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _expect_mapping(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be an object.")
    return dict(value)


def _expect_list(value: Any, path: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{path} must be an array.")
    return value


def _expect_string(
    value: Any,
    path: str,
    *,
    enum: set[str] | None = None,
    const: str | None = None,
) -> str:
    if not isinstance(value, str) or value.strip() == "":
        raise ValueError(f"{path} must be a non-empty string.")
    if const is not None and value != const:
        raise ValueError(f"{path} must equal {const!r}.")
    if enum is not None and value not in enum:
        raise ValueError(f"{path} must be one of {sorted(enum)!r}.")
    return value


def _expect_pattern(value: Any, path: str, pattern: re.Pattern[str]) -> str:
    text = _expect_string(value, path)
    if pattern.fullmatch(text) is None:
        raise ValueError(f"{path} must match pattern {pattern.pattern!r}.")
    return text


def _expect_string_list(
    value: Any,
    path: str,
    *,
    enum: set[str] | None = None,
) -> list[str]:
    items = _expect_list(value, path)
    result: list[str] = []
    for index, item in enumerate(items):
        result.append(_expect_string(item, f"{path}[{index}]", enum=enum))
    return result


def _expect_bool(value: Any, path: str, *, const: bool | None = None) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{path} must be a boolean.")
    if const is not None and value is not const:
        raise ValueError(f"{path} must equal {const!r}.")
    return value


def _expect_int(value: Any, path: str, *, minimum: int | None = None) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{path} must be an integer.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{path} must be >= {minimum}.")
    return value


def _expect_number(
    value: Any,
    path: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{path} must be a number.")
    numeric = float(value)
    if minimum is not None and numeric < minimum:
        raise ValueError(f"{path} must be >= {minimum}.")
    if maximum is not None and numeric > maximum:
        raise ValueError(f"{path} must be <= {maximum}.")
    return numeric


def _validate_keys(
    obj: Mapping[str, Any],
    *,
    path: str,
    required: set[str],
) -> None:
    keys = set(obj)
    missing = sorted(required - keys)
    extra = sorted(keys - required)
    if missing:
        raise ValueError(f"{path} is missing required keys: {missing}.")
    if extra:
        raise ValueError(f"{path} contains unsupported keys: {extra}.")


__all__ = [
    "DEFAULT_MAX_DIFF_ROWS",
    "DEFAULT_PREVIEW_ROWS",
    "JUDGE_REVIEW_SYSTEM_PROMPT",
    "JudgeReviewRequest",
    "JudgeReviewResponder",
    "SCHEMA_VERSION",
    "build_judge_review_request",
    "build_judge_review_schema",
    "render_judge_review_prompt",
    "run_judge_review",
    "validate_judge_review",
    "write_judge_review",
]
