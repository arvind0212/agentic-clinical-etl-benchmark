"""Architecture C runner."""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.agent.arch_c.finalizer import build_table_contract, semantic_output_path
from src.agent.arch_c.prompts import render_system_prompt_c, render_user_prompt_c
from src.agent.arch_c.sandbox import DockerSandbox
from src.agent.arch_c.tools import (
    FinalizeState,
    append_jsonl,
    build_tool_handler,
    build_tool_specs,
)
from src.agent.arch_c.validator import validate_output
from src.agent.llm_client import (
    ToolPolicyError,
    call_llm_react_loop,
    create_client,
    load_env,
    resolve_model_deployment,
)
from src.agent.runner import (
    _BENCHMARK_FK_SOURCES,
    _collect_unique_values,
    _find_table_pair,
    _load_target_schema,
    _read_concept_offset,
    _write_concept_offset,
)
from src.agent.sampler import select_diverse_rows
from src.agent.usage import LLMUsageCollector
from src.utils.config import project_root, resolve_from_root

logger = logging.getLogger(__name__)


def run_single_table_arch_c(
    source_csv: Path,
    target_table: str,
    output_dir: Path,
    *,
    target_schemas_path: Path | None = None,
    seed: int = 42,
    n_samples: int = 10,
    model: str | None = None,
    concept_id_offset: int | None = None,
    benchmark_run_id: str | None = None,
    canonical_root: str | Path | None = None,
    max_tool_calls: int = 40,
    wall_clock_s: int = 900,
    arch_c_tool_profile: str = "full",
    sandbox_image: str = "arch-c-sandbox:0.1",
    sandbox_factory: Any | None = None,
    tavily_client: Any | None = None,
    umls_client: Any | None = None,
    rxnav_client: Any | None = None,
    usage_collector: LLMUsageCollector | None = None,
) -> dict[str, Any]:
    load_env()
    client = create_client()
    deployment = resolve_model_deployment(model)
    target_fields = _load_target_schema(target_schemas_path, target_table)
    pair = _find_table_pair(target_table)
    table_contract = build_table_contract(
        target_table=target_table,
        target_schema=target_fields,
    )

    source_df = pd.read_csv(source_csv, dtype=str)
    _assert_source_key_availability(source_df, table_contract["required_source_keys"], source_csv)
    sample_df = select_diverse_rows(source_df, n=n_samples, seed=seed)
    unique_values = _collect_unique_values(source_df, pair.get("terminology_fields", []))
    pk_fields = [pair["pk_field"]]
    fk_fields = [fk["target_field"] for fk in pair["fk_config"]]
    type_concept_fields = list(pair.get("type_concept_ids", {}).keys())

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _clean_arch_c_output(output_dir, target_table)
    workspace_root = output_dir / "_workspace"
    if workspace_root.exists():
        shutil.rmtree(workspace_root)

    input_dir = workspace_root / "input"
    scratch_dir = workspace_root / "scratch"
    benchmark_reference_dir = input_dir / "reference" / "benchmark"
    target_reference_dir = input_dir / "reference" / "omop"
    source_dir = input_dir / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    benchmark_reference_dir.mkdir(parents=True, exist_ok=True)
    target_reference_dir.mkdir(parents=True, exist_ok=True)

    copied_source = source_dir / source_csv.name
    shutil.copy2(source_csv, copied_source)
    schema_path = (
        target_schemas_path
        or project_root() / "configs" / "generator" / "target_schemas.yaml"
    )
    shutil.copy2(schema_path, target_reference_dir / "target_schemas.yaml")
    _materialize_benchmark_references(
        source_df=source_df,
        pair=pair,
        benchmark_reference_dir=benchmark_reference_dir,
        benchmark_run_id=benchmark_run_id,
        canonical_root=canonical_root,
    )

    if concept_id_offset is None:
        concept_id_offset = _read_concept_offset(output_dir)

    finalize_flag = FinalizeState()
    trace_path = output_dir / "command_trace.jsonl"
    terminology_trace_path = output_dir / "terminology_evidence.jsonl"

    sandbox_cls = sandbox_factory or DockerSandbox
    sandbox = sandbox_cls(
        input_dir=input_dir,
        scratch_dir=scratch_dir,
        output_dir=output_dir,
        image=sandbox_image,
    )
    started = time.monotonic()
    try:
        sandbox.start()
        tools = build_tool_specs(target_table, tool_profile=arch_c_tool_profile)
        tool_handler = build_tool_handler(
            target_table,
            sandbox=sandbox,
            output_dir=output_dir,
            benchmark_reference_dir=benchmark_reference_dir,
            concept_id_offset=concept_id_offset,
            azure_openai_client=client,
            azure_openai_deployment=deployment,
            tavily_client=tavily_client,
            umls_client=umls_client,
            rxnav_client=rxnav_client,
            finalize_flag=finalize_flag,
        )
        user_prompt = render_user_prompt_c(
            target_table=target_table,
            target_fields=target_fields,
            source_columns=list(source_df.columns),
            sample_csv=sample_df.to_csv(index=False),
            row_count=len(source_df),
            source_rel_path=f"input/source/{copied_source.name}",
            target_schema_rel_path="input/reference/omop/target_schemas.yaml",
            benchmark_reference_rel_dir="input/reference/benchmark",
            concept_hint=pair["concept_hint"],
            mapping_guidance=pair.get("mapping_guidance"),
            pk_fields=pk_fields,
            fk_fields=fk_fields,
            type_concept_fields=type_concept_fields,
            unique_values=unique_values,
            concept_id_offset=concept_id_offset,
            seed=seed,
            table_contract=table_contract,
            tool_profile=arch_c_tool_profile,
        )
        traces, finalize_payload, exit_reason = call_llm_react_loop(
            client,
            render_system_prompt_c(
                target_table=target_table,
                tool_profile=arch_c_tool_profile,
            ),
            user_prompt,
            deployment,
            tools=tools,
            tool_handler=tool_handler,
            max_tool_calls=max_tool_calls,
            wall_clock_s=wall_clock_s,
            trace_callback=lambda row: append_jsonl(trace_path, row),
            usage_collector=usage_collector,
            call_kind="arch_c_react_loop",
        )
    finally:
        sandbox.stop()

    _write_terminology_trace(terminology_trace_path, traces)
    if not finalize_flag.finalized:
        raise ToolPolicyError(
            f"Architecture C did not finalize successfully (exit_reason={exit_reason})."
        )

    validator_result = validate_output(
        target_table=target_table,
        output_dir=output_dir,
        benchmark_reference_dir=benchmark_reference_dir,
    )
    if validator_result["status"] != "ok":
        raise ToolPolicyError("Architecture C final validator failed after finalize().")

    if not any(trace.get("tool_name") == "python" for trace in traces):
        raise ToolPolicyError("Architecture C requires at least one python tool call.")

    target_path = output_dir / f"{target_table}.csv"
    semantic_path = semantic_output_path(output_dir, target_table)
    spec_path = output_dir / "mapping_specs" / f"{target_table}_spec.json"
    concept_path = output_dir / "concept.csv"
    transform_script_path = output_dir / "transform_script.py"
    spec_payload = json.loads(spec_path.read_text(encoding="utf-8"))
    concept_entries = spec_payload.get("concept_entries", [])
    if concept_path.exists():
        concept_df = pd.read_csv(concept_path, dtype=str, keep_default_na=False)
        if not concept_df.empty and "concept_id" in concept_df.columns:
            numeric = pd.to_numeric(concept_df["concept_id"], errors="coerce").dropna()
            if not numeric.empty:
                _write_concept_offset(output_dir, int(numeric.max()) + 1)
    target_rows = len(pd.read_csv(target_path, dtype=str, keep_default_na=False))
    summary = {
        "architecture": "c",
        "target_table": target_table,
        "source_file": str(source_csv),
        "semantic_file": str(semantic_path),
        "target_file": str(target_path),
        "concept_file": str(concept_path),
        "spec_file": str(spec_path),
        "transform_script_file": str(transform_script_path),
        "command_trace_file": str(trace_path),
        "source_rows": len(source_df),
        "target_rows": target_rows,
        "concept_entries": len(concept_entries) if isinstance(concept_entries, list) else 0,
        "tool_call_count": len(traces),
        "arch_c_tool_profile": arch_c_tool_profile,
        "wall_clock_s": round(time.monotonic() - started, 3),
        "finalize_status": finalize_payload.get("status", "unknown")
        if isinstance(finalize_payload, dict)
        else "unknown",
        "validator_passed": True,
        "validator_findings_count": len(validator_result["findings"]),
        "container_image": sandbox_image,
        "container_image_digest": getattr(sandbox, "image_digest", None),
    }
    if terminology_trace_path.exists():
        summary["terminology_trace_file"] = str(terminology_trace_path)
    return summary


def _clean_arch_c_output(output_dir: Path, target_table: str) -> None:
    for path in (
        output_dir / f"{target_table}.csv",
        semantic_output_path(output_dir, target_table),
        output_dir / "concept.csv",
        output_dir / "transform_script.py",
        output_dir / "command_trace.jsonl",
        output_dir / "terminology_evidence.jsonl",
        output_dir / "mapping_specs" / f"{target_table}_spec.json",
    ):
        if path.exists():
            path.unlink()


def _assert_source_key_availability(
    source_df: pd.DataFrame,
    required_source_keys: list[str],
    source_csv: Path,
) -> None:
    missing = [field for field in required_source_keys if field not in source_df.columns]
    if missing:
        raise ValueError(
            f"Architecture C requires source-key columns for deterministic finalization. "
            f"Missing from {source_csv}: {missing}"
        )


def _materialize_benchmark_references(
    *,
    source_df: pd.DataFrame,
    pair: dict[str, Any],
    benchmark_reference_dir: Path,
    benchmark_run_id: str | None,
    canonical_root: str | Path | None,
) -> None:
    needed_keys = {fk.get("surrogate_map_key", fk["source_field"]) for fk in pair["fk_config"]}
    if benchmark_run_id:
        canonical_dir = resolve_from_root(canonical_root or "data/canonical") / benchmark_run_id
        for map_key in needed_keys:
            source = _BENCHMARK_FK_SOURCES.get(map_key)
            if source is None:
                continue
            file_name, _ = source
            src_path = canonical_dir / file_name
            if not src_path.exists():
                raise FileNotFoundError(f"Missing benchmark reference table: {src_path}")
            shutil.copy2(src_path, benchmark_reference_dir / file_name)
        return

    if "patient_id" in needed_keys and "patient_id" in source_df.columns:
        patient_df = (
            source_df.loc[:, ["patient_id"]]
            .drop_duplicates()
            .sort_values("patient_id", kind="mergesort")
        )
        patient_df.to_csv(benchmark_reference_dir / "canonical_patient.csv", index=False)
    if "encounter_id" in needed_keys and "encounter_id" in source_df.columns:
        columns = ["encounter_id"]
        if "patient_id" in source_df.columns:
            columns.append("patient_id")
        encounter_df = (
            source_df.loc[:, columns]
            .drop_duplicates(subset=["encounter_id"])
            .sort_values("encounter_id", kind="mergesort")
        )
        encounter_df.to_csv(benchmark_reference_dir / "canonical_encounter.csv", index=False)


def _write_terminology_trace(path: Path, traces: list[dict[str, Any]]) -> None:
    terminology_tools = {
        "search_loinc_candidates",
        "get_loinc_candidate_evidence",
        "resolve_rxnorm_candidates",
    }
    filtered = [trace for trace in traces if trace.get("tool_name") in terminology_tools]
    if not filtered:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for trace in filtered:
            json.dump(trace, handle, sort_keys=True)
            handle.write("\n")
