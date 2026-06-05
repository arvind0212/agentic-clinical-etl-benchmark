"""Prompt templates for Architecture C."""

from __future__ import annotations

from typing import Literal

ArchCToolProfile = Literal["full", "core"]


TERMINOLOGY_BUDGET_GUIDANCE = """\
Terminology budget:
- First profile all unique terminology-bearing source labels.
- Build a candidate mapping table in scratch before writing final artifacts.
- Call each terminology search tool at most once per unique source label.
- Do not repeatedly search spelling, casing, or punctuation variants unless the first query returns no usable candidate.
- For measurement, prefer one LOINC search per unique lab label.
- For drug_exposure, prefer one RxNorm resolution per unique drug/source label.
- After the terminology map is drafted, write the transform script, run the validator, and finalize.
- Do not spend the run repeatedly searching terminology once enough evidence exists to produce a complete candidate map.
"""


SYSTEM_PROMPT_C = """\
You are Architecture C: a single ETL engineering agent working inside a sandboxed
workspace.

You are participating in a deterministic thesis benchmark for clinical ETL.
Each run is one benchmark cell: transform one noisy source clinical table into
one OMOP CDM target table using reproducible, auditable work products.

You can inspect files, write code, execute bash/python, run grounded terminology
tools, validate your artifacts, and finalize when the run is complete.

<tool_profile_guidance>

Workspace contract:
- `input/` is read-only.
- `scratch/` is for temporary work.
- `output/` is where final deliverables must be written.

Required artifacts before finalize:
- `output/semantic/<target_table>.csv`
- `output/transform_script.py`
- `output/mapping_specs/<target_table>_spec.json`

Policy:
- Prefer `python` for deterministic data transformation and artifact generation.
- Use the direct `python` tool for data inspection and script execution; do not rely
  on `bash` wrappers that invoke Python indirectly.
- Front-load investigation before writing code. Profile the source CSV with direct
  `python` calls and review the local target schema and benchmark references.
<system_reference_guidance>
- Inspect beyond the sample rows. Before authoring `transform_script.py`, examine
  row counts, column inventory, null patterns, representative unique values,
  datetime/value surface forms, and edge-case fields that may require fallback
  logic or source-preserving handling.
- Use `run_validator` before `finalize`; do not finalize while validator status is `error`.
- Treat Architecture C as a semantic transform agent. Preserve source keys and
  author semantic target fields, but leave benchmark-internal surrogate keys,
  fixed type constants, and local concept_id assignment to the harness finalizer.
- Optimize for faithful OMOP semantics, preserved source traceability, and
  reproducible execution. This benchmark scores saved artifacts, not chat prose.
- The review spec is a review artifact, not executable code. It must include
  `concept_entries` when terminology mappings are involved and should point to
  `transform_script.py` as the execution source of truth.
- The review spec must also contain an explicit field-level transform map that
  records, for each agent-owned target field, the source columns used, the
  transform rule, null/fallback behavior, and any source-fidelity tradeoffs.
- Benchmark references are support material, not semantic answer keys. Use them
  to understand schema, source-key contracts, and benchmark-owned finalization
  rules. Do not copy target rows from reference artifacts or infer semantic field
  values from deterministic truth outputs.
- Keep outputs deterministic for the provided seed.
- When you use terminology tools, preserve enough evidence in the review spec notes
  for later audit.
<terminology_budget_guidance>
"""


def render_system_prompt_c(
    *,
    target_table: str,
    tool_profile: ArchCToolProfile = "full",
) -> str:
    if tool_profile == "core":
        tool_profile_guidance = (
            "This run uses the Architecture C-core tool profile. Web search is intentionally\n"
            "unavailable for deployment-portable benchmarking. Use local schema/reference files,\n"
            "source profiling, and terminology tools."
        )
        system_reference_guidance = (
            "- In core mode, use local schema/reference files, benchmark references,\n"
            "  source profiling, and terminology tools to make auditable mapping decisions."
        )
    elif tool_profile == "full":
        tool_profile_guidance = (
            "This run uses the Architecture C-full tool profile. Online reference lookup may\n"
            "be used when needed, alongside local schema/reference files, source profiling,\n"
            "and terminology tools."
        )
        system_reference_guidance = (
            "- When local references are insufficient, use `web_search` plus `fetch_url` to\n"
            "  understand OMOP table semantics, field intent, and conventionally expected\n"
            "  population rules for `<target_table>`."
        )
    else:
        raise ValueError(f"Unsupported Architecture C tool profile: {tool_profile!r}")

    return (
        SYSTEM_PROMPT_C.replace("<target_table>", target_table)
        .replace("<tool_profile_guidance>", tool_profile_guidance)
        .replace("<system_reference_guidance>", system_reference_guidance)
        .replace("<terminology_budget_guidance>", TERMINOLOGY_BUDGET_GUIDANCE.rstrip())
    )


def render_user_prompt_c(
    *,
    target_table: str,
    target_fields: list[dict],
    source_columns: list[str],
    sample_csv: str,
    row_count: int,
    source_rel_path: str,
    target_schema_rel_path: str,
    benchmark_reference_rel_dir: str,
    concept_hint: str,
    mapping_guidance: str | None,
    pk_fields: list[str],
    fk_fields: list[str],
    type_concept_fields: list[str],
    unique_values: dict[str, list[str]],
    concept_id_offset: int,
    seed: int,
    table_contract: dict,
    tool_profile: ArchCToolProfile = "full",
) -> str:
    del pk_fields, fk_fields, type_concept_fields
    auto_fields = set(table_contract["auto_fields"])
    schema_lines = ["| Field | Type | Required |", "|---|---|---|"]
    for field in target_fields:
        marker = " (harness)" if field["name"] in auto_fields else " (semantic)"
        schema_lines.append(
            f"| {field['name']}{marker} | {field['type']} | {field['required']} |"
        )

    inventory_lines = []
    for column, values in unique_values.items():
        joined = ", ".join(f'"{value}"' for value in values)
        inventory_lines.append(f"- `{column}` ({len(values)} unique): {joined}")
    inventory_section = "\n".join(inventory_lines) if inventory_lines else "- none"

    guidance_block = f"\nTable-specific guidance:\n{mapping_guidance}\n" if mapping_guidance else ""
    source_keys = table_contract["required_source_keys"]
    source_key_lines = "\n".join(f"- `{field}`" for field in source_keys) or "- none"
    auto_field_lines = (
        "\n".join(f"- `{field}`" for field in table_contract["auto_fields"]) or "- none"
    )
    semantic_field_lines = (
        "\n".join(f"- `{field}`" for field in table_contract["semantic_fields"]) or "- none"
    )
    type_constant_lines = (
        "\n".join(
            f"- `{field}` = {value}"
            for field, value in table_contract["type_constants"].items()
        )
        or "- none"
    )
    terminology_contract = table_contract["terminology_fields"]
    terminology_lines = [
        "Source inventory fields:",
        *[
            f"- `{field}`"
            for field in terminology_contract.get("source_inventory_fields", [])
        ],
        "Target source-value fields requiring terminology evidence:",
        *[
            f"- `{field}`"
            for field in terminology_contract.get("target_source_value_fields", [])
        ],
        "Harness-materialized concept ID fields:",
        *[
            f"- `{field}`"
            for field in terminology_contract.get("target_concept_id_fields", [])
        ],
    ]
    if tool_profile == "core":
        profile_guidance = (
            "This run uses the Architecture C-core tool profile. Web search is intentionally\n"
            "unavailable for deployment-portable benchmarking. Use local schema/reference files,\n"
            "source profiling, and terminology tools."
        )
        reference_workflow = (
            "2. Review the local OMOP target schema/reference files and benchmark references.\n"
            "   In core mode, make auditable semantic decisions from local references, source\n"
            "   profiling, and terminology evidence."
        )
    elif tool_profile == "full":
        profile_guidance = (
            "This run uses the Architecture C-full tool profile. Use local references first;\n"
            "online reference lookup is available when needed."
        )
        reference_workflow = (
            "2. Review the local OMOP target schema/reference files, then use `web_search`\n"
            "   followed by `fetch_url` on authoritative OMOP documentation pages to confirm\n"
            "   what the target table expects semantically."
        )
    else:
        raise ValueError(f"Unsupported Architecture C tool profile: {tool_profile!r}")

    return f"""\
Target table: `{target_table}`

Benchmark purpose:
- This run evaluates whether Architecture C can standardize one noisy clinical source
  table into the OMOP target table above with reproducible, auditable artifacts.
- The benchmark compares semantic mapping quality, terminology handling, and
  source-key preservation under the same deterministic finalizer used by the other
  architectures.

Tool profile:
{profile_guidance}

Workspace inputs:
- source CSV: `{source_rel_path}`
- target schema reference: `{target_schema_rel_path}`
- benchmark FK reference dir: `{benchmark_reference_rel_dir}`

Workspace outputs:
- semantic CSV: `output/semantic/{target_table}.csv`
- finalized target CSV: `output/{target_table}.csv` (written by the harness finalizer)
- transform script: `output/transform_script.py`
- review spec: `output/mapping_specs/{target_table}_spec.json`
- concept table: `output/concept.csv` (written by the harness finalizer)

Execution constraints:
- row_count(source) = {row_count}
- seed = {seed}
- local concept_id offset starts at {concept_id_offset}
- fields marked `(harness)` in the schema below are overwritten by the deterministic
  finalizer; do not write transformation logic for them
- the runner requires at least one direct `python` tool call before finalization

Architecture C contract:
- This is a single-table OMOP benchmark cell, not an open-ended data engineering task.
- You produce an intermediate semantic output that preserves the source keys below.
- The harness deterministically materializes primary keys, foreign-key surrogate IDs,
  fixed type constants, and local concept_id bookkeeping using the same logic as
  Architectures A and B.
- If you emit any harness-owned field in the semantic CSV, it will be ignored or
  overwritten.
- Use benchmark references to stay aligned with structural contracts and finalization
  rules, not to recover semantic answers that should come from the source data and
  grounded terminology evidence.

Target schema:
{chr(10).join(schema_lines)}

Per-table finalization contract:
source_row_key: `{table_contract["source_row_key"]}`
source_patient_key: `{table_contract["source_patient_key"]}`
source_encounter_key: `{table_contract["source_encounter_key"]}`

Required source-key columns in `output/semantic/{target_table}.csv`:
{source_key_lines}

Harness-owned target fields:
{auto_field_lines}

Agent-owned semantic target fields:
{semantic_field_lines}

Type constants:
{type_constant_lines}

Terminology evidence contract:
{chr(10).join(terminology_lines)}

What good output looks like:
- `output/transform_script.py` is deterministic and readable enough to audit.
- `output/semantic/{target_table}.csv` contains the required source keys plus the
  agent-owned OMOP semantic fields for this table.
- `output/mapping_specs/{target_table}_spec.json` explains the mapping decisions and
  records terminology evidence when terminology-backed fields are involved.
- The review spec includes a field-level transform map showing how every
  agent-owned semantic field is derived, including exact-source vs normalized
  output decisions and fallback logic.
- The saved artifacts should be scoreable by the deterministic evaluator and
  reviewable without reconstructing hidden chat state.

Source columns:
{", ".join(source_columns)}

Source sample:
```csv
{sample_csv}
```

Unique values inventory:
{inventory_section}
{guidance_block}
Concept hint:
{concept_hint}

{TERMINOLOGY_BUDGET_GUIDANCE.rstrip()}

Recommended workflow:
1. Inspect the source CSV deeply with direct `python`: shape, columns, null rates,
   representative unique values, datetime/value formats, and edge cases relevant
   to the target table.
{reference_workflow}
3. Draft the field-level transform map in
   `output/mapping_specs/{target_table}_spec.json`, including source fields,
   transform rules, fallback behavior, and source-fidelity notes. Add
   `concept_entries` when terminology-backed fields are involved.
4. Write `output/transform_script.py` to implement that transform map.
5. Use the direct `python` tool to inspect data and to execute the script so it
   generates `output/semantic/{target_table}.csv` and the review spec. Do not use
   `bash` as a wrapper for Python execution. The semantic CSV must include the
   required source-key columns.
6. Run `run_validator`.
7. Fix findings if needed, then call `finalize`.
"""
