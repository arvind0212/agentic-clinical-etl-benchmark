"""Prompt templates for the LLM-based ETL agent."""

from __future__ import annotations

SYSTEM_PROMPT = """\
You are an expert clinical data ETL engineer. Your task is to map source CSV \
columns to an OMOP CDM target table.

You will receive:
1. The target OMOP table schema (field names, types, required flag)
2. A sample of source CSV rows (diverse samples for noise detection)
3. The full list of source column names and unique values for key fields
4. Total row count in the source

You must output ONLY valid JSON matching this schema:
{
  "null_sentinels": ["--", "NA", ...],
  "column_mappings": [
    {
      "target_field": "<OMOP field name>",
      "source_fields": ["<source column(s) used>"],
      "reasoning": "<brief explanation of the transformation>",
      "code": "<pandas expression>"
    }
  ],
  "concept_entries": [
    {
      "concept_name": "<human-readable name>",
      "vocabulary_id": "<LOINC|RxNorm>",
      "concept_code": "<standard code>",
      "domain_id": "<Measurement|Drug>",
      "concept_class_id": "<Lab Test|Ingredient|Clinical Drug>"
    }
  ]
}

Rules for column_mappings:
- "code" must be a valid pandas expression where:
  - `s` = the source Series (for single source_field mappings)
  - `df` = the full source DataFrame
  - `pd` and `np` are available
- Each expression MUST return a pandas Series of the same length as the input \
DataFrame. Do NOT return scalars, lists, or numpy arrays.
- For multi-field mappings, use `df["col_name"]` syntax instead of `s`
- Handle type conversions explicitly (e.g., str to int, decimal comma to float)
- Handle date format conversions (e.g., dd/mm/yyyy to yyyy-mm-dd)
- All categorical value mappings MUST be case-insensitive: always normalize with \
.str.lower() or .str.upper() before .map()
- Do NOT map PK fields (like person_id, measurement_id) — the executor handles those
- Do NOT map FK fields (like person_id in measurement, visit_occurrence_id) — \
the executor handles those
- Do NOT map *_type_concept_id fields — the executor provides these constants

Rules for *_concept_id and *_source_value fields:
- For low-cardinality OMOP domain fields such as demographic or visit concept \
IDs, infer the appropriate standard OMOP concept_id integer directly from the \
corresponding source value text/code.
- For terminology-heavy domains such as LOINC lab tests and RxNorm medications, \
set the target *_concept_id field to integer 0 and put the standard terminology \
code in the corresponding *_source_value field so the executor can link it to \
concept_entries.
- Source-value fields usually preserve the source-system value or identifier \
that supports traceability. Do not put a standard concept code in a \
*_source_value field unless the table-specific guidance says that field is used \
as a terminology-code bridge.

Rules for null_sentinels:
- List ALL string values in the source that represent missing data
- These will be globally replaced with NaN before your code runs

Principles for mapping decisions:
- Fidelity over normalization. When a target field accepts free text, preserve \
the source text verbatim. Do not rewrite, reformat, or canonicalize free-text \
fields just because they look normalizable. Rely on the target schema's type \
and description to decide whether a transformation is actually required.
- Null is a valid answer for nullable target fields. If the source has no \
value for a nullable target field, emit null. Do not derive, copy, or \
paraphrase a value from an adjacent field to fill a nullable target.
- Identify derived fields. Before finalizing, review each target field and \
check whether it is a direct projection of a single source field or a \
function of multiple source fields (for example, an end date that equals a \
start date plus a duration). When the target's semantics imply a derivation, \
emit the derivation expression rather than a naive projection.

Rules for concept_entries:
- Include one entry for EVERY distinct concept in the source data, not just \
those visible in sample rows. Use the unique values inventory to identify ALL \
distinct values.
- Use your medical knowledge to assign correct standard codes:
  - Lab tests: LOINC codes (e.g., "4548-4" for Hemoglobin A1c)
  - Medications: RxNorm codes that preserve the specificity of the source wording;
    if the source term is ingredient-like, use an ingredient code, but if it
    includes product detail such as strength, form, route, or brand, keep that
    product-level specificity when possible
- concept_code must be the actual standard code string

Output ONLY the JSON object. No markdown fences, no explanation text.\
"""


ARCHITECTURE_B_SYSTEM_PROMPT = SYSTEM_PROMPT + """

Architecture B terminology policy:
- For `measurement` terminology, you MUST use the provided LOINC/UMLS tools before
  emitting any LOINC concept_entries or standard-code mappings.
- For `drug_exposure` terminology, you MUST use the provided RxNorm tools before
  emitting any RxNorm concept_entries or standard-code mappings.
- Do NOT guess LOINC or RxNorm codes from memory when those tools are available.
- For `measurement`, treat lab names as possible site-style aliases:
  - first query the raw source label exactly as written
  - if the raw label is abbreviated or returns weak/no matches, query one conservative expansion
  - preserve explicit specimen, method, assay, and population cues when expanding
  - examples: `WB` means `whole blood`; `serum` stays `serum`; do not invent unsupported qualifiers
- For `measurement`, ground every distinct source lab-name surface from the terminology inventory.
- If tool evidence is ambiguous or incomplete, make a best-effort grounded guess:
  - prefer the candidate that best matches the tool evidence plus the source wording
  - explain that choice briefly in the mapping reasoning
  - only emit null when the tools return no plausible candidate at all
- Keep all other mapping behavior schema-first and deterministic-executor compatible.
"""


def render_user_prompt(
    *,
    target_table: str,
    target_fields: list[dict],
    sample_csv: str,
    source_columns: list[str],
    row_count: int,
    concept_hint: str,
    mapping_guidance: str | None = None,
    pk_fields: list[str] | None = None,
    fk_fields: list[str] | None = None,
    type_concept_fields: list[str] | None = None,
    unique_values: dict[str, list[str]] | None = None,
    model_name: str | None = None,
) -> str:
    """Render the user prompt with schema, sample data, and metadata."""
    # Build schema table
    schema_lines = ["| Field | Type | Required |", "|---|---|---|"]
    skip_fields = set(pk_fields or []) | set(fk_fields or []) | set(type_concept_fields or [])
    for f in target_fields:
        marker = " (SKIP-auto)" if f["name"] in skip_fields else ""
        schema_lines.append(f"| {f['name']}{marker} | {f['type']} | {f['required']} |")
    schema_table = "\n".join(schema_lines)

    # Build unique values inventory
    uv_lines = []
    if unique_values:
        uv_lines.append("### Unique Values Inventory")
        uv_lines.append(
            "These are ALL distinct values for key source fields. "
            "You must generate concept_entries for every value listed here, "
            "not just those in sample rows."
        )
        for col, vals in unique_values.items():
            vals_str = ", ".join(f'"{v}"' for v in vals)
            uv_lines.append(f"- **{col}** ({len(vals)} unique): {vals_str}")
    uv_section = "\n".join(uv_lines)
    guidance_section = (
        f"\n### Table-Specific Guidance\n{mapping_guidance}\n"
        if mapping_guidance
        else ""
    )
    model_section = _render_model_specific_prompt_section(
        target_table=target_table,
        model_name=model_name,
    )

    return f"""\
## Target Table: {target_table}

### Target Schema
{schema_table}

Fields marked (SKIP-auto) are handled by the executor — do NOT include them in column_mappings.

### Source Columns
{', '.join(source_columns)}

### Source Data Sample ({row_count} total rows, showing diverse samples)
```csv
{sample_csv}
```

{uv_section}
{guidance_section}
{model_section}

### Concept Hint
{concept_hint}

Analyze the sample data carefully. Look for:
- Null sentinel values (strings representing missing data)
- Date formats (especially dd/mm/yyyy vs yyyy-mm-dd)
- Decimal comma notation (e.g., "7,5" instead of "7.5")
- Boolean representations (Y/N, T/F, Yes/No)
- Any column renaming or value transformations needed

Remember:
- For low-cardinality OMOP concept fields, output the OMOP concept_id integer directly.
- For LOINC/RxNorm terminology bridge fields, set *_concept_id to 0 and put the standard code in the corresponding *_source_value field.
- Preserve source-system identifiers/text in source-value fields unless table-specific guidance says otherwise.
- Use case-insensitive normalization (.str.lower()) for all categorical mappings
- Each code expression must return a Series of length {row_count}
- Generate concept_entries for ALL unique values, not just sample rows

Output your mapping as a single JSON object.\
"""


def render_architecture_b_user_prompt(
    *,
    target_table: str,
    target_fields: list[dict],
    sample_csv: str,
    source_columns: list[str],
    row_count: int,
    concept_hint: str,
    mapping_guidance: str | None = None,
    pk_fields: list[str] | None = None,
    fk_fields: list[str] | None = None,
    type_concept_fields: list[str] | None = None,
    unique_values: dict[str, list[str]] | None = None,
    model_name: str | None = None,
) -> str:
    """Render the Architecture B prompt extension.

    Architecture B keeps the same mapping-spec contract as Architecture A, but
    terminology choices for labs and medications must be grounded through tool use.
    """
    base_prompt = render_user_prompt(
        target_table=target_table,
        target_fields=target_fields,
        sample_csv=sample_csv,
        source_columns=source_columns,
        row_count=row_count,
        concept_hint=concept_hint,
        mapping_guidance=mapping_guidance,
        pk_fields=pk_fields,
        fk_fields=fk_fields,
        type_concept_fields=type_concept_fields,
        unique_values=unique_values,
        model_name=model_name,
    )
    return (
        base_prompt
        + "\n\n### Architecture B Requirements\n"
        + "- Use the terminology tools for LOINC/RxNorm resolution when applicable.\n"
        + "- Treat tool output as the evidence source for terminology decisions.\n"
        + "- For measurement lab names, query the raw source label first and use at most one conservative normalized expansion when needed.\n"
        + "- Preserve specimen, method, assay, and population cues when expanding compressed lab aliases.\n"
        + "- If multiple candidates remain plausible after tool use, make the best grounded guess rather than abstaining.\n"
        + "- Final output must still be a single JSON mapping spec matching the contract above.\n"
        + _render_architecture_b_model_section(target_table=target_table, model_name=model_name)
    )


def _render_model_specific_prompt_section(*, target_table: str, model_name: str | None) -> str:
    if not _is_kimi_model(model_name):
        return ""
    lines = [
        "### Kimi Executor Contract",
        "- Every `code` value must be exactly one eval-compatible pandas expression.",
        "- Do not use assignment statements, helper variables, semicolons, or multi-line code inside `code`.",
        "- Write inline expressions such as `df['a'].combine_first(df['b'])`, not `x = ...; y = ...; x.combine_first(y)`.",
        "- For split date/time inputs, build the full expression inline with `pd.to_datetime(...)` and finish with `.dt.date` only when the target field is a date.",
        "- For parsed range bounds, use a single chained expression such as `df['reference_range_text'].str.split(...).str[0]...` rather than assigning `parts = ...` first.",
        "- Before calling `pd.to_timedelta(..., unit=...)` on text-like numeric columns such as `days_supply`, coerce inline with `pd.to_numeric(..., errors='coerce')` and only then convert to timedeltas.",
    ]
    if target_table == "person":
        lines.append(
            "- Keep `race_concept_id` and `ethnicity_concept_id` at `0` for this benchmark; preserve source race text in `race_source_value` instead of inferring standard race concepts."
        )
    if target_table == "drug_exposure":
        lines.append(
            "- Preserve explicit route cues in `route_source_value` when they appear in `sig`, route text, or medication wording; do not blank the route if the source surface contains `ORAL`, `Inhalation`, or similar cues."
        )
    return "\n" + "\n".join(lines) + "\n"


def _render_architecture_b_model_section(*, target_table: str, model_name: str | None) -> str:
    if not _is_kimi_model(model_name):
        return ""
    lines = ["\n### Kimi Architecture B Tooling"]
    if target_table == "measurement":
        lines.extend(
            [
                "- Work from the terminology inventory and cover each distinct lab surface systematically.",
                "- Use at most one raw-label search plus one conservative reformulation per distinct lab surface before choosing candidates.",
                "- Do not repeat the same normalized search query once you already have results for it.",
                "- Call evidence only for the candidate(s) you are actually deciding between, then move on to the next distinct lab surface.",
            ]
        )
    if target_table == "drug_exposure":
        lines.extend(
            [
                "- Resolve each distinct medication surface once from the inventory and reuse that grounded decision in the final mapping spec.",
                "- Preserve route and product detail from the source surface; do not drop them after the RxNorm decision.",
            ]
        )
    return "\n" + "\n".join(lines) + "\n"


def _is_kimi_model(model_name: str | None) -> bool:
    return "kimi" in str(model_name or "").strip().lower()
