from __future__ import annotations

from src.agent.arch_c.finalizer import build_table_contract
from src.agent.arch_c.prompts import (
    SYSTEM_PROMPT_C,
    render_system_prompt_c,
    render_user_prompt_c,
)
from src.agent.prompts import (
    ARCHITECTURE_B_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    render_architecture_b_user_prompt,
    render_user_prompt,
)
from src.agent.runner import TABLE_PAIRS


def test_render_user_prompt_includes_table_specific_guidance_when_provided() -> None:
    prompt = render_user_prompt(
        target_table="measurement",
        target_fields=[{"name": "measurement_datetime", "type": "datetime", "required": True}],
        sample_csv="measurement_datetime\n2023-01-01T10:00:00Z\n",
        source_columns=["collection_datetime", "result_datetime"],
        row_count=1,
        concept_hint="Use LOINC.",
        mapping_guidance="Prefer collection_datetime over result_datetime.",
    )

    assert "### Table-Specific Guidance" in prompt
    assert "Prefer collection_datetime over result_datetime." in prompt


def test_architecture_b_system_prompt_prefers_grounded_guess_over_abstention() -> None:
    assert "best-effort grounded guess" in ARCHITECTURE_B_SYSTEM_PROMPT
    assert "abstain instead of guessing" not in ARCHITECTURE_B_SYSTEM_PROMPT


def test_render_architecture_b_user_prompt_includes_compressed_alias_guidance() -> None:
    prompt = render_architecture_b_user_prompt(
        target_table="measurement",
        target_fields=[{"name": "measurement_source_value", "type": "string", "required": False}],
        sample_csv="lab_name\nCO2 total, WB\n",
        source_columns=["lab_name"],
        row_count=1,
        concept_hint="Use LOINC.",
        unique_values={"lab_name": ["CO2 total, WB"]},
    )

    assert "query the raw source label first" in prompt
    assert "Preserve specimen, method, assay, and population cues" in prompt


def test_kimi_prompt_adds_single_expression_executor_contract() -> None:
    prompt = render_user_prompt(
        target_table="measurement",
        target_fields=[{"name": "measurement_datetime", "type": "datetime", "required": False}],
        sample_csv="collection_date,collection_time\n2024-01-01,10:00:00\n",
        source_columns=["collection_date", "collection_time"],
        row_count=1,
        concept_hint="Use LOINC.",
        model_name="Kimi-K2.6",
    )

    assert "### Kimi Executor Contract" in prompt
    assert "exactly one eval-compatible pandas expression" in prompt
    assert "Do not use assignment statements" in prompt
    assert "Before calling `pd.to_timedelta(..., unit=...)`" in prompt
    assert "pd.to_numeric(..., errors='coerce')" in prompt


def test_kimi_architecture_b_prompt_adds_inventory_tool_budget_guidance() -> None:
    prompt = render_architecture_b_user_prompt(
        target_table="measurement",
        target_fields=[{"name": "measurement_source_value", "type": "string", "required": False}],
        sample_csv="lab_name\nCO2 total, WB\n",
        source_columns=["lab_name"],
        row_count=1,
        concept_hint="Use LOINC.",
        unique_values={"lab_name": ["CO2 total, WB"]},
        model_name="Kimi-K2.6",
    )

    assert "### Kimi Architecture B Tooling" in prompt
    assert "Work from the terminology inventory" in prompt
    assert "Do not repeat the same normalized search query" in prompt


def test_prompt_contract_makes_gender_and_visit_direct_concept_tasks() -> None:
    assert "set all *_concept_id fields to integer 0" not in SYSTEM_PROMPT
    assert 'Gender: concept_code "M" or "F"' not in SYSTEM_PROMPT
    assert "Visit types: concept_code matching the visit type" not in SYSTEM_PROMPT
    assert "infer the appropriate standard OMOP concept_id integer directly" in SYSTEM_PROMPT

    person = next(pair for pair in TABLE_PAIRS if pair["target_table"] == "person")
    visit = next(pair for pair in TABLE_PAIRS if pair["target_table"] == "visit_occurrence")
    assert person["direct_concept_id_fields"] == ["gender_concept_id"]
    assert visit["direct_concept_id_fields"] == ["visit_concept_id"]


def test_person_prompt_preserves_source_values_without_answer_keys() -> None:
    person = next(pair for pair in TABLE_PAIRS if pair["target_table"] == "person")
    prompt = render_user_prompt(
        target_table="person",
        target_fields=[
            {"name": "gender_concept_id", "type": "integer", "required": True},
            {"name": "person_source_value", "type": "string", "required": False},
            {"name": "gender_source_value", "type": "string", "required": False},
        ],
        sample_csv="patient_id,sex\nPAT-1,M\n",
        source_columns=["patient_id", "sex"],
        row_count=1,
        concept_hint=person["concept_hint"],
        mapping_guidance=person["mapping_guidance"],
        unique_values={"sex": ["M", "F"]},
    )

    assert "For gender_concept_id, infer the standard OMOP Gender concept_id" in prompt
    assert "Preserve the source gender/sex surface in gender_source_value" in prompt
    assert "Preserve patient_id in person_source_value" in prompt
    assert "8507" not in prompt
    assert "8532" not in prompt


def test_visit_prompt_preserves_source_values_without_answer_keys() -> None:
    visit = next(pair for pair in TABLE_PAIRS if pair["target_table"] == "visit_occurrence")
    prompt = render_user_prompt(
        target_table="visit_occurrence",
        target_fields=[
            {"name": "visit_concept_id", "type": "integer", "required": True},
            {"name": "visit_source_value", "type": "string", "required": False},
        ],
        sample_csv="encounter_id,encounter_type\nENC-1,inpatient\n",
        source_columns=["encounter_id", "encounter_type"],
        row_count=1,
        concept_hint=visit["concept_hint"],
        mapping_guidance=visit["mapping_guidance"],
        unique_values={"encounter_type": ["inpatient", "outpatient"]},
    )

    assert "For visit_concept_id, infer the standard OMOP Visit concept_id" in prompt
    assert "Preserve the source encounter identifier in visit_source_value" in prompt
    assert "do not use visit_source_value for the OMOP concept code" in prompt
    assert "9201" not in prompt
    assert "9202" not in prompt


def test_measurement_and_drug_prompts_still_use_concept_entry_linking() -> None:
    measurement = next(pair for pair in TABLE_PAIRS if pair["target_table"] == "measurement")
    drug = next(pair for pair in TABLE_PAIRS if pair["target_table"] == "drug_exposure")

    assert "concept_entry per unique test_name" in measurement["concept_hint"]
    assert "Put the LOINC code in measurement_source_value" in measurement["concept_hint"]
    assert "concept_entries needed for the medication terms" in drug["concept_hint"]
    assert "Put the chosen RxNorm code in drug_source_value" in drug["concept_hint"]


def test_architecture_c_prompt_uses_semantic_finalizer_contract() -> None:
    target_fields = [
        {"name": "drug_exposure_id", "type": "integer", "required": True},
        {"name": "person_id", "type": "integer", "required": True},
        {"name": "drug_concept_id", "type": "integer", "required": True},
        {"name": "drug_exposure_start_date", "type": "date", "required": True},
        {"name": "drug_type_concept_id", "type": "integer", "required": True},
        {"name": "sig", "type": "string", "required": False},
        {"name": "drug_source_value", "type": "string", "required": False},
        {"name": "visit_occurrence_id", "type": "integer", "required": False},
    ]
    contract = build_table_contract(
        target_table="drug_exposure",
        target_schema=target_fields,
    )

    prompt = render_user_prompt_c(
        target_table="drug_exposure",
        target_fields=target_fields,
        source_columns=["med_order_id", "patient_id", "encounter_id", "drug_name"],
        sample_csv="med_order_id,patient_id,encounter_id,drug_name\nMEDO-1,PAT-1,ENC-1,Metformin\n",
        row_count=1,
        source_rel_path="input/source/drug.csv",
        target_schema_rel_path="input/reference/omop/target_schemas.yaml",
        benchmark_reference_rel_dir="input/reference/benchmark",
        concept_hint="Use RxNorm.",
        mapping_guidance=None,
        pk_fields=["drug_exposure_id"],
        fk_fields=["person_id", "visit_occurrence_id"],
        type_concept_fields=["drug_type_concept_id"],
        unique_values={"drug_name": ["Metformin"]},
        concept_id_offset=2_000_000_000,
        seed=42,
        table_contract=contract,
    )

    assert "semantic transform agent" in SYSTEM_PROMPT_C
    assert "deterministic thesis benchmark for clinical ETL" in SYSTEM_PROMPT_C
    assert "one benchmark cell" in SYSTEM_PROMPT_C
    assert "not semantic answer keys" in SYSTEM_PROMPT_C
    assert "output/semantic/drug_exposure.csv" in prompt
    assert "single-table OMOP benchmark cell" in prompt
    assert "Benchmark purpose:" in prompt
    assert "scoreable by the deterministic evaluator" in prompt
    assert "requires at least one direct `python` tool call" in prompt
    assert "Do not use\n   `bash` as a wrapper for Python execution" in prompt
    assert "use `web_search` plus `fetch_url`" in render_system_prompt_c(
        target_table="drug_exposure",
        tool_profile="full",
    )
    assert "Inspect the source CSV deeply with direct `python`" in prompt
    assert "use `web_search`\n   followed by `fetch_url` on authoritative OMOP documentation pages" in prompt
    assert "Draft the field-level transform map" in prompt
    assert "field-level transform map showing how every\n  agent-owned semantic field is derived" in prompt
    assert "source_row_key: `med_order_id`" in prompt
    assert "- `drug_exposure_id`" in prompt
    assert "- `person_id`" in prompt
    assert "- `visit_occurrence_id`" in prompt
    assert "- `drug_type_concept_id` = 32838" in prompt
    assert "- `sig`" in prompt
    assert "- `drug_source_value`" in prompt
    assert "it will be ignored or\n  overwritten" in prompt


def test_architecture_c_core_prompt_excludes_web_recommendations() -> None:
    target_fields = [
        {"name": "measurement_id", "type": "integer", "required": True},
        {"name": "person_id", "type": "integer", "required": True},
        {"name": "measurement_concept_id", "type": "integer", "required": True},
        {"name": "measurement_date", "type": "date", "required": True},
        {"name": "measurement_source_value", "type": "string", "required": False},
    ]
    contract = build_table_contract(
        target_table="measurement",
        target_schema=target_fields,
    )

    system_prompt = render_system_prompt_c(
        target_table="measurement",
        tool_profile="core",
    )
    user_prompt = render_user_prompt_c(
        target_table="measurement",
        target_fields=target_fields,
        source_columns=["lab_result_id", "patient_id", "encounter_id", "test_name"],
        sample_csv="lab_result_id,patient_id,encounter_id,test_name\nLABR-1,PAT-1,ENC-1,A1c\n",
        row_count=1,
        source_rel_path="input/source/lab.csv",
        target_schema_rel_path="input/reference/omop/target_schemas.yaml",
        benchmark_reference_rel_dir="input/reference/benchmark",
        concept_hint="Use LOINC.",
        mapping_guidance=None,
        pk_fields=["measurement_id"],
        fk_fields=["person_id"],
        type_concept_fields=[],
        unique_values={"test_name": ["A1c"]},
        concept_id_offset=2_000_000_000,
        seed=42,
        table_contract=contract,
        tool_profile="core",
    )

    combined = f"{system_prompt}\n{user_prompt}"
    assert "`web_search`" not in combined
    assert "`fetch_url`" not in combined
    assert "Architecture C-core tool profile" in combined
    assert "deployment-portable benchmarking" in combined
    assert "Terminology budget:" in combined
    assert "Call each terminology search tool at most once per unique source label" in combined
