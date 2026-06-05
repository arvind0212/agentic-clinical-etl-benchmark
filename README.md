# Benchmarking Agentic Clinical ETL Under Cumulative Heterogeneity

**A synthetic-only evaluation of LLM architectures for OMOP standardisation.**

> **Research artifact for a master's thesis — not production clinical software.**
> Published for reproducibility and reuse of the benchmark, not as a maintained,
> general-purpose clinical ETL framework. All data is synthetic; no real patient
> data is used or required.

This repository contains the implementation behind the master's thesis
*"Benchmarking Agentic Clinical ETL Under Cumulative Heterogeneity: A
Synthetic-Only Evaluation of LLM Architectures for OMOP Standardisation"*
(Degree Project in Biostatistics and Data Science, Department of Medical
Epidemiology and Biostatistics, Karolinska Institutet), carried out in
collaboration with Arkus AI.

## What the thesis investigates

Clinical studies routinely require electronic-health-record extracts to be
transformed into common data models such as **OMOP**. A transformed table can
look structurally valid while still losing clinical meaning — through incorrect
units, timestamps, medication instructions, or terminology mappings. Clinical
ETL is therefore a **semantic-preservation** task, not a column-renaming
exercise: a syntactically valid OMOP row is still wrong if a lab value is paired
with the wrong unit, a local test alias is mapped to the wrong LOINC concept, or
a medication *order* is interpreted as an *administration*.

The thesis asks whether **LLM agents** can preserve that meaning during
laboratory and medication ETL, and — crucially — how to *evaluate* that claim
rigorously. It does so with a fully synthetic, deterministic benchmark where the
correct OMOP output is known in advance, so an agent's work can be scored
exactly, including its failures, cost, and tool use, not just its successes.

### How the benchmark works

1. **Generate** synthetic patients, labs, and medications with
   [Synthea](https://github.com/synthetichealth/synthea).
2. **Canonicalise** them into one canonical schema (labs + meds), enriched with
   config-driven clinical context, and emit **deterministic OMOP target truth**
   plus ground-truth schema/term/transform maps.
3. **Inject heterogeneity** as five *cumulative, recoverable* layers
   (**L1–L5**): representation, schema contract, terminology, unit/value, and
   temporal drift — producing realistic "messy" source extracts whose correct
   answer is still known.
4. **Run an agent** to standardise the messy source back to OMOP.
5. **Score** the output against ground truth along semantic axes (measurement
   unit/value, drug dose/route/timing, terminology, temporal, integrity) with a
   deterministic scorer plus an audit-only judge review.

### The three agent architectures compared

| | Architecture | Capability |
|---|---|---|
| **A** | Schema-reasoning agent | reasons over schema + examples only |
| **B** | Terminology-assisted agent | adds grounded LOINC/RxNorm terminology tools |
| **C** | Workspace agent | sandboxed executor: inspects files, runs validation, finalises |

Two model deployments — **GPT-5.4** and **Kimi-K2.6** — are evaluated on the
`measurement` and `drug_exposure` OMOP targets.

### Headline finding (bounded)

The workspace agent (C) was highest or tied-highest on accepted accuracy for the
terminology-bearing targets after documented clinically-equivalent
transformations — reaching the accepted-score ceiling on `measurement` and
~91.4–91.5% accepted accuracy on `drug_exposure` — **but** added capability also
introduced rate-limit, tool-policy, token-use, and runtime burdens that
success-only accuracy would hide. Architecture A was the most reliable to
complete. The results are evidence about this synthetic benchmark; they **do
not** establish readiness for unsupervised use on real patient data.

## Repository layout

| Path        | Contents                                                        |
|-------------|-----------------------------------------------------------------|
| `src/`      | library code (fabricator, agent, perturb, export, eval, cli, …) |
| `tests/`    | unit + integration tests and committed fixtures                 |
| `configs/`  | generation, perturbation, and exporter configuration            |

See `src/README.md` for a per-module breakdown. Generated data is written under
a `data/` run directory at runtime and is **not** versioned.

### Module ↔ thesis mapping

| Module                | Thesis role                                                |
|-----------------------|------------------------------------------------------------|
| `src/fabricator/`     | synthetic canonical data generation + enrichment           |
| `src/ground_truth/`   | deterministic ground-truth schema/term/transform maps      |
| `src/perturb/`        | `L1`–`L5` cumulative heterogeneity injection               |
| `src/export/`         | OMOP (and comparator PCORnet) target exporters             |
| `src/agent/`          | agent architectures A / B / C                              |
| `src/eval/`           | deterministic scoring, semantic axes, judge review         |
| `src/cli/`            | reproducible command-line entrypoints                      |

## Installation

Requires **Python 3.12+**. Use a virtual environment:

```bash
python -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
```

This installs everything needed to **generate, canonicalise, perturb, export,
and evaluate** — all of which run locally and offline with **no API keys**. The
LLM-agent stages need additional configuration (see below).

## Quick start (CLI flow)

```bash
# 1. Generate raw Synthea CSVs
.venv/bin/python -m src.cli.generate_synthea

# 2. Convert to canonical tables + ground-truth artifacts
.venv/bin/python -m src.cli.make_canonical

# 3. Apply cumulative heterogeneity layers (standalone noisy dataset)
.venv/bin/python -m src.cli.make_noisy_dataset

# 4. Export canonical tables to OMOP and PCORnet targets
.venv/bin/python -m src.cli.export_targets
```

Each CLI exposes `--help` for its options. The accompanying thesis describes the
benchmark design in full.

## Running the agents and reproducing results

The data pipeline above is deterministic given a fixed seed and the committed
configs. To run an agent end to end and score it:

1. Generate and canonicalise a run (steps 1–2), or use the committed fixtures
   under `tests/fixtures/` for a small deterministic sample.
2. Produce the noisy source extracts (step 3) for the layers under study.
3. Run an agent architecture (`src/agent/`) over the source — this step needs
   the external services below.
4. Score the saved output with the evaluation package (`src/eval/`).

Generated datasets and saved agent traces are **not** shipped (they are large
and reproducible); the code, configs, ground-truth logic, and fixtures needed to
regenerate them are included.

## External dependencies and assumptions

The data pipeline runs **offline with no credentials**. Only the **agent**
stages need external services:

- **LLM endpoint — Azure only.** The client (`src/agent/llm_client.py`) targets
  **Azure AI Foundry / Azure OpenAI** via the `openai` SDK's `AzureOpenAI`
  class, reading `AZURE_FOUNDRY_*` / `AZURE_OPENAI_*` variables from `.env`
  (see `.env.example`). No keys are bundled. It is **not** provider-agnostic —
  using vanilla OpenAI, Anthropic, or a local model requires editing
  `llm_client.py`.
- **Synthea** (Java) — raw synthetic data generation.
- **Docker** — the sandboxed execution path for Architecture C.
- **Terminology services** — UMLS (Architecture B grounding, `UMLS_API_KEY`)
  and RxNav, with a local cache directory.
- **Web search** (Tavily) for the search-enabled Architecture C path.
- **Pricing config** — token-cost accounting in `src/eval/cost.py` reflects
  model prices at the time of the study; update for current rates.

## Artifact boundary (honest caveats)

This is credible, tested research code with deliberate boundaries:

- Some benchmark-specific contracts are hardcoded (notably table/agent wiring in
  `src/agent/runner.py`); fine for the benchmark, **not** a stable library API.
- Architecture C (`src/agent/arch_c/`) is orchestration-heavy by necessity.
- The agent and evaluation paths assume the external services above; treat them
  as configurable integration points, not guarantees.

## Tests

```bash
.venv/bin/python -m pytest        # 504 passing; slow Synthea test skipped by default
.venv/bin/python -m ruff check src/
```

## Citation

If you use this benchmark, please cite the thesis — see `CITATION.cff`.

## License

Released under the [MIT License](LICENSE).
