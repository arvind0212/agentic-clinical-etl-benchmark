# Architecture C

`src.agent.arch_c` contains the sandboxed single-agent workspace runner for the
Architecture C prototype.

In thesis terms, Architecture C is the executable-transform benchmark path:

- input: one noisy source clinical table
- target: one OMOP CDM table
- agent role: write and run deterministic transformation code plus review artifacts
- harness role: finalize surrogate IDs / fixed constants and keep scoring aligned
  with Architectures A and B

The goal is not open-ended data wrangling. It is reproducible, auditable
single-table OMOP standardization under the same saved-run evaluator contract used
across the benchmark.

The package boundary is:

- `sandbox.py`: container lifecycle and workspace file access
- `tools.py`: OpenAI tool specs and dispatch
- `validator.py`: artifact validation over `output/`
- `runner.py`: end-to-end orchestration
