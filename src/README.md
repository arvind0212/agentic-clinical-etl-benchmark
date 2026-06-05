# Source layout

- `fabricator/`: synthetic canonical event generator
- `agent/`: Architecture A ETL runner plus explicit Architecture B grounded terminology-tool path
- `vocab/`: concept pools and terminology helpers
- `perturb/`: cumulative heterogeneity operators (`L1`-`L5` implemented)
- `export/`: OMOP/PCORnet exporters
- `ground_truth/`: mapping and provenance artifacts
- `eval/`: benchmark/evaluation helpers (still thin on `main`)
- `io/`: CSV read/write and validation utilities
- `cli/`: command-line interfaces
- `utils/`: shared helpers (seed, logging, configs)
