# Synthea small fixtures

Generate committed fixtures with a small, deterministic Synthea run:

```bash
python -m src.cli.generate_synthea --population 20 --seed 42 \
  --modules asthma,hypertension,metabolic_syndrome_disease,metabolic_syndrome_care \
  --years-of-history 5 --output-dir tests/fixtures/synthea-small
```

Expected output CSVs are under `tests/fixtures/synthea-small/csv/`.

This repo keeps only a minimal subset of Synthea CSVs as committed fixtures:

- `patients.csv`
- `encounters.csv`
- `observations.csv`
- `medications.csv`
- `conditions.csv` (retained for later phases; Phase 2 ignores it)
