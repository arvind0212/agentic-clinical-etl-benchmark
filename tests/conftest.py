from __future__ import annotations

from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def canonical_schema_path(project_root: Path) -> Path:
    return project_root / "configs" / "generator" / "canonical_schema.yaml"


@pytest.fixture(scope="session")
def canonical_schema(canonical_schema_path: Path) -> dict:
    import yaml

    with canonical_schema_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


@pytest.fixture(scope="session")
def synthea_fixture_dir(project_root: Path) -> Path:
    return project_root / "tests" / "fixtures" / "synthea-small"


@pytest.fixture()
def load_synthea_csv(synthea_fixture_dir: Path):
    import pandas as pd

    def _load(filename: str) -> pd.DataFrame:
        # Fixtures are stored under tests/fixtures/synthea-small/csv/.
        path = synthea_fixture_dir / "csv" / filename
        if not path.exists():
            # Backwards-compatible fallback for callers passing "csv/<file>".
            path = synthea_fixture_dir / filename
        return pd.read_csv(path)

    return _load
