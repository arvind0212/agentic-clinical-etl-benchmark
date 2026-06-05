import os
from pathlib import Path

import pytest

from src.cli.generate_synthea import run_synthea
from src.utils.config import synthea_override_properties


@pytest.mark.slow
def test_synthea_runner_creates_csvs(tmp_path: Path) -> None:
    if os.environ.get("RUN_SYNTHEA_SLOW_TESTS") != "1":
        pytest.skip("Set RUN_SYNTHEA_SLOW_TESTS=1 to enable Synthea integration test.")

    output_dir = tmp_path / "synthea"
    run_synthea(
        population=5,
        seed=42,
        modules=["asthma", "hypertension"],
        config_file=synthea_override_properties(),
        output_dir=output_dir,
        years_of_history=5,
    )

    csv_dir = output_dir / "csv"
    assert (csv_dir / "patients.csv").exists()
    assert (csv_dir / "encounters.csv").exists()
