from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_from_root(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return project_root() / candidate


def vendor_synthea_dir() -> Path:
    return project_root() / "vendor" / "synthea"


def synthea_run_script() -> Path:
    script_name = "run_synthea.bat" if os.name == "nt" else "run_synthea"
    return vendor_synthea_dir() / script_name


def synthea_override_properties() -> Path:
    return project_root() / "configs" / "generator" / "synthea-override.properties"
