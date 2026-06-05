from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from src.utils.config import resolve_from_root


@dataclass(frozen=True)
class MedicationTerminologyPolicy:
    classification_hint: str = ""
    accepted_alternate_codes: str = ""


@lru_cache(maxsize=8)
def load_medication_terminology_policy(
    path: str | Path = "configs/eval/drug_terminology_policy.yaml",
) -> dict[tuple[str, str], MedicationTerminologyPolicy]:
    config_path = resolve_from_root(path)
    if not config_path.exists():
        return {}

    with config_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}

    lookup: dict[tuple[str, str], MedicationTerminologyPolicy] = {}
    by_standard_code = payload.get("by_standard_code") or {}
    for standard_code, entry in by_standard_code.items():
        standard_code_text = str(standard_code or "").strip()
        if not standard_code_text:
            continue
        by_relationship = entry.get("by_relationship_type") or {}
        for relationship_type, policy in by_relationship.items():
            relationship_text = str(relationship_type or "").strip()
            if not relationship_text:
                continue
            accepted_codes = policy.get("accepted_alternate_codes") or []
            accepted_text = ",".join(
                str(code).strip() for code in accepted_codes if str(code).strip()
            )
            lookup[(standard_code_text, relationship_text)] = MedicationTerminologyPolicy(
                classification_hint=str(policy.get("classification_hint", "") or "").strip(),
                accepted_alternate_codes=accepted_text,
            )
    return lookup


def resolve_medication_terminology_policy(
    *,
    standard_code: str,
    relationship_type: str,
    path: str | Path = "configs/eval/drug_terminology_policy.yaml",
) -> MedicationTerminologyPolicy:
    lookup = load_medication_terminology_policy(path)
    return lookup.get(
        (str(standard_code or "").strip(), str(relationship_type or "").strip()),
        MedicationTerminologyPolicy(),
    )


__all__ = [
    "MedicationTerminologyPolicy",
    "load_medication_terminology_policy",
    "resolve_medication_terminology_policy",
]
