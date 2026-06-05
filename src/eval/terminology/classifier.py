from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

CLASSIFICATION_LIKELY_WRONG = "likely_wrong"
CLASSIFICATION_ACCEPTABLE_ALTERNATE = "acceptable_alternate"
CLASSIFICATION_AMBIGUOUS_ALIAS = "ambiguous_alias"

HINT_AMBIGUOUS_ALIAS = "ambiguous_alias"
HINT_LIKELY_WRONG = "likely_wrong"
HINT_ACCEPTABLE_ALTERNATE = "acceptable_alternate"


@dataclass(frozen=True)
class TruthEntry:
    expected_code: str
    expected_display_name: str
    classification_hint: str = ""
    accepted_alternate_codes: frozenset[str] = field(default_factory=frozenset)


def parse_accepted_codes(raw: Any) -> frozenset[str]:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return frozenset()
    text = str(raw).strip()
    if not text:
        return frozenset()
    return frozenset(part.strip() for part in text.split(",") if part.strip())


def normalize_hint(raw: Any) -> str:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    return str(raw).strip().lower()


class DataDrivenClassifier:
    """Classifies a (source_label, chosen_code) pair using truth-map hints.

    Bucket memberships (`ambiguous_alias` / `likely_wrong` / `acceptable_alternate`)
    are sourced from the truth map's `classification_hint` and
    `accepted_alternate_codes` columns rather than hardcoded sets.

    NYHA substring, LVEF exact-match, and serum/plasma/blood specimen-mismatch
    behavior remain in this classifier as code: they encode cross-row semantics
    that are not naturally expressible per row in the truth map.
    """

    def classify(
        self,
        *,
        source_label: str,
        chosen_code: str,
        chosen_concept_name: str,
        truth_entry: TruthEntry,
    ) -> tuple[str, str]:
        normalized_label = source_label.strip().lower()
        chosen_name = (chosen_concept_name or "").strip()
        expected_code = truth_entry.expected_code
        expected_name = (truth_entry.expected_display_name or "").strip()

        if chosen_code and chosen_code in truth_entry.accepted_alternate_codes:
            return (
                CLASSIFICATION_ACCEPTABLE_ALTERNATE,
                "Allowlisted acceptable alternate terminology choice.",
            )

        if truth_entry.classification_hint == HINT_AMBIGUOUS_ALIAS:
            return (
                CLASSIFICATION_AMBIGUOUS_ALIAS,
                "Source alias is realistic but underspecified for deterministic exact-code review.",
            )

        if "nyha" in normalized_label:
            return (
                CLASSIFICATION_LIKELY_WRONG,
                "NYHA labels should resolve to NYHA-specific LOINC concepts.",
            )

        if normalized_label == "lvef":
            return (
                CLASSIFICATION_LIKELY_WRONG,
                "LVEF should resolve to an ejection-fraction concept, not a generic flow measurement.",
            )

        if truth_entry.classification_hint == HINT_LIKELY_WRONG:
            return (
                CLASSIFICATION_LIKELY_WRONG,
                "Compressed alias is specific enough to support a more precise LOINC resolution.",
            )

        specimen_note = _specimen_mismatch_note(
            source_label=source_label,
            chosen_concept_name=chosen_name,
            expected_display_name=expected_name,
        )
        if specimen_note is not None:
            return CLASSIFICATION_LIKELY_WRONG, specimen_note

        if chosen_code != expected_code:
            return (
                CLASSIFICATION_LIKELY_WRONG,
                "Chosen terminology does not preserve the reviewed source semantics.",
            )

        return CLASSIFICATION_LIKELY_WRONG, "Unexpected terminology mismatch."


def _specimen_mismatch_note(
    *,
    source_label: str,
    chosen_concept_name: str,
    expected_display_name: str,
) -> str | None:
    label_lower = source_label.lower()
    chosen_lower = chosen_concept_name.lower()
    expected_lower = expected_display_name.lower()

    source_wb = any(token in label_lower for token in ("wb", "whole blood", " blood"))
    source_serum = "serum" in label_lower or "plasma" in label_lower
    chosen_wb = "blood" in chosen_lower
    chosen_serum = "serum" in chosen_lower or "plasma" in chosen_lower
    expected_wb = "blood" in expected_lower
    expected_serum = "serum" in expected_lower or "plasma" in expected_lower

    if source_wb and expected_wb and chosen_serum:
        return "Source alias preserves a blood/whole-blood cue, but the chosen concept collapses it to serum/plasma."
    if source_serum and expected_serum and chosen_wb:
        return "Source alias preserves a serum/plasma cue, but the chosen concept collapses it to blood."
    return None


__all__ = [
    "CLASSIFICATION_ACCEPTABLE_ALTERNATE",
    "CLASSIFICATION_AMBIGUOUS_ALIAS",
    "CLASSIFICATION_LIKELY_WRONG",
    "DataDrivenClassifier",
    "HINT_ACCEPTABLE_ALTERNATE",
    "HINT_AMBIGUOUS_ALIAS",
    "HINT_LIKELY_WRONG",
    "TruthEntry",
    "normalize_hint",
    "parse_accepted_codes",
]
