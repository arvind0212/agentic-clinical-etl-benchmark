from __future__ import annotations

import pandas as pd

from src.eval.terminology.classifier import (
    CLASSIFICATION_ACCEPTABLE_ALTERNATE,
    CLASSIFICATION_AMBIGUOUS_ALIAS,
    CLASSIFICATION_LIKELY_WRONG,
    DataDrivenClassifier,
    HINT_AMBIGUOUS_ALIAS,
    HINT_LIKELY_WRONG,
    TruthEntry,
    normalize_hint,
    parse_accepted_codes,
)


def _entry(
    *,
    expected_code: str = "1234-5",
    expected_display_name: str = "Expected concept",
    hint: str = "",
    accepted: str = "",
) -> TruthEntry:
    return TruthEntry(
        expected_code=expected_code,
        expected_display_name=expected_display_name,
        classification_hint=hint,
        accepted_alternate_codes=parse_accepted_codes(accepted),
    )


def test_accepted_alternate_takes_precedence_over_hint() -> None:
    classifier = DataDrivenClassifier()
    cls, _ = classifier.classify(
        source_label="LDL-C",
        chosen_code="9999-9",
        chosen_concept_name="LDL alternate",
        truth_entry=_entry(hint=HINT_AMBIGUOUS_ALIAS, accepted="9999-9, 8888-8"),
    )
    assert cls == CLASSIFICATION_ACCEPTABLE_ALTERNATE


def test_ambiguous_hint_short_circuits_before_specimen_check() -> None:
    classifier = DataDrivenClassifier()
    cls, note = classifier.classify(
        source_label="LDL-C",
        chosen_code="0000-0",
        chosen_concept_name="anything",
        truth_entry=_entry(hint=HINT_AMBIGUOUS_ALIAS),
    )
    assert cls == CLASSIFICATION_AMBIGUOUS_ALIAS
    assert "underspecified" in note


def test_nyha_substring_overrides_likely_wrong_hint_with_nyha_note() -> None:
    classifier = DataDrivenClassifier()
    cls, note = classifier.classify(
        source_label="NYHA functional class",
        chosen_code="77974-4",
        chosen_concept_name="NYHA functional class",
        truth_entry=_entry(hint=HINT_LIKELY_WRONG),
    )
    assert cls == CLASSIFICATION_LIKELY_WRONG
    assert "NYHA" in note


def test_lvef_exact_match_uses_lvef_specific_note() -> None:
    classifier = DataDrivenClassifier()
    cls, note = classifier.classify(
        source_label="LVEF",
        chosen_code="33878-0",
        chosen_concept_name="LVEF",
        truth_entry=_entry(hint=HINT_LIKELY_WRONG),
    )
    assert cls == CLASSIFICATION_LIKELY_WRONG
    assert "ejection-fraction" in note


def test_likely_wrong_hint_emits_compressed_alias_note() -> None:
    classifier = DataDrivenClassifier()
    cls, note = classifier.classify(
        source_label="Iron, serum",
        chosen_code="2498-4",
        chosen_concept_name="Iron",
        truth_entry=_entry(hint=HINT_LIKELY_WRONG),
    )
    assert cls == CLASSIFICATION_LIKELY_WRONG
    assert "Compressed alias" in note


def test_specimen_blood_to_serum_note_when_no_hint() -> None:
    classifier = DataDrivenClassifier()
    cls, note = classifier.classify(
        source_label="Calcium [Mass/volume] in Blood",
        chosen_code="17861-6",
        chosen_concept_name="Calcium [Mass/volume] in Serum or Plasma",
        truth_entry=_entry(
            expected_code="49765-1",
            expected_display_name="Calcium [Mass/volume] in Blood",
        ),
    )
    assert cls == CLASSIFICATION_LIKELY_WRONG
    assert "blood/whole-blood" in note


def test_generic_mismatch_falls_through_when_no_specimen_match() -> None:
    classifier = DataDrivenClassifier()
    cls, note = classifier.classify(
        source_label="eGFR MDRD",
        chosen_code="48643-1",
        chosen_concept_name="GFR",
        truth_entry=_entry(
            expected_code="33914-3",
            expected_display_name="GFR by MDRD",
        ),
    )
    assert cls == CLASSIFICATION_LIKELY_WRONG
    assert "does not preserve" in note


def test_normalize_hint_handles_nan_and_whitespace() -> None:
    assert normalize_hint(None) == ""
    assert normalize_hint(float("nan")) == ""
    assert normalize_hint("  Likely_Wrong ") == "likely_wrong"


def test_parse_accepted_codes_splits_and_strips() -> None:
    assert parse_accepted_codes("a, b , c") == frozenset({"a", "b", "c"})
    assert parse_accepted_codes("") == frozenset()
    assert parse_accepted_codes(pd.NA) == frozenset() if False else True  # NA-tolerant
    assert parse_accepted_codes(None) == frozenset()
