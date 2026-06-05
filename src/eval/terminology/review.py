from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.eval.terminology.classifier import (
    CLASSIFICATION_ACCEPTABLE_ALTERNATE,
    CLASSIFICATION_AMBIGUOUS_ALIAS,
    CLASSIFICATION_LIKELY_WRONG,
    DataDrivenClassifier,
    TruthEntry,
    normalize_hint,
    parse_accepted_codes,
)
from src.utils.config import resolve_from_root

__all__ = [
    "CLASSIFICATION_ACCEPTABLE_ALTERNATE",
    "CLASSIFICATION_AMBIGUOUS_ALIAS",
    "CLASSIFICATION_LIKELY_WRONG",
    "ReviewChannel",
    "build_terminology_review",
    "write_terminology_review",
]


@dataclass(frozen=True)
class ReviewChannel:
    source_field: str
    source_value_type: str
    relationship_types: tuple[str, ...] = ()
    match_policy: str = "row_specific"


@dataclass(frozen=True)
class TruthRecord:
    source_field: str
    source_value_type: str
    relationship_type: str
    canonical_code_field: str
    canonical_local_code: str
    truth_entry: TruthEntry


def build_terminology_review(
    *,
    agent_df: pd.DataFrame,
    canonical_source_df: pd.DataFrame,
    source_file: str | Path,
    benchmark_run_id: str,
    ground_truth_root: str | Path | None = None,
    spec_file: str | Path | None = None,
    pk_field: str,
    source_id_field: str,
    source_table: str,
    chosen_code_field: str,
    item_type: str,
    review_channels: list[ReviewChannel],
) -> dict[str, Any]:
    source_path = Path(source_file)
    source_df = pd.read_csv(source_path, dtype=str, keep_default_na=False)
    available_channels = [
        channel for channel in review_channels if channel.source_field in source_df.columns
    ]
    if not available_channels:
        raise ValueError(
            "Terminology review requires at least one configured source field "
            f"to exist in {source_path}."
        )

    canonical_rows = canonical_source_df.copy()
    canonical_rows[source_id_field] = canonical_rows[source_id_field].astype("string").str.strip()
    canonical_rows[pk_field] = pd.to_numeric(canonical_rows[pk_field], errors="coerce").astype(
        "Int64"
    )
    canonical_rows = canonical_rows.dropna(subset=[source_id_field, pk_field]).drop_duplicates(
        subset=[source_id_field],
        keep="first",
    )
    canonical_join = canonical_rows.rename(
        columns={
            column: _canonical_column_name(column)
            for column in canonical_rows.columns
            if column not in {source_id_field, pk_field}
        }
    )

    source_with_ids = source_df.merge(
        canonical_join,
        on=source_id_field,
        how="left",
        validate="many_to_one",
    )
    source_with_ids = source_with_ids.dropna(subset=[pk_field]).copy()
    source_with_ids[pk_field] = source_with_ids[pk_field].astype("Int64")

    agent_codes = agent_df.loc[:, [pk_field, chosen_code_field]].copy()
    agent_codes[pk_field] = pd.to_numeric(agent_codes[pk_field], errors="coerce").astype("Int64")
    agent_codes[chosen_code_field] = agent_codes[chosen_code_field].astype("string").str.strip()
    agent_codes = agent_codes.dropna(subset=[pk_field]).drop_duplicates(
        subset=[pk_field],
        keep="first",
    )

    truth_path, truth_map = _load_truth_map(
        source_path=source_path,
        benchmark_run_id=benchmark_run_id,
        ground_truth_root=ground_truth_root,
        source_table=source_table,
        item_type=item_type,
        review_channels=available_channels,
    )
    concept_name_map = _load_concept_name_map(spec_file)

    diff_rows: list[dict[str, Any]] = []
    reviewed_labels: set[tuple[str, str]] = set()
    label_has_mismatch: dict[tuple[str, str], bool] = {}

    for channel in available_channels:
        channel_df = source_with_ids.copy()
        channel_df["source_label"] = channel_df[channel.source_field].astype("string").str.strip()
        channel_df = channel_df[channel_df["source_label"].ne("")]
        if channel_df.empty:
            continue

        merged = channel_df.merge(
            agent_codes,
            on=pk_field,
            how="left",
            validate="many_to_one",
        )

        for row in merged.to_dict(orient="records"):
            label_text = _clean_text(row.get("source_label"))
            normalized_label = _normalize_label(label_text)
            truth_records = truth_map.get((channel.source_field, normalized_label), ())
            if not truth_records:
                continue

            label_key = (channel.source_field, normalized_label)
            reviewed_labels.add(label_key)
            label_has_mismatch.setdefault(label_key, False)

            applicable_truths = _select_truth_records(
                row=row,
                channel=channel,
                truth_records=truth_records,
            )
            chosen_code = _clean_text(row.get(chosen_code_field))
            if _is_exact_match(chosen_code, applicable_truths):
                continue

            label_has_mismatch[label_key] = True
            truth_record, classification, note = _classify_mismatch(
                source_label=label_text,
                chosen_code=chosen_code,
                chosen_concept_name=concept_name_map.get(chosen_code, ""),
                truth_records=applicable_truths,
                match_policy=channel.match_policy,
            )
            diff_rows.append(
                {
                    "source_field": truth_record.source_field,
                    "source_value_type": truth_record.source_value_type,
                    "relationship_type": truth_record.relationship_type,
                    "source_label": label_text,
                    "chosen_code": chosen_code,
                    "chosen_concept_name": concept_name_map.get(chosen_code, ""),
                    "expected_code": truth_record.truth_entry.expected_code,
                    "expected_display_name": truth_record.truth_entry.expected_display_name,
                    "classification": classification,
                    "affected_rows": 1,
                    "note": note,
                }
            )

    diffs_df = pd.DataFrame(
        diff_rows,
        columns=[
            "source_field",
            "source_value_type",
            "relationship_type",
            "source_label",
            "chosen_code",
            "chosen_concept_name",
            "expected_code",
            "expected_display_name",
            "classification",
            "affected_rows",
            "note",
        ],
    )
    if not diffs_df.empty:
        diffs_df = (
            diffs_df.groupby(
                [
                    "source_field",
                    "source_value_type",
                    "relationship_type",
                    "source_label",
                    "chosen_code",
                    "chosen_concept_name",
                    "expected_code",
                    "expected_display_name",
                    "classification",
                    "note",
                ],
                dropna=False,
                as_index=False,
            )["affected_rows"]
            .sum()
            .sort_values(
                ["classification", "source_field", "source_label", "chosen_code"],
                kind="stable",
            )
            .reset_index(drop=True)
        )

    classification_counts = {
        CLASSIFICATION_LIKELY_WRONG: 0,
        CLASSIFICATION_ACCEPTABLE_ALTERNATE: 0,
        CLASSIFICATION_AMBIGUOUS_ALIAS: 0,
    }
    if not diffs_df.empty:
        observed = diffs_df["classification"].value_counts().to_dict()
        for key in classification_counts:
            classification_counts[key] = int(observed.get(key, 0))

    exact_label_count = sum(1 for key in reviewed_labels if not label_has_mismatch.get(key, False))
    mismatched_label_count = len(reviewed_labels) - exact_label_count
    affected_rows_total = int(diffs_df["affected_rows"].sum()) if not diffs_df.empty else 0

    review = {
        "source_file": str(source_path),
        "truth_source": str(truth_path),
        "label_field": (
            available_channels[0].source_field if len(available_channels) == 1 else "<multiple>"
        ),
        "review_channels": [
            {
                "source_field": channel.source_field,
                "source_value_type": channel.source_value_type,
                "relationship_types": list(channel.relationship_types),
                "match_policy": channel.match_policy,
            }
            for channel in available_channels
        ],
        "reviewed_source_labels": len(reviewed_labels),
        "exact_source_labels": exact_label_count,
        "mismatched_source_labels": mismatched_label_count,
        "affected_rows_total": affected_rows_total,
        "classification_counts": classification_counts,
    }
    return {"review": review, "diffs": diffs_df}


def write_terminology_review(
    review_result: dict[str, Any],
    output_dir: str | Path,
) -> None:
    artifact_dir = Path(output_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    with (artifact_dir / "terminology_review.json").open("w", encoding="utf-8") as handle:
        json.dump(review_result["review"], handle, indent=2)
        handle.write("\n")

    review_result["diffs"].to_csv(artifact_dir / "terminology_diffs.csv", index=False)


def _load_truth_map(
    *,
    source_path: Path,
    benchmark_run_id: str,
    ground_truth_root: str | Path | None,
    source_table: str,
    item_type: str,
    review_channels: list[ReviewChannel],
) -> tuple[Path, dict[tuple[str, str], tuple[TruthRecord, ...]]]:
    scenario_truth_path = source_path.parent / "source_term_map.csv"
    if scenario_truth_path.exists():
        truth_df = pd.read_csv(scenario_truth_path, dtype=str, keep_default_na=False)
        lookup = _build_truth_lookup_from_source_term_map(
            truth_df=truth_df,
            source_table=source_table,
            review_channels=review_channels,
        )
        return scenario_truth_path, lookup

    truth_path = resolve_from_root(
        Path(ground_truth_root or "data/ground_truth") / benchmark_run_id / "term_map.csv"
    )
    truth_df = pd.read_csv(truth_path, dtype=str, keep_default_na=False)
    lookup = _build_truth_lookup_from_term_map(
        truth_df=truth_df,
        item_type=item_type,
        review_channels=review_channels,
    )
    return truth_path, lookup


def _build_truth_lookup_from_source_term_map(
    *,
    truth_df: pd.DataFrame,
    source_table: str,
    review_channels: list[ReviewChannel],
) -> dict[tuple[str, str], tuple[TruthRecord, ...]]:
    lookup: dict[tuple[str, str], list[TruthRecord]] = {}
    for channel in review_channels:
        filtered = truth_df[
            (truth_df["source_table"] == source_table)
            & (truth_df["source_field"] == channel.source_field)
            & (truth_df["source_value_type"] == channel.source_value_type)
        ].copy()
        if channel.relationship_types:
            filtered = filtered[filtered["relationship_type"].isin(channel.relationship_types)]
        for row in filtered.itertuples(index=False):
            normalized = _normalize_label(getattr(row, "source_value", ""))
            if not normalized:
                continue
            key = (channel.source_field, normalized)
            record = TruthRecord(
                source_field=channel.source_field,
                source_value_type=channel.source_value_type,
                relationship_type=_clean_text(getattr(row, "relationship_type", "")),
                canonical_code_field=_clean_text(getattr(row, "canonical_code_field", "")),
                canonical_local_code=_clean_text(getattr(row, "canonical_local_code", "")),
                truth_entry=TruthEntry(
                    expected_code=_clean_text(getattr(row, "standard_code", "")),
                    expected_display_name=_clean_text(getattr(row, "canonical_display_name", "")),
                    classification_hint=normalize_hint(getattr(row, "classification_hint", "")),
                    accepted_alternate_codes=parse_accepted_codes(
                        getattr(row, "accepted_alternate_codes", "")
                    ),
                ),
            )
            bucket = lookup.setdefault(key, [])
            if record not in bucket:
                bucket.append(record)
    return {key: tuple(records) for key, records in lookup.items()}


def _build_truth_lookup_from_term_map(
    *,
    truth_df: pd.DataFrame,
    item_type: str,
    review_channels: list[ReviewChannel],
) -> dict[tuple[str, str], tuple[TruthRecord, ...]]:
    filtered = truth_df[truth_df["item_type"] == item_type].copy()
    canonical_code_field = _default_canonical_code_field(item_type)
    lookup: dict[tuple[str, str], list[TruthRecord]] = {}
    for channel in review_channels:
        if channel.source_value_type == "code":
            source_column = "local_code"
        elif channel.source_field in {"drug_name", "medication", "lab_name", "test_name"}:
            source_column = "local_name"
        else:
            continue

        for row in filtered.itertuples(index=False):
            normalized = _normalize_label(getattr(row, source_column, ""))
            if not normalized:
                continue
            key = (channel.source_field, normalized)
            record = TruthRecord(
                source_field=channel.source_field,
                source_value_type=channel.source_value_type,
                relationship_type=(channel.relationship_types[0] if channel.relationship_types else ""),
                canonical_code_field=canonical_code_field,
                canonical_local_code=_clean_text(getattr(row, "local_code", "")),
                truth_entry=TruthEntry(
                    expected_code=_clean_text(getattr(row, "standard_code", "")),
                    expected_display_name=_clean_text(getattr(row, "local_name", "")),
                    classification_hint=normalize_hint(getattr(row, "classification_hint", "")),
                    accepted_alternate_codes=parse_accepted_codes(
                        getattr(row, "accepted_alternate_codes", "")
                    ),
                ),
            )
            bucket = lookup.setdefault(key, [])
            if record not in bucket:
                bucket.append(record)
    return {key: tuple(records) for key, records in lookup.items()}


def _load_concept_name_map(spec_file: str | Path | None) -> dict[str, str]:
    if spec_file is None:
        return {}
    spec_path = Path(spec_file)
    if not spec_path.exists():
        return {}
    payload = json.loads(spec_path.read_text(encoding="utf-8"))
    return {
        _clean_text(entry.get("concept_code")): _clean_text(entry.get("concept_name"))
        for entry in payload.get("concept_entries", [])
        if _clean_text(entry.get("concept_code"))
    }


_classifier = DataDrivenClassifier()
_CLASSIFICATION_PRIORITY = {
    CLASSIFICATION_ACCEPTABLE_ALTERNATE: 0,
    CLASSIFICATION_AMBIGUOUS_ALIAS: 1,
    CLASSIFICATION_LIKELY_WRONG: 2,
}


def _select_truth_records(
    *,
    row: dict[str, Any],
    channel: ReviewChannel,
    truth_records: tuple[TruthRecord, ...],
) -> tuple[TruthRecord, ...]:
    if channel.match_policy != "row_specific":
        return truth_records

    for canonical_code_field in {
        record.canonical_code_field for record in truth_records if record.canonical_code_field
    }:
        canonical_value = _clean_text(row.get(_canonical_column_name(canonical_code_field)))
        if not canonical_value:
            continue
        narrowed = tuple(
            record
            for record in truth_records
            if record.canonical_code_field == canonical_code_field
            and record.canonical_local_code == canonical_value
        )
        if narrowed:
            return narrowed
    return truth_records


def _is_exact_match(chosen_code: str, truth_records: tuple[TruthRecord, ...]) -> bool:
    return bool(chosen_code) and any(
        chosen_code == record.truth_entry.expected_code for record in truth_records
    )


def _classify_mismatch(
    *,
    source_label: str,
    chosen_code: str,
    chosen_concept_name: str,
    truth_records: tuple[TruthRecord, ...],
    match_policy: str,
) -> tuple[TruthRecord, str, str]:
    evaluations = [
        (
            record,
            *_classifier.classify(
                source_label=source_label,
                chosen_code=chosen_code,
                chosen_concept_name=chosen_concept_name,
                truth_entry=record.truth_entry,
            ),
        )
        for record in truth_records
    ]
    if not evaluations:
        raise ValueError("Terminology mismatch classification requires at least one truth record.")
    if match_policy == "any_matching_truth":
        return min(
            evaluations,
            key=lambda item: _CLASSIFICATION_PRIORITY.get(item[1], len(_CLASSIFICATION_PRIORITY)),
        )
    return evaluations[0]


def _canonical_column_name(column: str) -> str:
    return f"__canonical__{column}"


def _default_canonical_code_field(item_type: str) -> str:
    if item_type == "med":
        return "drug_code"
    if item_type == "lab":
        return "lab_code"
    return ""


def _normalize_label(value: Any) -> str:
    return _clean_text(value).lower()


def _clean_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()
