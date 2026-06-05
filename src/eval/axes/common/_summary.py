from __future__ import annotations

from typing import Any


def build_scored_axis_summary(
    metrics: dict[str, Any],
    field_names: tuple[str, ...],
    *,
    include_structural_counts: bool = False,
    structural_fk_fields: tuple[str, ...] = ("person_id", "visit_occurrence_id"),
) -> dict[str, Any]:
    field_metrics = metrics["fields"]
    eligible = sum(field_metrics[field]["eligible_rows"] for field in field_names)
    exact = sum(field_metrics[field]["exact_matches"] for field in field_names)
    exception = sum(field_metrics[field]["exception_matches"] for field in field_names)
    accepted = exact + exception
    summary: dict[str, Any] = {
        "status": "official_scored_axis",
        "field_names": list(field_names),
        "eligible_comparisons": eligible,
        "exact_matches": exact,
        "exception_matches": exception,
        "accepted_matches": accepted,
        "mismatches": eligible - accepted,
        "exact_match_rate": 0.0 if eligible == 0 else exact / eligible,
        "accepted_match_rate": 0.0 if eligible == 0 else accepted / eligible,
    }
    if include_structural_counts:
        summary["duplicate_pk_count"] = int(metrics["duplicate_pk_count"])
        summary["missing_pk_count"] = int(metrics["missing_pk_count"])
        summary["unexpected_pk_count"] = int(metrics["unexpected_pk_count"])
        summary["fk_invalid_counts"] = {
            field: int(metrics["fk_invalid_counts"].get(field, 0))
            for field in structural_fk_fields
        }
    return summary
