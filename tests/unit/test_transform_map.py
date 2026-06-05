from __future__ import annotations

from src.ground_truth.schema_map import build_schema_map
from src.ground_truth.transform_map import build_transform_map


def test_transform_map_covers_schema_rules(canonical_schema: dict) -> None:
    schema_map = build_schema_map(canonical_schema)
    transform_map = build_transform_map()

    rule_ids = set(
        transform_map["rule_id"].dropna().astype(str).tolist()
    )
    referenced = set(
        schema_map["transform_rule_id"].dropna().astype(str).tolist()
    )
    referenced.discard("")
    assert referenced.issubset(rule_ids)
