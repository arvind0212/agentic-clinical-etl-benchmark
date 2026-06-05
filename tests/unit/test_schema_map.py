from __future__ import annotations

from src.ground_truth.schema_map import build_schema_map


def test_schema_map_coverage(canonical_schema: dict) -> None:
    schema_map = build_schema_map(canonical_schema)
    fields = []
    for table_name, table in (canonical_schema.get("tables") or {}).items():
        for field in table.get("fields") or []:
            name = field.get("name")
            if name:
                fields.append((table_name, name))

    for table_name, field_name in fields:
        subset = schema_map[
            (schema_map["canonical_table"] == table_name) & (schema_map["canonical_field"] == field_name)
        ]
        assert not subset.empty
        assert set(subset["target_model"].unique()) == {"OMOP", "PCORnet"}
