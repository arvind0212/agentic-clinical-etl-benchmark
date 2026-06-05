from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from src.utils.config import resolve_from_root


@dataclass(frozen=True)
class FrequencyAliasRule:
    rule_id: str
    canonical_value: str
    administrations_per_day: int
    aliases: frozenset[str]


@dataclass(frozen=True)
class RouteAliasRule:
    rule_id: str
    canonical_value: str
    aliases: frozenset[str]


@dataclass(frozen=True)
class QuantityConsistencyRule:
    rule_id: str
    formula: str
    precision: int


@dataclass(frozen=True)
class DrugRules:
    frequency_aliases: tuple[FrequencyAliasRule, ...]
    route_aliases: tuple[RouteAliasRule, ...]
    quantity_rules: tuple[QuantityConsistencyRule, ...]


@lru_cache(maxsize=8)
def load_drug_rules(path: str | Path = "configs/eval/drug_rules.yaml") -> DrugRules:
    config_path = resolve_from_root(path)
    with config_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}

    frequency_aliases: list[FrequencyAliasRule] = []
    route_aliases: list[RouteAliasRule] = []
    quantity_rules: list[QuantityConsistencyRule] = []

    for rule in payload.get("rules", []):
        rule_kind = str(rule.get("rule_kind", "") or "").strip()
        if rule_kind == "frequency_alias":
            frequency_aliases.append(
                FrequencyAliasRule(
                    rule_id=str(rule["rule_id"]),
                    canonical_value=str(rule["canonical_value"]),
                    administrations_per_day=int(rule["administrations_per_day"]),
                    aliases=frozenset(_normalize_alias(value) for value in rule.get("aliases") or []),
                )
            )
            continue
        if rule_kind == "route_alias":
            route_aliases.append(
                RouteAliasRule(
                    rule_id=str(rule["rule_id"]),
                    canonical_value=_normalize_alias(rule["canonical_value"]),
                    aliases=frozenset(_normalize_alias(value) for value in rule.get("aliases") or []),
                )
            )
            continue
        if rule_kind == "quantity_consistency":
            quantity_rules.append(
                QuantityConsistencyRule(
                    rule_id=str(rule["rule_id"]),
                    formula=str(rule.get("formula", "") or "").strip(),
                    precision=int(rule.get("precision", 6)),
                )
            )
            continue
        raise ValueError(
            f"drug_rules.yaml rule {rule.get('rule_id')!r} has unknown rule_kind {rule_kind!r}."
        )

    return DrugRules(
        frequency_aliases=tuple(frequency_aliases),
        route_aliases=tuple(route_aliases),
        quantity_rules=tuple(quantity_rules),
    )


def resolve_frequency_alias(value: Any, rules: DrugRules) -> FrequencyAliasRule | None:
    normalized = _normalize_alias(value)
    if not normalized:
        return None
    for rule in rules.frequency_aliases:
        if normalized in rule.aliases:
            return rule
    return None


def resolve_route_alias(value: Any, rules: DrugRules) -> RouteAliasRule | None:
    normalized = _normalize_alias(value)
    if not normalized:
        return None
    for rule in rules.route_aliases:
        if normalized in rule.aliases:
            return rule
    return None


def normalize_route_value(value: Any, rules: DrugRules) -> str | None:
    alias = resolve_route_alias(value, rules)
    if alias is not None:
        return alias.canonical_value
    normalized = _normalize_alias(value)
    return normalized or None


def default_quantity_rule(rules: DrugRules) -> QuantityConsistencyRule | None:
    return rules.quantity_rules[0] if rules.quantity_rules else None


def _normalize_alias(value: Any) -> str:
    text = str(value or "").strip().lower()
    return " ".join(text.split())


__all__ = [
    "DrugRules",
    "FrequencyAliasRule",
    "QuantityConsistencyRule",
    "RouteAliasRule",
    "default_quantity_rule",
    "load_drug_rules",
    "normalize_route_value",
    "resolve_frequency_alias",
    "resolve_route_alias",
]
