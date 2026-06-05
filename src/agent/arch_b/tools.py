"""Architecture B terminology tool wrappers for LLM function calling."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from src.agent.arch_b.umls import (
    UmlsApiError,
    UmlsAuthError,
    UmlsClient,
    UmlsConfigurationError,
    UmlsPayloadError,
)
from src.agent.terminology.rxnav import (
    RxNavClient,
    RxNavError,
    RxNavHTTPError,
    RxNavResponseError,
    RxNavTransportError,
)


class ArchitectureBToolUnavailableError(RuntimeError):
    """Raised when an Architecture B terminology service cannot be used."""


class ArchitectureBToolValidationError(RuntimeError):
    """Raised when the model provides invalid arguments to a terminology tool."""


def build_tool_specs(target_table: str) -> list[dict[str, Any]]:
    """Return OpenAI-compatible tool specs for the selected target table."""
    if target_table == "measurement":
        return [
            {
                "type": "function",
                "function": {
                    "name": "search_loinc_candidates",
                    "description": (
                        "Search LOINC candidates through the grounded UMLS-backed tool. "
                        "Use this before selecting any LOINC code."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": (
                                    "The lab name or local terminology string to resolve."
                                ),
                            },
                            "max_results": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": 10,
                                "default": 5,
                            },
                        },
                        "required": ["query"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_loinc_candidate_evidence",
                    "description": (
                        "Fetch detailed evidence for a candidate LOINC code, including "
                        "record details, atoms, attributes, and relations."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "source_ui": {
                                "type": "string",
                                "description": "The LOINC code/source UI returned by search.",
                            }
                        },
                        "required": ["source_ui"],
                        "additionalProperties": False,
                    },
                },
            },
        ]
    if target_table == "drug_exposure":
        return [
            {
                "type": "function",
                "function": {
                    "name": "resolve_rxnorm_candidates",
                    "description": (
                        "Resolve a medication string to evidence-backed RxNorm candidates. "
                        "Use this before selecting any RxNorm code."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The medication text to resolve.",
                            },
                            "generic_name": {
                                "type": ["string", "null"],
                                "description": "Optional generic name from the source inventory.",
                            },
                            "brand_name": {
                                "type": ["string", "null"],
                                "description": (
                                    "Optional brand or display name from the source inventory."
                                ),
                            },
                            "route": {
                                "type": ["string", "null"],
                                "description": "Optional route cue from the source data.",
                            },
                            "form": {
                                "type": ["string", "null"],
                                "description": "Optional dosage-form cue from the source data.",
                            },
                            "max_entries": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": 10,
                                "default": 5,
                            },
                        },
                        "required": ["query"],
                        "additionalProperties": False,
                    },
                },
            }
        ]
    return []


def build_tool_handler(
    target_table: str,
    *,
    umls_client: UmlsClient | None = None,
    rxnav_client: RxNavClient | None = None,
) -> Callable[[str, dict[str, Any]], dict[str, Any]]:
    """Build a tool-dispatch function for Architecture B."""
    if target_table == "measurement":
        client = umls_client or UmlsClient()
        return lambda tool_name, arguments: _dispatch_measurement_tool(
            client,
            tool_name,
            arguments,
        )
    if target_table == "drug_exposure":
        client = rxnav_client or RxNavClient()
        return lambda tool_name, arguments: _dispatch_drug_tool(
            client,
            tool_name,
            arguments,
        )
    return lambda tool_name, arguments: _reject_tool_for_target(target_table, tool_name, arguments)


def _dispatch_measurement_tool(
    client: UmlsClient,
    tool_name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    try:
        if tool_name == "search_loinc_candidates":
            query = _require_text(arguments, "query")
            max_results = _bounded_int(arguments.get("max_results", 5), "max_results", 1, 10)
            return _search_loinc_candidates(client, query, max_results=max_results)
        if tool_name == "get_loinc_candidate_evidence":
            source_ui = _require_text(arguments, "source_ui")
            return _get_loinc_candidate_evidence(client, source_ui)
    except (UmlsConfigurationError, UmlsAuthError, UmlsApiError, UmlsPayloadError) as exc:
        raise ArchitectureBToolUnavailableError(str(exc)) from exc

    raise ArchitectureBToolValidationError(
        f"Unsupported Architecture B measurement tool: {tool_name!r}"
    )


def _dispatch_drug_tool(
    client: RxNavClient,
    tool_name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    if tool_name != "resolve_rxnorm_candidates":
        raise ArchitectureBToolValidationError(
            f"Unsupported Architecture B drug tool: {tool_name!r}"
        )

    try:
        query = _require_text(arguments, "query")
        max_entries = _bounded_int(arguments.get("max_entries", 5), "max_entries", 1, 10)
        result = client.resolve_medication_candidates(
            query=query,
            generic_name=_optional_text(arguments.get("generic_name")),
            brand_name=_optional_text(arguments.get("brand_name")),
            route=_optional_text(arguments.get("route")),
            form=_optional_text(arguments.get("form")),
            max_entries=max_entries,
        )
    except (RxNavError, RxNavHTTPError, RxNavResponseError, RxNavTransportError) as exc:
        raise ArchitectureBToolUnavailableError(str(exc)) from exc

    return {
        "status": result.status,
        "query": result.query,
        "generic_name": result.generic_name,
        "brand_name": result.brand_name,
        "route": result.route,
        "form": result.form,
        "candidates": [candidate.to_dict() for candidate in result.candidates],
    }


def _search_loinc_candidates(
    client: UmlsClient,
    query: str,
    *,
    max_results: int,
) -> dict[str, Any]:
    exact = client.search_source_candidates(
        query,
        "LNC",
        search_type="exact",
        return_id_type="code",
    )
    words = client.search_source_candidates(
        query,
        "LNC",
        search_type="words",
        return_id_type="code",
    )

    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for candidate in [*exact, *words]:
        key = candidate.source_ui or candidate.code or candidate.ui or ""
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(candidate.to_dict())
        if len(deduped) >= max_results:
            break

    return {
        "status": "ok" if deduped else "no_match",
        "query": query,
        "candidate_count": len(deduped),
        "candidates": deduped,
    }


def _get_loinc_candidate_evidence(client: UmlsClient, source_ui: str) -> dict[str, Any]:
    record = client.get_source_record("LNC", source_ui)
    atoms = client.get_source_atoms("LNC", source_ui)
    attributes = client.get_source_attributes("LNC", source_ui)
    relations = client.get_source_relations("LNC", source_ui)
    evidence = {
        "status": "ok",
        "source_ui": source_ui,
        "record": record.to_dict(),
        "atoms": [atom.to_dict() for atom in atoms[:5]],
        "attributes": [attribute.to_dict() for attribute in attributes[:10]],
        "relations": [relation.to_dict() for relation in relations[:10]],
        "atom_count": len(atoms),
        "attribute_count": len(attributes),
        "relation_count": len(relations),
    }
    if record.cui:
        try:
            evidence["cui_record"] = client.get_cui_record(record.cui).to_dict()
        except (UmlsApiError, UmlsPayloadError):
            evidence["cui_record"] = None
    return evidence


def _reject_tool_for_target(
    target_table: str,
    tool_name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    del arguments
    raise ArchitectureBToolValidationError(
        f"No Architecture B tools are available for target_table={target_table!r}; "
        f"received tool request {tool_name!r}."
    )


def _require_text(arguments: dict[str, Any], field_name: str) -> str:
    value = _optional_text(arguments.get(field_name))
    if not value:
        raise ArchitectureBToolValidationError(f"{field_name} must be a non-empty string.")
    return value


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _bounded_int(value: Any, field_name: str, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ArchitectureBToolValidationError(
            f"{field_name} must be an integer between {minimum} and {maximum}."
        ) from exc
    if parsed < minimum or parsed > maximum:
        raise ArchitectureBToolValidationError(
            f"{field_name} must be between {minimum} and {maximum}."
        )
    return parsed
