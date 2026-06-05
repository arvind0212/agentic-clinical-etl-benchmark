"""Tests for Architecture B terminology tool wrappers."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from src.agent.arch_b.tools import (
    ArchitectureBToolUnavailableError,
    build_tool_handler,
)
from src.agent.arch_b.umls import (
    UmlsApiError,
    UmlsAttribute,
    UmlsCuiRecord,
    UmlsRelation,
    UmlsSearchCandidate,
    UmlsSourceAtom,
    UmlsSourceRecord,
)
from src.agent.terminology.rxnav import MedicationResolutionResult, RxNavError


class FakeUmlsClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def search_source_candidates(self, query: str, source: str, **kwargs):
        del kwargs
        self.calls.append(("search", query))
        return [
            UmlsSearchCandidate(
                query=query,
                source=source,
                search_type="words",
                return_id_type="code",
                input_type=None,
                ui="4548-4",
                source_ui="4548-4",
                code="4548-4",
                cui="C0011860",
                name="Hemoglobin A1c/Hemoglobin.total in Blood",
                root_source="LNC",
                uri="https://example.org/4548-4",
                raw_rank=1,
                raw_order=None,
                obsolete=False,
                suppressible=False,
            )
        ]

    def get_source_record(self, source: str, source_ui: str):
        self.calls.append(("record", source_ui))
        return UmlsSourceRecord(
            source=source,
            source_ui=source_ui,
            ui=source_ui,
            code=source_ui,
            cui="C0011860",
            name="Hemoglobin A1c/Hemoglobin.total in Blood",
            preferred_label="Hemoglobin A1c/Hemoglobin.total in Blood",
            root_source=source,
            uri="https://example.org/4548-4",
            class_type="SourceAtomCluster",
            atom_count=1,
            attribute_count=1,
            relation_count=1,
            atoms_uri=None,
            attributes_uri=None,
            relations_uri=None,
            raw_rank=1,
            raw_order=None,
            obsolete=False,
            suppressible=False,
        )

    def get_source_atoms(self, source: str, source_ui: str):
        self.calls.append(("atoms", source_ui))
        return [
            UmlsSourceAtom(
                source=source,
                source_ui=source_ui,
                atom_ui="A1",
                code=source_ui,
                cui="C0011860",
                name="Hemoglobin A1c/Hemoglobin.total in Blood",
                root_source=source,
                term_type="PT",
                language="ENG",
                uri=None,
                raw_rank=1,
                raw_order=None,
                obsolete=False,
                suppressible=False,
            )
        ]

    def get_source_attributes(self, source: str, source_ui: str):
        self.calls.append(("attributes", source_ui))
        return [
            UmlsAttribute(
                source=source,
                source_ui=source_ui,
                attribute_ui="ATTR1",
                name="FORMULA",
                value="HbA1c",
                root_source=source,
                uri=None,
                raw_rank=1,
                raw_order=None,
            )
        ]

    def get_source_relations(self, source: str, source_ui: str):
        self.calls.append(("relations", source_ui))
        return [
            UmlsRelation(
                source=source,
                source_ui=source_ui,
                relation_ui="REL1",
                relation_label="has_child",
                additional_relation_label="RO",
                related_ui="4549-2",
                related_id_name="Hemoglobin A1c/Hemoglobin.total in Serum",
                root_source=source,
                uri=None,
                raw_rank=1,
                raw_order=None,
            )
        ]

    def get_cui_record(self, cui: str):
        self.calls.append(("cui", cui))
        return UmlsCuiRecord(
            cui=cui,
            name="Hemoglobin A1c concept",
            uri="https://example.org/C0011860",
            atoms_uri=None,
            definitions_uri=None,
            relations_uri=None,
            semantic_types=["Laboratory Procedure"],
        )


class UnavailableUmlsClient:
    def search_source_candidates(self, query: str, source: str, **kwargs):
        del query, source, kwargs
        raise UmlsApiError("UMLS unavailable")


@dataclass(frozen=True)
class _FakeMedicationCandidate:
    rxcui: str

    def to_dict(self) -> dict:
        return {"rxcui": self.rxcui, "candidate_name": "metformin", "evidence": {}}


class FakeRxNavClient:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def resolve_medication_candidates(self, **kwargs):
        self.calls.append(kwargs)
        return MedicationResolutionResult(
            query=kwargs["query"],
            generic_name=kwargs.get("generic_name"),
            brand_name=kwargs.get("brand_name"),
            route=kwargs.get("route"),
            form=kwargs.get("form"),
            status="ok",
            candidates=(_FakeMedicationCandidate("6809"),),
        )


class UnavailableRxNavClient:
    def resolve_medication_candidates(self, **kwargs):
        del kwargs
        raise RxNavError("RxNav unavailable")


def test_measurement_tools_invoke_umls_and_format_evidence():
    handler = build_tool_handler("measurement", umls_client=FakeUmlsClient())

    search_result = handler("search_loinc_candidates", {"query": "Hemoglobin A1c"})
    evidence_result = handler("get_loinc_candidate_evidence", {"source_ui": "4548-4"})

    assert search_result["status"] == "ok"
    assert search_result["candidates"][0]["code"] == "4548-4"
    assert evidence_result["record"]["code"] == "4548-4"
    assert evidence_result["cui_record"]["cui"] == "C0011860"


def test_measurement_tool_raises_unavailable_error_when_umls_is_down():
    handler = build_tool_handler("measurement", umls_client=UnavailableUmlsClient())

    with pytest.raises(ArchitectureBToolUnavailableError):
        handler("search_loinc_candidates", {"query": "glucose"})


def test_drug_tool_invokes_rxnav_resolver():
    client = FakeRxNavClient()
    handler = build_tool_handler("drug_exposure", rxnav_client=client)

    result = handler(
        "resolve_rxnorm_candidates",
        {
            "query": "metformin 500 mg tablet",
            "generic_name": "metformin",
            "route": "oral",
            "form": "tablet",
        },
    )

    assert result["status"] == "ok"
    assert result["candidates"][0]["rxcui"] == "6809"
    assert client.calls[0]["generic_name"] == "metformin"


def test_drug_tool_raises_unavailable_error_when_rxnav_is_down():
    handler = build_tool_handler("drug_exposure", rxnav_client=UnavailableRxNavClient())

    with pytest.raises(ArchitectureBToolUnavailableError):
        handler("resolve_rxnorm_candidates", {"query": "metformin"})
