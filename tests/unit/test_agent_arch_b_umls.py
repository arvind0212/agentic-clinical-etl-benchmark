"""Tests for Architecture B UMLS terminology client."""

from __future__ import annotations

import json
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pytest

from src.agent.arch_b.umls import (
    UmlsApiError,
    UmlsAuthError,
    UmlsClient,
    UmlsHttpResponse,
    UmlsPayloadError,
)


class FakeTransport:
    """Simple transport stub keyed by requested URL."""

    def __init__(self, responses: dict[str, UmlsHttpResponse]) -> None:
        self.responses = {
            self._canonicalize_url(url): response
            for url, response in responses.items()
        }
        self.calls: list[str] = []

    def get(self, url: str, *, timeout: float) -> UmlsHttpResponse:
        canonical_url = self._canonicalize_url(url)
        self.calls.append(canonical_url)
        if canonical_url not in self.responses:
            raise AssertionError(f"Unexpected URL requested: {url}")
        return self.responses[canonical_url]

    @staticmethod
    def _canonicalize_url(url: str) -> str:
        parts = urlsplit(url)
        query = urlencode(sorted(parse_qsl(parts.query, keep_blank_values=True)))
        return urlunsplit((parts.scheme, parts.netloc, parts.path, query, parts.fragment))


def _json_response(payload: dict, status_code: int = 200) -> UmlsHttpResponse:
    return UmlsHttpResponse(status_code=status_code, body=json.dumps(payload).encode("utf-8"))


def test_search_source_candidates_happy_path_and_cache(tmp_path):
    url = (
        "https://uts-ws.nlm.nih.gov/rest/search/current?"
        "apiKey=test-key&pageNumber=1&pageSize=100&returnIdType=code&sabs=LNC&searchType=exact&string=Hemoglobin+A1c"
    )
    transport = FakeTransport(
        {
            url: _json_response(
                {
                    "pageCount": 1,
                    "result": {
                        "results": [
                            {
                                "ui": "4548-4",
                                "uri": "https://uts-ws.nlm.nih.gov/rest/content/current/source/LNC/4548-4",
                                "name": "Hemoglobin A1c/Hemoglobin.total in Blood",
                                "rootSource": "LNC",
                                "rank": 1,
                            }
                        ]
                    },
                }
            )
        }
    )
    client = UmlsClient(
        api_key="test-key",
        transport=transport,
        cache_dir=tmp_path,
        min_request_interval_seconds=0,
    )

    first = client.search_source_candidates(
        "Hemoglobin A1c",
        "LNC",
        search_type="exact",
        return_id_type="code",
    )
    second = client.search_source_candidates(
        "Hemoglobin A1c",
        "LNC",
        search_type="exact",
        return_id_type="code",
    )

    assert len(first) == 1
    assert len(second) == 1
    candidate = first[0]
    assert candidate.query == "Hemoglobin A1c"
    assert candidate.source == "LNC"
    assert candidate.code == "4548-4"
    assert candidate.source_ui == "4548-4"
    assert candidate.name == "Hemoglobin A1c/Hemoglobin.total in Blood"
    assert candidate.raw_rank == 1
    assert len(transport.calls) == 1


def test_search_source_candidates_empty_search_returns_empty_list(tmp_path):
    url = (
        "https://uts-ws.nlm.nih.gov/rest/search/current?"
        "apiKey=test-key&pageNumber=1&pageSize=100&returnIdType=code&sabs=LNC&searchType=words&string=definitelynotaloincterm"
    )
    transport = FakeTransport(
        {
            url: _json_response(
                {
                    "pageCount": 1,
                    "result": {
                        "results": [
                            {
                                "ui": "NONE",
                                "uri": "NONE",
                                "name": "NO RESULTS",
                            }
                        ]
                    },
                }
            )
        }
    )
    client = UmlsClient(
        api_key="test-key",
        transport=transport,
        cache_dir=tmp_path,
        min_request_interval_seconds=0,
    )

    results = client.search_source_candidates("definitelynotaloincterm", "LNC")

    assert results == []


def test_search_source_candidates_auth_failure_raises_explicit_error(tmp_path):
    url = (
        "https://uts-ws.nlm.nih.gov/rest/search/current?"
        "apiKey=test-key&pageNumber=1&pageSize=100&returnIdType=code&sabs=LNC&searchType=words&string=glucose"
    )
    transport = FakeTransport(
        {
            url: UmlsHttpResponse(status_code=401, body=b'{"error":"Unauthorized"}'),
        }
    )
    client = UmlsClient(
        api_key="test-key",
        transport=transport,
        cache_dir=tmp_path,
        min_request_interval_seconds=0,
    )

    with pytest.raises(UmlsAuthError):
        client.search_source_candidates("glucose", "LNC")


def test_search_source_candidates_malformed_payload_raises_payload_error(tmp_path):
    url = (
        "https://uts-ws.nlm.nih.gov/rest/search/current?"
        "apiKey=test-key&pageNumber=1&pageSize=100&returnIdType=code&sabs=LNC&searchType=words&string=glucose"
    )
    transport = FakeTransport(
        {
            url: UmlsHttpResponse(status_code=200, body=b"{not-json"),
        }
    )
    client = UmlsClient(
        api_key="test-key",
        transport=transport,
        cache_dir=tmp_path,
        min_request_interval_seconds=0,
    )

    with pytest.raises(UmlsPayloadError):
        client.search_source_candidates("glucose", "LNC")


def test_source_record_detail_retrieval_normalizes_record_atoms_attributes_and_relations(tmp_path):
    base = "https://uts-ws.nlm.nih.gov/rest"
    record_url = (
        f"{base}/content/current/source/LNC/4548-4?"
        "apiKey=test-key"
    )
    atoms_url = (
        f"{base}/content/current/source/LNC/4548-4/atoms?"
        "apiKey=test-key&pageNumber=1&pageSize=100"
    )
    attributes_url = (
        f"{base}/content/current/source/LNC/4548-4/attributes?"
        "apiKey=test-key&pageNumber=1&pageSize=100"
    )
    relations_url = (
        f"{base}/content/current/source/LNC/4548-4/relations?"
        "apiKey=test-key&pageNumber=1&pageSize=100"
    )
    transport = FakeTransport(
        {
            record_url: _json_response(
                {
                    "result": {
                        "ui": "4548-4",
                        "code": "https://uts-ws.nlm.nih.gov/rest/content/current/source/LNC/4548-4",
                        "name": "Hemoglobin A1c/Hemoglobin.total in Blood",
                        "rootSource": "LNC",
                        "uri": "https://uts-ws.nlm.nih.gov/rest/content/current/source/LNC/4548-4",
                        "classType": "SourceAtomCluster",
                        "atomCount": 2,
                        "attributeCount": 1,
                        "relationCount": 1,
                        "concept": "https://uts-ws.nlm.nih.gov/rest/content/current/CUI/C0011860",
                        "atoms": "https://uts-ws.nlm.nih.gov/rest/content/current/source/LNC/4548-4/atoms",
                        "attributes": "https://uts-ws.nlm.nih.gov/rest/content/current/source/LNC/4548-4/attributes",
                        "relations": "https://uts-ws.nlm.nih.gov/rest/content/current/source/LNC/4548-4/relations",
                    }
                }
            ),
            atoms_url: _json_response(
                {
                    "pageCount": 1,
                    "result": [
                        {
                            "ui": "A123",
                            "name": "Hemoglobin A1c/Hemoglobin.total in Blood",
                            "rootSource": "LNC",
                            "termType": "PT",
                            "language": "ENG",
                            "code": "https://uts-ws.nlm.nih.gov/rest/content/current/source/LNC/4548-4",
                            "concept": "https://uts-ws.nlm.nih.gov/rest/content/current/CUI/C0011860",
                        }
                    ],
                }
            ),
            attributes_url: _json_response(
                {
                    "pageCount": 1,
                    "result": [
                        {
                            "ui": "ATTR1",
                            "attributeName": "FORMULA",
                            "attributeValue": "HbA1c",
                            "rootSource": "LNC",
                        }
                    ],
                }
            ),
            relations_url: _json_response(
                {
                    "pageCount": 1,
                    "result": [
                        {
                            "ui": "REL1",
                            "relationLabel": "has_child",
                            "additionalRelationLabel": "RO",
                            "relatedId": "https://uts-ws.nlm.nih.gov/rest/content/current/source/LNC/4549-2",
                            "relatedIdName": "Hemoglobin A1c/Hemoglobin.total in Serum",
                            "rootSource": "LNC",
                        }
                    ],
                }
            ),
        }
    )
    client = UmlsClient(
        api_key="test-key",
        transport=transport,
        cache_dir=tmp_path,
        min_request_interval_seconds=0,
    )

    record = client.get_source_record("LNC", "4548-4")
    atoms = client.get_source_atoms("LNC", "4548-4")
    attributes = client.get_source_attributes("LNC", "4548-4")
    relations = client.get_source_relations("LNC", "4548-4")

    assert record.source == "LNC"
    assert record.source_ui == "4548-4"
    assert record.code == "4548-4"
    assert record.cui == "C0011860"
    assert record.atom_count == 2
    assert record.attribute_count == 1
    assert record.relation_count == 1

    assert len(atoms) == 1
    assert atoms[0].atom_ui == "A123"
    assert atoms[0].code == "4548-4"
    assert atoms[0].cui == "C0011860"
    assert atoms[0].term_type == "PT"

    assert len(attributes) == 1
    assert attributes[0].name == "FORMULA"
    assert attributes[0].value == "HbA1c"

    assert len(relations) == 1
    assert relations[0].relation_label == "has_child"
    assert relations[0].related_ui == "4549-2"


def test_source_record_non_auth_http_error_raises_api_error(tmp_path):
    url = "https://uts-ws.nlm.nih.gov/rest/content/current/source/LNC/4548-4?apiKey=test-key"
    transport = FakeTransport(
        {
            url: UmlsHttpResponse(status_code=500, body=b'{"error":"server failure"}'),
        }
    )
    client = UmlsClient(
        api_key="test-key",
        transport=transport,
        cache_dir=tmp_path,
        min_request_interval_seconds=0,
    )

    with pytest.raises(UmlsApiError):
        client.get_source_record("LNC", "4548-4")
