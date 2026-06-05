"""Tests for the standalone RxNav terminology client."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.agent.terminology.rxnav import (
    MedicationResolutionResult,
    RxNavClient,
    RxNavResponseError,
    SearchMode,
)


class StubHTTPGet:
    def __init__(self, responses: dict[str, tuple[int, dict]]):
        self.responses = responses
        self.calls: list[str] = []

    def __call__(self, url: str, headers: dict[str, str], timeout: float) -> tuple[int, str]:
        del headers, timeout
        self.calls.append(url)
        if url not in self.responses:
            raise AssertionError(f"Unexpected URL: {url}")
        status_code, body = self.responses[url]
        return status_code, json.dumps(body)


def build_client(
    tmp_path: Path,
    responses: dict[str, tuple[int, dict]],
) -> tuple[RxNavClient, StubHTTPGet]:
    http_get = StubHTTPGet(responses)
    client = RxNavClient(
        cache_dir=tmp_path / "rxnav-cache",
        http_get=http_get,
        min_interval_seconds=0.0,
    )
    return client, http_get


def test_find_rxcui_by_string_exact_match(tmp_path: Path):
    responses = {
        (
            "https://rxnav.nlm.nih.gov/REST/rxcui.json"
            "?allsrc=0&name=metformin&search=2"
        ): (200, {"idGroup": {"rxnormId": ["6809"]}}),
        "https://rxnav.nlm.nih.gov/REST/rxcui/6809/properties.json": (
            200,
            {
                "properties": {
                    "rxcui": "6809",
                    "name": "metformin",
                    "synonym": "metformin",
                    "tty": "IN",
                    "language": "ENG",
                    "suppress": "N",
                    "umlscui": "",
                }
            },
        ),
    }
    client, _ = build_client(tmp_path, responses)

    matches = client.find_rxcui_by_string("metformin", SearchMode.EXACT_OR_NORMALIZED)

    assert len(matches) == 1
    match = matches[0]
    assert match.query == "metformin"
    assert match.rxcui == "6809"
    assert match.candidate_name == "metformin"
    assert match.match_source == "findRxcuiByString"
    assert match.match_method == "exact"
    assert match.rank == 1
    assert match.score is None
    assert match.term_type == "IN"


def test_get_approximate_matches_returns_ranked_candidates(tmp_path: Path):
    responses = {
        (
            "https://rxnav.nlm.nih.gov/REST/approximateTerm.json"
            "?maxEntries=3&option=1&term=rantidine+15+ml+syrup+oral"
        ): (
            200,
            {
                "approximateGroup": {
                    "inputTerm": "rantidine 15 ml syrup oral",
                    "candidate": [
                        {
                            "rxcui": "705610",
                            "rxaui": "8241416",
                            "score": "12.652083726882935",
                            "rank": "1",
                            "source": "MMSL",
                        }
                    ],
                }
            },
        ),
        "https://rxnav.nlm.nih.gov/REST/rxcui/705610/properties.json": (
            200,
            {
                "properties": {
                    "rxcui": "705610",
                    "name": "ranitidine hydrochloride 15 MG/ML Oral Syrup",
                    "synonym": "ranitidine HCl 15 MG/ML Oral Syrup",
                    "tty": "SCD",
                    "language": "ENG",
                    "suppress": "N",
                    "umlscui": "",
                }
            },
        ),
    }
    client, _ = build_client(tmp_path, responses)

    matches = client.get_approximate_matches("rantidine 15 ml syrup oral", max_entries=3)

    assert len(matches) == 1
    match = matches[0]
    assert match.rxcui == "705610"
    assert match.match_method == "approximate"
    assert match.rank == 1
    assert match.score == pytest.approx(12.652083726882935)
    assert match.term_type == "SCD"


def test_find_rxcui_by_string_no_match_returns_empty_list(tmp_path: Path):
    responses = {
        (
            "https://rxnav.nlm.nih.gov/REST/rxcui.json"
            "?allsrc=0&name=totally+unknown+medication&search=2"
        ): (200, {"idGroup": {}}),
    }
    client, _ = build_client(tmp_path, responses)

    matches = client.find_rxcui_by_string("totally unknown medication")

    assert matches == []


def test_malformed_search_response_raises(tmp_path: Path):
    responses = {
        (
            "https://rxnav.nlm.nih.gov/REST/rxcui.json"
            "?allsrc=0&name=metformin&search=2"
        ): (200, {"idGroup": {"rxnormId": {"not": "a list"}}}),
    }
    client, _ = build_client(tmp_path, responses)

    with pytest.raises(RxNavResponseError):
        client.find_rxcui_by_string("metformin")


def test_get_all_properties_enriches_term_type_and_cardinality(tmp_path: Path):
    responses = {
        "https://rxnav.nlm.nih.gov/REST/rxcui/860975/properties.json": (
            200,
            {
                "properties": {
                    "rxcui": "860975",
                    "name": "24 HR metformin hydrochloride 500 MG Extended Release Oral Tablet",
                    "synonym": "metformin HCl 500 MG 24 HR Extended Release Oral Tablet",
                    "tty": "SCD",
                    "language": "ENG",
                    "suppress": "N",
                    "umlscui": "",
                }
            },
        ),
        "https://rxnav.nlm.nih.gov/REST/rxcui/860975/allProperties.json?prop=all": (
            200,
            {
                "propConceptGroup": {
                    "propConcept": [
                        {
                            "propCategory": "ATTRIBUTES",
                            "propName": "GENERAL_CARDINALITY",
                            "propValue": "SINGLE",
                        },
                        {
                            "propCategory": "ATTRIBUTES",
                            "propName": "TTY",
                            "propValue": "SCD",
                        },
                        {
                            "propCategory": "ATTRIBUTES",
                            "propName": "AVAILABLE_STRENGTH",
                            "propValue": "500 MG",
                        },
                    ]
                }
            },
        ),
    }
    client, _ = build_client(tmp_path, responses)

    properties = client.get_all_properties("860975")

    assert properties.rxcui == "860975"
    assert properties.term_type == "SCD"
    assert (
        properties.candidate_name
        == "24 HR metformin hydrochloride 500 MG Extended Release Oral Tablet"
    )
    assert properties.properties["GENERAL_CARDINALITY"] == ["SINGLE"]
    assert properties.property_categories["ATTRIBUTES"]["TTY"] == ["SCD"]


def test_resolve_medication_candidates_falls_back_to_approximate_matches(tmp_path: Path):
    responses = {
        (
            "https://rxnav.nlm.nih.gov/REST/rxcui.json"
            "?allsrc=0&name=rantidine+15+ml+syrup+oral&search=2"
        ): (200, {"idGroup": {}}),
        (
            "https://rxnav.nlm.nih.gov/REST/rxcui.json"
            "?allsrc=0&name=ranitidine&search=2"
        ): (200, {"idGroup": {}}),
        (
            "https://rxnav.nlm.nih.gov/REST/rxcui.json"
            "?allsrc=0&name=ranitidine+syrup&search=2"
        ): (200, {"idGroup": {}}),
        (
            "https://rxnav.nlm.nih.gov/REST/rxcui.json"
            "?allsrc=0&name=ranitidine+oral+syrup&search=2"
        ): (200, {"idGroup": {}}),
        (
            "https://rxnav.nlm.nih.gov/REST/approximateTerm.json"
            "?maxEntries=5&option=1&term=rantidine+15+ml+syrup+oral"
        ): (
            200,
            {
                "approximateGroup": {
                    "candidate": [
                        {
                            "rxcui": "705610",
                            "rxaui": "8241416",
                            "score": "12.652083726882935",
                            "rank": "1",
                            "source": "MMSL",
                        }
                    ]
                }
            },
        ),
        (
            "https://rxnav.nlm.nih.gov/REST/approximateTerm.json"
            "?maxEntries=5&option=1&term=ranitidine"
        ): (200, {"approximateGroup": {"candidate": []}}),
        (
            "https://rxnav.nlm.nih.gov/REST/approximateTerm.json"
            "?maxEntries=5&option=1&term=ranitidine+syrup"
        ): (200, {"approximateGroup": {"candidate": []}}),
        (
            "https://rxnav.nlm.nih.gov/REST/approximateTerm.json"
            "?maxEntries=5&option=1&term=ranitidine+oral+syrup"
        ): (200, {"approximateGroup": {"candidate": []}}),
        "https://rxnav.nlm.nih.gov/REST/rxcui/705610/properties.json": (
            200,
            {
                "properties": {
                    "rxcui": "705610",
                    "name": "ranitidine hydrochloride 15 MG/ML Oral Syrup",
                    "synonym": "ranitidine HCl 15 MG/ML Oral Syrup",
                    "tty": "SCD",
                    "language": "ENG",
                    "suppress": "N",
                    "umlscui": "",
                }
            },
        ),
        "https://rxnav.nlm.nih.gov/REST/rxcui/705610/allProperties.json?prop=all": (
            200,
            {
                "propConceptGroup": {
                    "propConcept": [
                        {
                            "propCategory": "ATTRIBUTES",
                            "propName": "GENERAL_CARDINALITY",
                            "propValue": "SINGLE",
                        },
                        {
                            "propCategory": "ATTRIBUTES",
                            "propName": "TTY",
                            "propValue": "SCD",
                        },
                    ]
                }
            },
        ),
    }
    client, _ = build_client(tmp_path, responses)

    result = client.resolve_medication_candidates(
        "rantidine 15 ml syrup oral",
        generic_name="ranitidine",
        route="oral",
        form="syrup",
        max_entries=5,
    )

    assert isinstance(result, MedicationResolutionResult)
    assert result.status == "ok"
    assert len(result.candidates) == 1
    candidate = result.candidates[0]
    assert candidate.rxcui == "705610"
    assert candidate.match_source == "approximateTerm"
    assert candidate.evidence["route_match"] is True
    assert candidate.evidence["form_match"] is True
