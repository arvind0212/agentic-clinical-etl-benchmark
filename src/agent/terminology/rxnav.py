"""Deterministic RxNorm/RxNav client for Architecture B terminology resolution."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
import time
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from src.utils.config import project_root

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP_TOKENS = {"and", "the", "dose", "dosage"}
_INGREDIENT_TTYS = {"IN", "PIN"}
_COMBINATION_INGREDIENT_TTYS = {"MIN"}
_PRODUCT_TTYS = {"SCD", "SCDF", "SCDC", "SCDG", "GPCK"}
_BRAND_PRODUCT_TTYS = {"SBD", "SBDF", "SBDC", "SBDG", "BPCK"}
_BRAND_TTYS = {"BN"}
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class RxNavError(RuntimeError):
    """Base exception for RxNav access failures."""


class RxNavHTTPError(RxNavError):
    """Raised when the remote API returns a non-success HTTP response."""

    def __init__(self, status_code: int, url: str, body: str | None = None):
        self.status_code = status_code
        self.url = url
        self.body = body
        detail = f"RxNav request failed with HTTP {status_code}: {url}"
        if body:
            detail = f"{detail} :: {body[:200]}"
        super().__init__(detail)


class RxNavTransportError(RxNavError):
    """Raised for connection-level failures before a response is received."""


class RxNavResponseError(RxNavError):
    """Raised when RxNav returns malformed or unexpected JSON."""


class SearchMode(str, Enum):
    """Supported `findRxcuiByString` search modes."""

    EXACT = "exact"
    NORMALIZED = "normalized"
    EXACT_OR_NORMALIZED = "exact_or_normalized"
    APPROXIMATE = "approximate"
    APPROXIMATE_FRIENDLY = "approximate_friendly"

    @property
    def rxnav_code(self) -> str:
        mapping = {
            SearchMode.EXACT: "0",
            SearchMode.NORMALIZED: "1",
            SearchMode.EXACT_OR_NORMALIZED: "2",
            SearchMode.APPROXIMATE: "9",
            SearchMode.APPROXIMATE_FRIENDLY: "9",
        }
        return mapping[self]

    @classmethod
    def coerce(cls, value: "SearchMode | str") -> "SearchMode":
        if isinstance(value, cls):
            return value
        return cls(value)


@dataclass(frozen=True)
class MedicationCandidate:
    """Normalized candidate contract returned by RxNorm lookup operations."""

    query: str
    rxcui: str
    candidate_name: str | None
    match_source: str
    match_method: str
    rank: int | None
    score: float | None
    term_type: str | None
    properties: dict[str, list[str]]
    evidence: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RxNormProperties:
    """Normalized concept property bundle for a single RxCUI."""

    rxcui: str
    candidate_name: str | None
    synonym: str | None
    term_type: str | None
    properties: dict[str, list[str]]
    property_categories: dict[str, dict[str, list[str]]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MedicationResolutionResult:
    """High-level RxNorm candidate bundle for a medication query."""

    query: str
    generic_name: str | None
    brand_name: str | None
    route: str | None
    form: str | None
    status: str
    candidates: tuple[MedicationCandidate, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["candidates"] = [candidate.to_dict() for candidate in self.candidates]
        return data


HTTPGet = Callable[[str, dict[str, str], float], tuple[int, str]]


def _default_http_get(url: str, headers: dict[str, str], timeout: float) -> tuple[int, str]:
    request = Request(url, headers=headers, method="GET")
    with urlopen(request, timeout=timeout) as response:
        status = getattr(response, "status", response.getcode())
        body = response.read().decode("utf-8")
    return status, body


class RxNavClient:
    """Small, deterministic wrapper over the public RxNav REST API."""

    def __init__(
        self,
        *,
        base_url: str = "https://rxnav.nlm.nih.gov/REST",
        timeout_seconds: float = 10.0,
        cache_dir: Path | str | None = None,
        use_disk_cache: bool = True,
        min_interval_seconds: float = 0.2,
        max_retries: int = 2,
        backoff_seconds: float = 0.5,
        http_get: HTTPGet | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
        user_agent: str = "agentic-etl-benchmark-rxnav-client/0.1",
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.use_disk_cache = use_disk_cache
        self.min_interval_seconds = min_interval_seconds
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self._http_get = http_get or _default_http_get
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn
        self._user_agent = user_agent
        self._last_request_at = 0.0
        self._memory_cache: dict[str, Any] = {}
        self.cache_dir = Path(cache_dir) if cache_dir is not None else self._default_cache_dir()
        if self.use_disk_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def find_rxcui_by_string(
        self,
        name: str,
        search_mode: SearchMode | str = SearchMode.EXACT_OR_NORMALIZED,
    ) -> list[MedicationCandidate]:
        """Resolve a free-text medication name to one or more RxCUIs."""
        cleaned = _clean_query(name)
        if not cleaned:
            return []

        mode = SearchMode.coerce(search_mode)
        payload = self._request_json(
            "/rxcui.json",
            {"allsrc": "0", "name": cleaned, "search": mode.rxnav_code},
        )
        id_group = payload.get("idGroup")
        if not isinstance(id_group, dict):
            raise RxNavResponseError("Malformed RxNav response: missing idGroup object")

        raw_ids = id_group.get("rxnormId") or []
        if isinstance(raw_ids, str):
            raw_ids = [raw_ids]
        if not isinstance(raw_ids, list):
            raise RxNavResponseError("Malformed RxNav response: rxnormId must be a list")

        results: list[MedicationCandidate] = []
        for index, raw_rxcui in enumerate(raw_ids, start=1):
            rxcui = str(raw_rxcui)
            summary = self._get_summary_properties(rxcui)
            results.append(
                MedicationCandidate(
                    query=cleaned,
                    rxcui=rxcui,
                    candidate_name=summary.get("name"),
                    match_source="findRxcuiByString",
                    match_method=self._classify_find_match(mode, cleaned, summary.get("name")),
                    rank=index,
                    score=None,
                    term_type=summary.get("tty"),
                    properties=_summary_to_property_dict(summary),
                    evidence={
                        "search_mode": mode.value,
                        "summary_synonym": summary.get("synonym"),
                    },
                )
            )
        return results

    def get_approximate_matches(
        self,
        term: str,
        max_entries: int = 10,
    ) -> list[MedicationCandidate]:
        """Return approximate RxNorm matches for misspelled or noisy text."""
        cleaned = _clean_query(term)
        if not cleaned:
            return []

        payload = self._request_json(
            "/approximateTerm.json",
            {"maxEntries": str(max_entries), "option": "1", "term": cleaned},
        )
        approx_group = payload.get("approximateGroup")
        if not isinstance(approx_group, dict):
            raise RxNavResponseError("Malformed RxNav response: missing approximateGroup object")

        raw_candidates = approx_group.get("candidate") or []
        if isinstance(raw_candidates, dict):
            raw_candidates = [raw_candidates]
        if not isinstance(raw_candidates, list):
            raise RxNavResponseError("Malformed RxNav response: candidate must be a list")

        results: list[MedicationCandidate] = []
        for raw_candidate in raw_candidates:
            if not isinstance(raw_candidate, dict):
                raise RxNavResponseError(
                    "Malformed RxNav response: candidate entries must be objects"
                )
            rxcui = raw_candidate.get("rxcui")
            if not rxcui:
                continue
            summary = self._get_summary_properties(str(rxcui))
            results.append(
                MedicationCandidate(
                    query=cleaned,
                    rxcui=str(rxcui),
                    candidate_name=summary.get("name"),
                    match_source="approximateTerm",
                    match_method="approximate",
                    rank=_parse_int(raw_candidate.get("rank")),
                    score=_parse_float(raw_candidate.get("score")),
                    term_type=summary.get("tty"),
                    properties=_summary_to_property_dict(summary),
                    evidence={
                        "approximate_source": raw_candidate.get("source"),
                        "approximate_rxaui": raw_candidate.get("rxaui"),
                        "rxnav_input_term": approx_group.get("inputTerm"),
                    },
                )
            )
        return results

    def get_all_properties(self, rxcui: str) -> RxNormProperties:
        """Fetch all available properties for a given RxCUI."""
        rxcui_text = str(rxcui).strip()
        if not rxcui_text:
            raise ValueError("rxcui must be non-empty")

        summary = self._get_summary_properties(rxcui_text)
        payload = self._request_json(
            f"/rxcui/{rxcui_text}/allProperties.json",
            {"prop": "all"},
        )
        prop_group = payload.get("propConceptGroup")
        if not isinstance(prop_group, dict):
            raise RxNavResponseError("Malformed RxNav response: missing propConceptGroup object")

        raw_props = prop_group.get("propConcept") or []
        if isinstance(raw_props, dict):
            raw_props = [raw_props]
        if not isinstance(raw_props, list):
            raise RxNavResponseError("Malformed RxNav response: propConcept must be a list")

        flat_props: dict[str, list[str]] = {}
        grouped_props: dict[str, dict[str, list[str]]] = {}
        for item in raw_props:
            if not isinstance(item, dict):
                raise RxNavResponseError(
                    "Malformed RxNav response: property entries must be objects"
                )
            prop_name = item.get("propName")
            prop_value = item.get("propValue")
            prop_category = item.get("propCategory", "UNKNOWN")
            if not prop_name or prop_value in (None, ""):
                continue
            flat_props.setdefault(str(prop_name), []).append(str(prop_value))
            category_bucket = grouped_props.setdefault(str(prop_category), {})
            category_bucket.setdefault(str(prop_name), []).append(str(prop_value))

        term_type = summary.get("tty") or _first_property(flat_props, "TTY")
        candidate_name = (
            summary.get("name")
            or _first_property(flat_props, "RxNorm Name")
            or _first_property(flat_props, "RXNAV_STR")
        )
        return RxNormProperties(
            rxcui=rxcui_text,
            candidate_name=candidate_name,
            synonym=summary.get("synonym"),
            term_type=term_type,
            properties=flat_props,
            property_categories=grouped_props,
        )

    def resolve_medication_candidates(
        self,
        query: str,
        generic_name: str | None = None,
        brand_name: str | None = None,
        route: str | None = None,
        form: str | None = None,
        max_entries: int = 10,
    ) -> MedicationResolutionResult:
        """Resolve a medication query into ranked, property-enriched RxNorm candidates."""
        cleaned_query = _clean_query(query)
        if not cleaned_query:
            return MedicationResolutionResult(
                query=query,
                generic_name=generic_name,
                brand_name=brand_name,
                route=route,
                form=form,
                status="no_match",
                candidates=(),
            )

        query_variants = self._build_query_variants(
            cleaned_query,
            generic_name=generic_name,
            brand_name=brand_name,
            route=route,
            form=form,
        )

        raw_candidates: dict[str, dict[str, Any]] = {}
        for field_name, variant in query_variants:
            for candidate in self.find_rxcui_by_string(variant, SearchMode.EXACT_OR_NORMALIZED):
                self._merge_raw_candidate(raw_candidates, candidate, field_name, variant)

        if not raw_candidates:
            for field_name, variant in query_variants:
                for candidate in self.get_approximate_matches(variant, max_entries=max_entries):
                    self._merge_raw_candidate(raw_candidates, candidate, field_name, variant)

        resolved_candidates: list[MedicationCandidate] = []
        for bucket in raw_candidates.values():
            base_candidate: MedicationCandidate = bucket["candidate"]
            source_queries: list[dict[str, Any]] = bucket["source_queries"]
            props = self.get_all_properties(base_candidate.rxcui)
            resolved_candidates.append(
                self._build_resolved_candidate(
                    base_candidate,
                    props,
                    source_queries=source_queries,
                    generic_name=generic_name,
                    brand_name=brand_name,
                    route=route,
                    form=form,
                )
            )

        resolved_candidates.sort(key=self._candidate_sort_key)
        return MedicationResolutionResult(
            query=cleaned_query,
            generic_name=generic_name,
            brand_name=brand_name,
            route=route,
            form=form,
            status="ok" if resolved_candidates else "no_match",
            candidates=tuple(resolved_candidates[:max_entries]),
        )

    def _default_cache_dir(self) -> Path:
        return project_root() / "data" / "vocab" / "rxnav_cache"

    def _build_query_variants(
        self,
        query: str,
        *,
        generic_name: str | None,
        brand_name: str | None,
        route: str | None,
        form: str | None,
    ) -> list[tuple[str, str]]:
        variants: list[tuple[str, str]] = [("query", query)]
        if generic_name:
            variants.append(("generic_name", generic_name))
        if brand_name:
            variants.append(("brand_name", brand_name))
        if generic_name and form:
            variants.append(("generic_plus_form", f"{generic_name} {form}"))
        if generic_name and route and form:
            variants.append(("generic_plus_route_form", f"{generic_name} {route} {form}"))
        if brand_name and form:
            variants.append(("brand_plus_form", f"{brand_name} {form}"))
        if brand_name and route and form:
            variants.append(("brand_plus_route_form", f"{brand_name} {route} {form}"))

        deduped: list[tuple[str, str]] = []
        seen: set[str] = set()
        for field_name, variant in variants:
            cleaned = _clean_query(variant)
            if not cleaned or cleaned in seen:
                continue
            seen.add(cleaned)
            deduped.append((field_name, cleaned))
        return deduped

    def _merge_raw_candidate(
        self,
        buckets: dict[str, dict[str, Any]],
        candidate: MedicationCandidate,
        field_name: str,
        variant: str,
    ) -> None:
        bucket = buckets.setdefault(
            candidate.rxcui,
            {
                "candidate": candidate,
                "source_queries": [],
            },
        )
        bucket["source_queries"].append(
            {
                "field": field_name,
                "text": variant,
                "match_source": candidate.match_source,
                "match_method": candidate.match_method,
                "rank": candidate.rank,
                "score": candidate.score,
            }
        )

    def _build_resolved_candidate(
        self,
        base_candidate: MedicationCandidate,
        props: RxNormProperties,
        *,
        source_queries: list[dict[str, Any]],
        generic_name: str | None,
        brand_name: str | None,
        route: str | None,
        form: str | None,
    ) -> MedicationCandidate:
        name_text = props.candidate_name or base_candidate.candidate_name
        searchable_text = " ".join(
            part
            for part in [
                name_text or "",
                props.synonym or "",
                " ".join(_flatten_property_values(props.properties)),
            ]
            if part
        )
        general_cardinality = _first_property(props.properties, "GENERAL_CARDINALITY")
        candidate_kind = _classify_candidate_kind(props.term_type)
        query_overlap = _token_overlap_ratio(base_candidate.query, searchable_text)
        generic_match = _field_matches(generic_name, searchable_text)
        brand_match = _field_matches(brand_name, searchable_text)
        route_match = _field_matches(route, searchable_text)
        form_match = _field_matches(form, searchable_text)
        combination_requested = _looks_like_combination(
            base_candidate.query,
            generic_name,
            brand_name,
        )
        combination_candidate = _is_combination_candidate(
            props.term_type,
            general_cardinality,
            name_text,
        )
        evidence = {
            "source_queries": source_queries,
            "requested_context": {
                "generic_name": generic_name,
                "brand_name": brand_name,
                "route": route,
                "form": form,
            },
            "candidate_kind": candidate_kind,
            "general_cardinality": general_cardinality,
            "generic_name_match": generic_match,
            "brand_name_match": brand_match,
            "route_match": route_match,
            "form_match": form_match,
            "query_token_overlap": query_overlap,
            "product_signal_requested": _looks_like_product_request(
                base_candidate.query,
                route=route,
                form=form,
            ),
            "combination_requested": combination_requested,
            "combination_candidate": combination_candidate,
        }
        return MedicationCandidate(
            query=base_candidate.query,
            rxcui=base_candidate.rxcui,
            candidate_name=name_text,
            match_source=base_candidate.match_source,
            match_method=base_candidate.match_method,
            rank=base_candidate.rank,
            score=base_candidate.score,
            term_type=props.term_type or base_candidate.term_type,
            properties=props.properties,
            evidence=evidence,
        )

    def _candidate_sort_key(self, candidate: MedicationCandidate) -> tuple[Any, ...]:
        evidence = candidate.evidence
        query_overlap = evidence.get("query_token_overlap") or 0.0
        product_requested = bool(evidence.get("product_signal_requested"))
        combination_requested = bool(evidence.get("combination_requested"))
        candidate_kind = evidence.get("candidate_kind")
        combination_candidate = bool(evidence.get("combination_candidate"))

        source_priority = 0 if candidate.match_source == "findRxcuiByString" else 1
        method_priority = {
            "exact": 0,
            "exact_or_normalized": 1,
            "normalized": 2,
            "approximate": 3,
        }.get(candidate.match_method, 4)
        generic_penalty = _bool_penalty(evidence.get("generic_name_match"))
        brand_penalty = _bool_penalty(evidence.get("brand_name_match"))
        route_penalty = _bool_penalty(evidence.get("route_match"))
        form_penalty = _bool_penalty(evidence.get("form_match"))
        product_penalty = 0
        if product_requested and candidate_kind not in {"clinical_product", "branded_product"}:
            product_penalty = 1
        if not product_requested and candidate_kind in {"clinical_product", "branded_product"}:
            product_penalty = 1
        combination_penalty = 0
        if combination_requested and not combination_candidate:
            combination_penalty = 1
        if not combination_requested and combination_candidate:
            combination_penalty = 1

        return (
            source_priority,
            method_priority,
            generic_penalty,
            brand_penalty,
            route_penalty,
            form_penalty,
            product_penalty,
            combination_penalty,
            -(candidate.score or 0.0),
            1.0 - query_overlap,
            candidate.rank if candidate.rank is not None else 999,
            candidate.candidate_name or "",
            candidate.rxcui,
        )

    def _request_json(self, path: str, params: dict[str, str]) -> dict[str, Any]:
        url = self._build_url(path, params)
        cached = self._get_cached_payload(url)
        if cached is not None:
            return cached

        headers = {
            "Accept": "application/json",
            "User-Agent": self._user_agent,
        }
        body = ""
        for attempt in range(self.max_retries + 1):
            self._respect_min_interval()
            try:
                status_code, body = self._http_get(url, headers, self.timeout_seconds)
            except HTTPError as exc:
                status_code = exc.code
                body = exc.read().decode("utf-8", errors="replace")
                self._last_request_at = self._monotonic()
                if status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    self._sleep(self.backoff_seconds * (attempt + 1))
                    continue
                raise RxNavHTTPError(status_code, url, body) from exc
            except URLError as exc:
                self._last_request_at = self._monotonic()
                if attempt < self.max_retries:
                    self._sleep(self.backoff_seconds * (attempt + 1))
                    continue
                raise RxNavTransportError(f"RxNav request failed: {url} :: {exc}") from exc
            except OSError as exc:
                self._last_request_at = self._monotonic()
                if attempt < self.max_retries:
                    self._sleep(self.backoff_seconds * (attempt + 1))
                    continue
                raise RxNavTransportError(f"RxNav request failed: {url} :: {exc}") from exc

            self._last_request_at = self._monotonic()
            if status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                self._sleep(self.backoff_seconds * (attempt + 1))
                continue
            if status_code >= 400:
                raise RxNavHTTPError(status_code, url, body)
            break

        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            raise RxNavResponseError(f"Failed to decode RxNav JSON from {url}") from exc

        self._store_cached_payload(url, payload)
        return copy.deepcopy(payload)

    def _get_summary_properties(self, rxcui: str) -> dict[str, str]:
        payload = self._request_json(f"/rxcui/{rxcui}/properties.json", {})
        properties = payload.get("properties")
        if not isinstance(properties, dict):
            raise RxNavResponseError("Malformed RxNav response: missing properties object")
        return {
            "name": _string_or_none(properties.get("name")),
            "synonym": _string_or_none(properties.get("synonym")),
            "tty": _string_or_none(properties.get("tty")),
            "language": _string_or_none(properties.get("language")),
            "suppress": _string_or_none(properties.get("suppress")),
            "umlscui": _string_or_none(properties.get("umlscui")),
        }

    def _classify_find_match(
        self,
        search_mode: SearchMode,
        query: str,
        candidate_name: str | None,
    ) -> str:
        if search_mode in {SearchMode.APPROXIMATE, SearchMode.APPROXIMATE_FRIENDLY}:
            return "approximate"
        if search_mode is SearchMode.EXACT:
            return "exact"
        if search_mode is SearchMode.NORMALIZED:
            return "normalized"
        if candidate_name and _normalize_text(query) == _normalize_text(candidate_name):
            return "exact"
        return "exact_or_normalized"

    def _build_url(self, path: str, params: dict[str, str]) -> str:
        normalized_path = path if path.startswith("/") else f"/{path}"
        encoded = urlencode(sorted(params.items()))
        if encoded:
            return f"{self.base_url}{normalized_path}?{encoded}"
        return f"{self.base_url}{normalized_path}"

    def _respect_min_interval(self) -> None:
        if self.min_interval_seconds <= 0:
            return
        elapsed = self._monotonic() - self._last_request_at
        remaining = self.min_interval_seconds - elapsed
        if remaining > 0:
            self._sleep(remaining)

    def _get_cached_payload(self, url: str) -> dict[str, Any] | None:
        if url in self._memory_cache:
            return copy.deepcopy(self._memory_cache[url])
        if not self.use_disk_cache:
            return None
        cache_path = self.cache_dir / f"{_cache_key(url)}.json"
        if not cache_path.exists():
            return None
        try:
            with cache_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (json.JSONDecodeError, OSError):
            logger.warning("Ignoring unreadable RxNav cache file: %s", cache_path)
            return None
        self._memory_cache[url] = payload
        return copy.deepcopy(payload)

    def _store_cached_payload(self, url: str, payload: dict[str, Any]) -> None:
        self._memory_cache[url] = copy.deepcopy(payload)
        if not self.use_disk_cache:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = self.cache_dir / f"{_cache_key(url)}.json"
        temp_path = cache_path.with_suffix(".tmp")
        with temp_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True)
        temp_path.replace(cache_path)


_DEFAULT_CLIENT: RxNavClient | None = None


def get_default_client() -> RxNavClient:
    global _DEFAULT_CLIENT
    if _DEFAULT_CLIENT is None:
        _DEFAULT_CLIENT = RxNavClient()
    return _DEFAULT_CLIENT


def find_rxcui_by_string(
    name: str,
    search_mode: SearchMode | str = SearchMode.EXACT_OR_NORMALIZED,
) -> list[MedicationCandidate]:
    return get_default_client().find_rxcui_by_string(name, search_mode=search_mode)


def get_approximate_matches(term: str, max_entries: int = 10) -> list[MedicationCandidate]:
    return get_default_client().get_approximate_matches(term, max_entries=max_entries)


def get_all_properties(rxcui: str) -> RxNormProperties:
    return get_default_client().get_all_properties(rxcui)


def resolve_medication_candidates(
    query: str,
    generic_name: str | None = None,
    brand_name: str | None = None,
    route: str | None = None,
    form: str | None = None,
    max_entries: int = 10,
) -> MedicationResolutionResult:
    return get_default_client().resolve_medication_candidates(
        query,
        generic_name=generic_name,
        brand_name=brand_name,
        route=route,
        form=form,
        max_entries=max_entries,
    )


def _cache_key(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()


def _clean_query(value: str | None) -> str:
    return re.sub(r"\s+", " ", (value or "").strip())


def _string_or_none(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _summary_to_property_dict(summary: dict[str, str]) -> dict[str, list[str]]:
    props: dict[str, list[str]] = {}
    if summary.get("tty"):
        props["TTY"] = [summary["tty"]]
    if summary.get("synonym"):
        props["SYNONYM"] = [summary["synonym"]]
    return props


def _flatten_property_values(properties: dict[str, list[str]]) -> list[str]:
    values: list[str] = []
    for prop_values in properties.values():
        values.extend(prop_values)
    return values


def _first_property(properties: dict[str, list[str]], key: str) -> str | None:
    values = properties.get(key)
    if not values:
        return None
    return values[0]


def _normalize_text(text: str | None) -> str:
    tokens = [
        token
        for token in _TOKEN_RE.findall((text or "").lower())
        if token not in _STOP_TOKENS
    ]
    return " ".join(tokens)


def _token_set(text: str | None) -> set[str]:
    return set(_normalize_text(text).split())


def _token_overlap_ratio(left: str | None, right: str | None) -> float:
    left_tokens = _token_set(left)
    right_tokens = _token_set(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens)


def _field_matches(expected: str | None, searchable_text: str) -> bool | None:
    expected_tokens = _token_set(expected)
    if not expected_tokens:
        return None
    searchable_tokens = _token_set(searchable_text)
    return expected_tokens.issubset(searchable_tokens)


def _looks_like_product_request(
    query: str,
    *,
    route: str | None,
    form: str | None,
) -> bool:
    if route or form:
        return True
    normalized_query = _normalize_text(query)
    return bool(re.search(r"\b\d+(\.\d+)?\b", normalized_query)) or any(
        token in normalized_query.split()
        for token in {"tablet", "capsule", "solution", "suspension", "injection", "inhaler"}
    )


def _looks_like_combination(*values: str | None) -> bool:
    for value in values:
        if not value:
            continue
        normalized = value.lower()
        if "/" in normalized or " with " in normalized or " and " in normalized:
            return True
    return False


def _is_combination_candidate(
    term_type: str | None,
    general_cardinality: str | None,
    candidate_name: str | None,
) -> bool:
    if general_cardinality and general_cardinality.upper() != "SINGLE":
        return True
    if term_type in _COMBINATION_INGREDIENT_TTYS:
        return True
    return _looks_like_combination(candidate_name)


def _classify_candidate_kind(term_type: str | None) -> str:
    if term_type in _INGREDIENT_TTYS:
        return "ingredient"
    if term_type in _COMBINATION_INGREDIENT_TTYS:
        return "combination_ingredient"
    if term_type in _PRODUCT_TTYS:
        return "clinical_product"
    if term_type in _BRAND_PRODUCT_TTYS:
        return "branded_product"
    if term_type in _BRAND_TTYS:
        return "brand_name"
    return "unknown"


def _parse_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(str(value))
    except ValueError:
        return None


def _parse_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(str(value))
    except ValueError:
        return None


def _bool_penalty(value: bool | None) -> int:
    if value is None or value is True:
        return 0
    return 1
