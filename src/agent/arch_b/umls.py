"""Deterministic UMLS REST API wrapper for Architecture B terminology lookup."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

from dotenv import load_dotenv

from src.utils.config import project_root

DEFAULT_UMLS_BASE_URL = "https://uts-ws.nlm.nih.gov/rest"
DEFAULT_UMLS_RELEASE = "current"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_PAGE_SIZE = 100
DEFAULT_MIN_REQUEST_INTERVAL_SECONDS = 0.1

_SEARCH_TYPES = {"words", "exact"}
_RETURN_ID_TYPES = {"code", "sourceUi", "concept"}
_NO_RESULTS_NAMES = {"NO RESULTS", "NONE"}


class UmlsError(RuntimeError):
    """Base class for UMLS client failures."""


class UmlsConfigurationError(UmlsError):
    """Raised when required client configuration is missing or invalid."""


class UmlsAuthError(UmlsError):
    """Raised when the UMLS API rejects the configured API key."""


class UmlsApiError(UmlsError):
    """Raised when the UMLS API returns a non-auth HTTP error."""


class UmlsPayloadError(UmlsError):
    """Raised when a UMLS response cannot be parsed into the expected contract."""


class UmlsTransport(Protocol):
    """Transport protocol used by the client for HTTP GET requests."""

    def get(self, url: str, *, timeout: float) -> "UmlsHttpResponse":
        """Fetch a URL and return an HTTP-like response."""


@dataclass(frozen=True)
class UmlsHttpResponse:
    """HTTP response abstraction used by the injectable transport."""

    status_code: int
    body: bytes
    headers: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class UmlsSearchCandidate:
    """Normalized search result candidate from a source-specific UMLS query."""

    query: str
    source: str
    search_type: str
    return_id_type: str
    input_type: str | None
    ui: str | None
    source_ui: str | None
    code: str | None
    cui: str | None
    name: str | None
    root_source: str | None
    uri: str | None
    raw_rank: str | int | None
    raw_order: str | int | None
    obsolete: bool | None
    suppressible: bool | None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict contract."""
        return asdict(self)


@dataclass(frozen=True)
class UmlsSourceRecord:
    """Normalized source record detail from the UMLS content API."""

    source: str
    source_ui: str
    ui: str | None
    code: str | None
    cui: str | None
    name: str | None
    preferred_label: str | None
    root_source: str | None
    uri: str | None
    class_type: str | None
    atom_count: int | None
    attribute_count: int | None
    relation_count: int | None
    atoms_uri: str | None
    attributes_uri: str | None
    relations_uri: str | None
    raw_rank: str | int | None
    raw_order: str | int | None
    obsolete: bool | None
    suppressible: bool | None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict contract."""
        return asdict(self)


@dataclass(frozen=True)
class UmlsSourceAtom:
    """Normalized atom evidence linked to a source record."""

    source: str
    source_ui: str
    atom_ui: str | None
    code: str | None
    cui: str | None
    name: str | None
    root_source: str | None
    term_type: str | None
    language: str | None
    uri: str | None
    raw_rank: str | int | None
    raw_order: str | int | None
    obsolete: bool | None
    suppressible: bool | None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict contract."""
        return asdict(self)


@dataclass(frozen=True)
class UmlsAttribute:
    """Normalized source attribute evidence linked to a source record."""

    source: str
    source_ui: str
    attribute_ui: str | None
    name: str | None
    value: str | None
    root_source: str | None
    uri: str | None
    raw_rank: str | int | None
    raw_order: str | int | None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict contract."""
        return asdict(self)


@dataclass(frozen=True)
class UmlsRelation:
    """Normalized source relation evidence linked to a source record."""

    source: str
    source_ui: str
    relation_ui: str | None
    relation_label: str | None
    additional_relation_label: str | None
    related_ui: str | None
    related_id_name: str | None
    root_source: str | None
    uri: str | None
    raw_rank: str | int | None
    raw_order: str | int | None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict contract."""
        return asdict(self)


@dataclass(frozen=True)
class UmlsCuiRecord:
    """Normalized concept detail from the UMLS content API."""

    cui: str
    name: str | None
    uri: str | None
    atoms_uri: str | None
    definitions_uri: str | None
    relations_uri: str | None
    semantic_types: list[str]
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict contract."""
        return asdict(self)


class UrllibUmlsTransport:
    """Default UMLS transport backed by urllib from the standard library."""

    def get(self, url: str, *, timeout: float) -> UmlsHttpResponse:
        request = Request(
            url,
            headers={
                "Accept": "application/json",
                "User-Agent": "agentic-etl-benchmark/umls-client",
            },
            method="GET",
        )
        try:
            with urlopen(request, timeout=timeout) as response:  # noqa: S310
                return UmlsHttpResponse(
                    status_code=getattr(response, "status", 200),
                    body=response.read(),
                    headers=dict(response.headers.items()),
                )
        except HTTPError as exc:
            return UmlsHttpResponse(
                status_code=exc.code,
                body=exc.read(),
                headers=dict(exc.headers.items()),
            )
        except URLError as exc:
            raise UmlsApiError(f"Failed to reach UMLS API: {exc.reason}") from exc


class UmlsClient:
    """Deterministic wrapper around the official UMLS REST API."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        release: str | None = None,
        base_url: str | None = None,
        cache_dir: str | Path | None = None,
        cache_enabled: bool = True,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        page_size: int = DEFAULT_PAGE_SIZE,
        min_request_interval_seconds: float = DEFAULT_MIN_REQUEST_INTERVAL_SECONDS,
        transport: UmlsTransport | None = None,
        sleeper: Any | None = None,
    ) -> None:
        load_dotenv(project_root() / ".env")

        resolved_key = (
            api_key
            or os.getenv("UMLS_API_KEY")
            or os.getenv("UTS_API_KEY")
            or ""
        ).strip()
        if not resolved_key:
            raise UmlsConfigurationError(
                "Missing UMLS API key. Set UMLS_API_KEY or UTS_API_KEY."
            )
        if timeout_seconds <= 0:
            raise UmlsConfigurationError("timeout_seconds must be positive.")
        if page_size <= 0:
            raise UmlsConfigurationError("page_size must be positive.")
        if min_request_interval_seconds < 0:
            raise UmlsConfigurationError(
                "min_request_interval_seconds cannot be negative."
            )

        self.api_key = resolved_key
        self.release = (release or os.getenv("UMLS_RELEASE") or DEFAULT_UMLS_RELEASE).strip()
        self.base_url = (
            base_url or os.getenv("UMLS_API_BASE_URL") or DEFAULT_UMLS_BASE_URL
        ).rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.page_size = page_size
        self.min_request_interval_seconds = min_request_interval_seconds
        self.transport = transport or UrllibUmlsTransport()
        self.sleeper = sleeper or time.sleep
        self.cache_enabled = cache_enabled
        self.cache_dir = self._resolve_cache_dir(cache_dir)
        self._rate_lock = threading.Lock()
        self._last_request_timestamp = 0.0

        if self.cache_enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def search_source_candidates(
        self,
        query: str,
        source: str,
        *,
        search_type: str = "words",
        return_id_type: str = "code",
        input_type: str | None = None,
    ) -> list[UmlsSearchCandidate]:
        """Search source-scoped candidates from the UMLS search endpoint."""
        normalized_query = self._require_non_empty(query, "query")
        normalized_source = self._normalize_source(source)

        if search_type not in _SEARCH_TYPES:
            raise ValueError(
                f"Unsupported search_type {search_type!r}. Expected one of {_SEARCH_TYPES}."
            )
        if return_id_type not in _RETURN_ID_TYPES:
            raise ValueError(
                "Unsupported return_id_type "
                f"{return_id_type!r}. Expected one of {_RETURN_ID_TYPES}."
            )

        params: dict[str, str] = {
            "string": normalized_query,
            "sabs": normalized_source,
            "searchType": search_type,
            "returnIdType": return_id_type,
        }
        if input_type is not None:
            params["inputType"] = input_type.strip()

        raw_results = self._get_paginated_results(f"/search/{self.release}", params)
        normalized: list[UmlsSearchCandidate] = []
        for item in raw_results:
            if self._is_no_results_item(item):
                continue
            raw_ui = self._clean_str(item.get("ui"))
            normalized.append(
                UmlsSearchCandidate(
                    query=normalized_query,
                    source=normalized_source,
                    search_type=search_type,
                    return_id_type=return_id_type,
                    input_type=input_type,
                    ui=raw_ui,
                    source_ui=self._normalize_search_source_ui(raw_ui, item, return_id_type),
                    code=self._normalize_search_code(raw_ui, item, return_id_type),
                    cui=self._normalize_search_cui(raw_ui, item, return_id_type),
                    name=self._clean_str(item.get("name")),
                    root_source=self._clean_str(item.get("rootSource")) or normalized_source,
                    uri=self._clean_str(item.get("uri")),
                    raw_rank=self._coerce_rank(item),
                    raw_order=self._coerce_order(item),
                    obsolete=self._coerce_bool(item.get("obsolete")),
                    suppressible=self._coerce_bool(item.get("suppressible")),
                    raw=dict(item),
                )
            )
        return normalized

    def get_source_record(self, source: str, source_ui: str) -> UmlsSourceRecord:
        """Fetch a normalized source record by source abbreviation and source UI."""
        normalized_source = self._normalize_source(source)
        normalized_source_ui = self._require_non_empty(source_ui, "source_ui")
        record = self._get_record(
            f"/content/{self.release}/source/{normalized_source}/{normalized_source_ui}"
        )
        return self._normalize_source_record(normalized_source, normalized_source_ui, record)

    def get_source_atoms(self, source: str, source_ui: str) -> list[UmlsSourceAtom]:
        """Fetch atom evidence linked to a source record."""
        normalized_source = self._normalize_source(source)
        normalized_source_ui = self._require_non_empty(source_ui, "source_ui")
        items = self._get_paginated_results(
            f"/content/{self.release}/source/{normalized_source}/{normalized_source_ui}/atoms",
            {},
        )
        return [
            UmlsSourceAtom(
                source=normalized_source,
                source_ui=normalized_source_ui,
                atom_ui=self._clean_str(item.get("ui")),
                code=(
                    self._normalize_identifier(item.get("code"))
                ),
                cui=(
                    self._extract_ui_from_uri(item.get("concept"))
                    or self._clean_str(item.get("cui"))
                ),
                name=self._clean_str(item.get("name")),
                root_source=self._clean_str(item.get("rootSource")) or normalized_source,
                term_type=self._clean_str(item.get("termType")),
                language=self._clean_str(item.get("language")),
                uri=self._clean_str(item.get("uri")),
                raw_rank=self._coerce_rank(item),
                raw_order=self._coerce_order(item),
                obsolete=self._coerce_bool(item.get("obsolete")),
                suppressible=self._coerce_bool(item.get("suppressible")),
                raw=dict(item),
            )
            for item in items
            if not self._is_no_results_item(item)
        ]

    def get_source_attributes(self, source: str, source_ui: str) -> list[UmlsAttribute]:
        """Fetch attribute evidence linked to a source record."""
        normalized_source = self._normalize_source(source)
        normalized_source_ui = self._require_non_empty(source_ui, "source_ui")
        items = self._get_paginated_results(
            f"/content/{self.release}/source/{normalized_source}/{normalized_source_ui}/attributes",
            {},
        )
        return [
            UmlsAttribute(
                source=normalized_source,
                source_ui=normalized_source_ui,
                attribute_ui=self._clean_str(item.get("ui")),
                name=self._clean_str(item.get("name"))
                or self._clean_str(item.get("attributeName")),
                value=self._clean_str(item.get("value"))
                or self._clean_str(item.get("attributeValue")),
                root_source=self._clean_str(item.get("rootSource")) or normalized_source,
                uri=self._clean_str(item.get("uri")),
                raw_rank=self._coerce_rank(item),
                raw_order=self._coerce_order(item),
                raw=dict(item),
            )
            for item in items
            if not self._is_no_results_item(item)
        ]

    def get_source_relations(self, source: str, source_ui: str) -> list[UmlsRelation]:
        """Fetch relation evidence linked to a source record."""
        normalized_source = self._normalize_source(source)
        normalized_source_ui = self._require_non_empty(source_ui, "source_ui")
        items = self._get_paginated_results(
            f"/content/{self.release}/source/{normalized_source}/{normalized_source_ui}/relations",
            {},
        )
        return [
            UmlsRelation(
                source=normalized_source,
                source_ui=normalized_source_ui,
                relation_ui=self._clean_str(item.get("ui")),
                relation_label=self._clean_str(item.get("relationLabel")),
                additional_relation_label=self._clean_str(item.get("additionalRelationLabel")),
                related_ui=self._extract_related_ui(item),
                related_id_name=self._clean_str(item.get("relatedIdName")),
                root_source=self._clean_str(item.get("rootSource")) or normalized_source,
                uri=self._clean_str(item.get("uri")),
                raw_rank=self._coerce_rank(item),
                raw_order=self._coerce_order(item),
                raw=dict(item),
            )
            for item in items
            if not self._is_no_results_item(item)
        ]

    def get_cui_record(self, cui: str) -> UmlsCuiRecord:
        """Fetch a normalized concept record by CUI."""
        normalized_cui = self._require_non_empty(cui, "cui")
        record = self._get_record(f"/content/{self.release}/CUI/{normalized_cui}")
        semantic_types = []
        for item in record.get("semanticTypes", []):
            if isinstance(item, dict):
                name = self._clean_str(item.get("name"))
                if name is not None:
                    semantic_types.append(name)
        return UmlsCuiRecord(
            cui=normalized_cui,
            name=self._clean_str(record.get("name")),
            uri=self._clean_str(record.get("uri")),
            atoms_uri=self._extract_related_uri(record.get("atoms")),
            definitions_uri=self._extract_related_uri(record.get("definitions")),
            relations_uri=self._extract_related_uri(record.get("relations")),
            semantic_types=semantic_types,
            raw=dict(record),
        )

    def _get_record(self, path: str) -> dict[str, Any]:
        payload = self._request_json(path, {})
        if "result" not in payload or not isinstance(payload["result"], dict):
            raise UmlsPayloadError(f"Expected object result for {path}, received {payload!r}")
        result = payload["result"]
        if self._is_no_results_item(result):
            raise UmlsApiError(f"UMLS returned no record for path {path}.")
        return result

    def _get_paginated_results(
        self,
        path: str,
        params: Mapping[str, str],
    ) -> list[dict[str, Any]]:
        page_number = 1
        results: list[dict[str, Any]] = []
        while True:
            page_payload = self._request_json(
                path,
                {
                    **params,
                    "pageNumber": str(page_number),
                    "pageSize": str(self.page_size),
                },
            )
            page_results = self._extract_result_list(page_payload, path)
            results.extend(page_results)
            page_count = self._coerce_int(page_payload.get("pageCount")) or 1
            if page_number >= page_count:
                return results
            page_number += 1

    def _request_json(self, path: str, params: Mapping[str, str]) -> dict[str, Any]:
        url = self._build_url(path, params)
        cache_path = self._cache_path(path, params)
        if self.cache_enabled and cache_path.exists():
            try:
                return json.loads(cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                cache_path.unlink(missing_ok=True)

        self._respect_rate_limit()
        response = self.transport.get(url, timeout=self.timeout_seconds)
        payload = self._decode_payload(path, response)

        if self.cache_enabled:
            cache_path.write_text(
                json.dumps(payload, sort_keys=True, indent=2),
                encoding="utf-8",
            )
        return payload

    def _decode_payload(self, path: str, response: UmlsHttpResponse) -> dict[str, Any]:
        if response.status_code in {401, 403}:
            raise UmlsAuthError(
                "UMLS API authentication failed. "
                "Check UMLS_API_KEY or UTS_API_KEY."
            )
        if response.status_code >= 400:
            body = response.body.decode("utf-8", errors="replace").strip()
            raise UmlsApiError(
                f"UMLS API returned HTTP {response.status_code} for {path}: {body or 'empty body'}"
            )
        try:
            payload = json.loads(response.body.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise UmlsPayloadError(f"UMLS returned malformed JSON for {path}.") from exc
        if not isinstance(payload, dict):
            raise UmlsPayloadError(
                f"Expected JSON object payload for {path}, "
                f"received {type(payload)!r}."
            )
        return payload

    def _build_url(self, path: str, params: Mapping[str, str]) -> str:
        normalized_path = path if path.startswith("/") else f"/{path}"
        encoded_params = urlencode(
            {
                **dict(sorted(params.items())),
                "apiKey": self.api_key,
            }
        )
        return f"{self.base_url}{normalized_path}?{encoded_params}"

    def _cache_path(self, path: str, params: Mapping[str, str]) -> Path:
        digest_input = json.dumps(
            {
                "base_url": self.base_url,
                "release": self.release,
                "path": path,
                "params": dict(sorted(params.items())),
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(digest_input.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _respect_rate_limit(self) -> None:
        if self.min_request_interval_seconds == 0:
            return
        with self._rate_lock:
            elapsed = time.monotonic() - self._last_request_timestamp
            remaining = self.min_request_interval_seconds - elapsed
            if remaining > 0:
                self.sleeper(remaining)
            self._last_request_timestamp = time.monotonic()

    def _extract_result_list(
        self,
        payload: Mapping[str, Any],
        path: str,
    ) -> list[dict[str, Any]]:
        if "result" not in payload:
            raise UmlsPayloadError(f"Missing 'result' in payload for {path}.")
        result = payload["result"]
        if isinstance(result, dict) and "results" in result:
            items = result["results"]
        else:
            items = result
        if not isinstance(items, list):
            raise UmlsPayloadError(f"Expected list result for {path}, received {items!r}.")
        normalized: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                raise UmlsPayloadError(f"Expected list of objects for {path}, received {item!r}.")
            normalized.append(item)
        return normalized

    def _normalize_source_record(
        self,
        source: str,
        source_ui: str,
        record: Mapping[str, Any],
    ) -> UmlsSourceRecord:
        preferred_label = None
        default_preferred_atom = record.get("defaultPreferredAtom")
        if isinstance(default_preferred_atom, dict):
            preferred_label = self._clean_str(default_preferred_atom.get("name"))
        if preferred_label is None:
            preferred_label = self._clean_str(record.get("name"))

        return UmlsSourceRecord(
            source=source,
            source_ui=source_ui,
            ui=self._clean_str(record.get("ui")),
            code=self._normalize_identifier(record.get("code")) or source_ui,
            cui=self._extract_ui_from_uri(record.get("concept"))
            or self._clean_str(record.get("cui")),
            name=self._clean_str(record.get("name")),
            preferred_label=preferred_label,
            root_source=self._clean_str(record.get("rootSource")) or source,
            uri=self._clean_str(record.get("uri")),
            class_type=self._clean_str(record.get("classType")),
            atom_count=self._coerce_int(record.get("atomCount")),
            attribute_count=self._coerce_int(record.get("attributeCount")),
            relation_count=self._coerce_int(record.get("relationCount")),
            atoms_uri=self._extract_related_uri(record.get("atoms")),
            attributes_uri=self._extract_related_uri(record.get("attributes")),
            relations_uri=self._extract_related_uri(record.get("relations")),
            raw_rank=self._coerce_rank(record),
            raw_order=self._coerce_order(record),
            obsolete=self._coerce_bool(record.get("obsolete")),
            suppressible=self._coerce_bool(record.get("suppressible")),
            raw=dict(record),
        )

    def _extract_related_ui(self, relation: Mapping[str, Any]) -> str | None:
        return (
            self._extract_ui_from_uri(relation.get("relatedId"))
            or self._extract_ui_from_uri(relation.get("relatedFromId"))
            or self._extract_ui_from_uri(relation.get("relatedToId"))
        )

    @staticmethod
    def _require_non_empty(value: str, field_name: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError(f"{field_name} must be a non-empty string.")
        return normalized

    @staticmethod
    def _normalize_source(source: str) -> str:
        return UmlsClient._require_non_empty(source, "source").upper()

    @staticmethod
    def _clean_str(value: Any) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        if not cleaned or cleaned.upper() in _NO_RESULTS_NAMES:
            return None
        return cleaned

    @staticmethod
    def _coerce_bool(value: Any) -> bool | None:
        if value is None:
            return None
        if isinstance(value, bool):
            return value
        normalized = str(value).strip().lower()
        if normalized in {"true", "t", "1", "y", "yes"}:
            return True
        if normalized in {"false", "f", "0", "n", "no"}:
            return False
        return None

    @staticmethod
    def _coerce_int(value: Any) -> int | None:
        if value is None:
            return None
        try:
            return int(str(value).strip())
        except ValueError:
            return None

    @staticmethod
    def _coerce_rank(item: Mapping[str, Any]) -> str | int | None:
        for key in ("rank", "uiRank", "rootSourceRank", "score"):
            if key in item and item[key] not in (None, ""):
                return item[key]
        return None

    @staticmethod
    def _coerce_order(item: Mapping[str, Any]) -> str | int | None:
        for key in ("order", "rootSourceOrder"):
            if key in item and item[key] not in (None, ""):
                return item[key]
        return None

    @staticmethod
    def _is_no_results_item(item: Mapping[str, Any]) -> bool:
        ui = str(item.get("ui", "")).strip().upper()
        name = str(item.get("name", "")).strip().upper()
        return ui in _NO_RESULTS_NAMES or name in _NO_RESULTS_NAMES

    @staticmethod
    def _normalize_search_source_ui(
        raw_ui: str | None,
        item: Mapping[str, Any],
        return_id_type: str,
    ) -> str | None:
        if item.get("sourceUi") not in (None, ""):
            return str(item["sourceUi"]).strip()
        if return_id_type in {"code", "sourceUi"}:
            return raw_ui
        return None

    @staticmethod
    def _normalize_search_code(
        raw_ui: str | None,
        item: Mapping[str, Any],
        return_id_type: str,
    ) -> str | None:
        if item.get("code") not in (None, ""):
            return UmlsClient._normalize_identifier(item["code"])
        if return_id_type == "code":
            return raw_ui
        return None

    @staticmethod
    def _normalize_search_cui(
        raw_ui: str | None,
        item: Mapping[str, Any],
        return_id_type: str,
    ) -> str | None:
        if item.get("cui") not in (None, ""):
            return str(item["cui"]).strip()
        if return_id_type == "concept":
            return raw_ui
        return None

    @staticmethod
    def _extract_ui_from_uri(value: Any) -> str | None:
        if not value:
            return None
        raw_value = str(value).strip()
        parsed = urlparse(raw_value)
        if parsed.scheme not in {"http", "https"}:
            return None
        if not parsed.path:
            return None
        tail = parsed.path.rstrip("/").split("/")[-1]
        return tail or None

    @staticmethod
    def _normalize_identifier(value: Any) -> str | None:
        return UmlsClient._extract_ui_from_uri(value) or UmlsClient._clean_str(value)

    @staticmethod
    def _extract_related_uri(value: Any) -> str | None:
        if isinstance(value, dict):
            return UmlsClient._clean_str(value.get("uri"))
        return UmlsClient._clean_str(value)

    @staticmethod
    def _resolve_cache_dir(cache_dir: str | Path | None) -> Path:
        if cache_dir is not None:
            return Path(cache_dir)
        env_cache_dir = os.getenv("UMLS_CACHE_DIR")
        if env_cache_dir:
            return Path(env_cache_dir)
        return project_root() / ".cache" / "umls"
