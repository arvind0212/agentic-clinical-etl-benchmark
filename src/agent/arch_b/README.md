# Architecture B UMLS Tool

This package adds a standalone UMLS terminology-resolution dependency for the future Architecture B path. It is not imported by the current Architecture A runner.

## Environment

- `UMLS_API_KEY`: preferred UTS API key variable.
- `UTS_API_KEY`: fallback variable name.
- `UMLS_RELEASE`: optional release selector. Defaults to `current`.
- `UMLS_API_BASE_URL`: optional override. Defaults to `https://uts-ws.nlm.nih.gov/rest`.
- `UMLS_CACHE_DIR`: optional cache directory override. Defaults to `.cache/umls` under the repo root.

## Public Surface

Import from `src.agent.arch_b` or `src.agent.arch_b.umls`:

```python
from src.agent.arch_b.umls import UmlsClient

client = UmlsClient()
hits = client.search_source_candidates("glucose", "LNC", search_type="words")
record = client.get_source_record("LNC", "2345-7")
atoms = client.get_source_atoms("LNC", "2345-7")
attributes = client.get_source_attributes("LNC", "2345-7")
relations = client.get_source_relations("LNC", "2345-7")
```

Methods:

- `search_source_candidates(query, source, search_type="words"|"exact", return_id_type="code"|"sourceUi"|"concept", input_type=None) -> list[UmlsSearchCandidate]`
- `get_source_record(source, source_ui) -> UmlsSourceRecord`
- `get_source_atoms(source, source_ui) -> list[UmlsSourceAtom]`
- `get_source_attributes(source, source_ui) -> list[UmlsAttribute]`
- `get_source_relations(source, source_ui) -> list[UmlsRelation]`
- `get_cui_record(cui) -> UmlsCuiRecord`

Each normalized result object exposes `to_dict()` and includes the evidence fields needed by a downstream agent:

- search context: `query`, `source`, `search_type`, `return_id_type`, `input_type`
- identifiers: `ui`, `source_ui`, `code`, `cui`
- labels: `name` or `preferred_label` when available
- evidence snippets from detail calls: atoms, attributes, relations
- raw ordering hints from UMLS when present: `raw_rank`, `raw_order`
- `raw`: the original API fragment for auditability

## Endpoint Shape

The client uses the official current-release REST paths:

- search: `/search/current`
- source content: `/content/current/source/{source}/{source_ui}`
- source atoms: `/content/current/source/{source}/{source_ui}/atoms`
- source attributes: `/content/current/source/{source}/{source_ui}/attributes`
- source relations: `/content/current/source/{source}/{source_ui}/relations`
- CUI record: `/content/current/CUI/{cui}`

## Failure Contract

- missing key: `UmlsConfigurationError`
- auth failure: `UmlsAuthError`
- non-auth HTTP failure: `UmlsApiError`
- malformed JSON or unexpected payload shape: `UmlsPayloadError`
- empty search: returns `[]`

## Caching

GET responses are cached on disk by request signature, excluding the secret API key. Repeated experiment runs reuse cached responses and the client enforces a small configurable delay between uncached network requests.
