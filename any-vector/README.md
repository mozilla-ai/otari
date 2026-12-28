# any-vector

One interface to vector databases. Point it at a database, write records, search them. The
library speaks each database's own HTTP API, with httpx and pydantic as its only dependencies and
no vendor SDKs.

It exists for Otari's file search, where chunk text and vectors live in the customer's own vector
database and Otari keeps only bookkeeping. Nothing in it knows about Otari: it may not import the
gateway, its server stack, or the sibling libraries `any-search` and `any-fetch`
(`scripts/check_architecture.py` refuses it).

## Databases

"Supported" means the database passes the conformance suite (`tests/test_conformance.py`)
against a real server, not only against the fake.

| Database | Provider | Vector search | Keyword search | Hybrid search | Delete by filter | Count by filter | Last run against a real server |
|---|---|---|---|---|---|---|---|
| Qdrant (Cloud and self-hosted) | `qdrant` | yes | v1.20+ | v1.20+ | yes | yes | 1.20.3 and 1.19.0, 2026-12-14 |
| Pinecone (serverless, API 2026-10) | `pinecone` | yes | yes | yes | yes | no | 2026-12-28 |

## Quick start

```python
from any_vector import AnyVector, Point, eq

async with AnyVector.create("qdrant", api_base="http://localhost:6333", api_key=None) as store:
    await store.create_collection("docs", dimension=768, keyword_language="english", indexed_keys=["file_id"])
    await store.upsert(
        "docs",
        [
            Point(
                id="file-1:0",
                vector=embedding,
                text="The quarterly report...",
                metadata={"file_id": "file-1", "page": 1},
            ),
        ],
    )
    hits = await store.search("docs", query_embedding, limit=5, filter=eq("file_id", "file-1"))
    for hit in hits:
        print(hit.id, hit.score, hit.text, hit.metadata)
    await store.delete_where("docs", eq("file_id", "file-1"))
```

## The interface

Build a client by provider name. `api_base` is never read from the environment, so a host that
passes a tenant's settings cannot end up on its own database by accident. It is required, except
for a hosted service with one address, which `metadata.default_api_base` names.

```python
AnyVector.create(provider, api_base=..., api_key=None, timeout=30.0, client=None, capabilities=None,
                 region=None, label="any-vector")
AnyVector.get_supported_providers() -> list[str]
AnyVector.get_provider_metadata(provider) -> ProviderMetadata
```

`client` is an `httpx.AsyncClient` the caller owns; the library sends through it and never closes
or reconfigures it. `capabilities` lets a host pass what an earlier connection test found instead
of asking the server again. `region` says where the provider makes what it must make itself, on one
whose `metadata.default_region` is set; others refuse it. `label` starts the name of anything a
provider makes beside collections, so a customer can tell whose it is.

Every provider serves these calls:

| Call | What it does |
|---|---|
| `create_collection(name, dimension=, distance=, keyword_language=, indexed_keys=)` | Create a collection, or return it when it exists with the same dimension and distance. Another dimension is a `DimensionMismatchError`, the same dimension with another distance a `DistanceMismatchError`, and one wider than the provider's `metadata.max_dimension` a `ValueError`. |
| `ensure_indexes(name, keys)` | Index these string metadata keys on a collection that exists, where they are not yet. Never creates the collection: a missing one is a `NotFoundError`. |
| `describe_collection(name)` | Dimension, distance and exact record count. |
| `drop_collection(name)` | Delete it and everything in it; returns whether it existed. |
| `upsert(collection, points)` | Write records, replacing any with the same id. Returns `None` when the next call sees the write (see the Qdrant notes on replicated clusters), or a marker for `is_searchable` when reads lag writes, as on Pinecone. `delete` and `delete_where` do the same. |
| `is_searchable(collection, marker)` | Whether searches now see that write and every earlier one to the collection. |
| `fetch(collection, ids)` | Records by id, in the order asked; missing ids are left out. |
| `delete(collection, ids)` | Delete by id; a missing id is not an error. |
| `count(collection)` | Exact record count. |
| `search(collection, vector, limit=, filter=)` | Nearest records, best first. |
| `capabilities()` / `probe()` | What the provider declares; `probe` asks the server again and is the connection test. |

These need a capability, and are refused with `CapabilityNotSupportedError` when the provider
does not declare it. The arguments are checked first; then, on a provider built without
`capabilities` that has not asked yet, the first such call asks the server what it supports
(`probe`). Nothing else is sent before the refusal:

| Call | Capability |
|---|---|
| `keyword_search(collection, query, limit=, filter=)` | `keyword_search` |
| `hybrid_search(collection, vector, query, limit=, filter=)` | `hybrid_search` |
| `delete_where(collection, filter)` | `delete_by_filter` |
| `count(collection, filter)` | `count_by_filter` |

A host that keeps each file's chunk ids, as Otari's bookkeeping does, can delete a file with
`delete` where a database cannot delete by filter.

### Records and results

- `Point(id, vector, text="", metadata={})` is what you write. `id` is any string up to 256
  characters; a provider whose database takes other ids maps it, and every result gives it back
  as written.
- Metadata is flat: string keys (a letter or underscore, then letters, digits or underscores, no
  dots) and values that are strings, integers, finite floats or booleans. Never null, never
  nested, because databases disagree about both, and never NaN or infinite, which JSON cannot
  carry.
- A `Point` or a filter is checked again each time it is passed in, so one changed after it was
  built (a metadata value replaced, the clauses of an `and_` emptied) is refused, not sent.
- `Hit(id, score, text, metadata)` is a search result. **A higher score is always a better
  match**, whatever the database or distance. Results come best first, at most `limit`, and a
  search with no match is an empty list, not an error.
- Scores are only comparable within one kind of search. A vector search's score is a
  similarity, a keyword search's is the database's keyword score (BM25 on Qdrant), and a hybrid
  search's is the fusion's (reciprocal rank fusion on Qdrant), which orders hits but is not
  a similarity. Do not hold a hybrid score to a vector search's threshold.
- `Record(id, text, metadata, vector)` is what `fetch` returns. A cosine collection may store the
  vector scaled to unit length (Qdrant does), so compare directions, not values.

### Filters

A small model every provider translates, so no caller writes a database's own syntax:

```python
from any_vector import eq, in_, and_, or_

eq("file_id", "file-1")
in_("page", [1, 2, 3])  # all strings or all integers
and_(eq("file_id", "file-1"), or_(eq("page", 1), eq("public", True)))
```

A value matches its own type only: `eq("page", True)` does not match a page of `1`, and
`eq("public", 1)` does not match `True`. `in_` takes strings or integers and refuses booleans, which
`eq` covers. Floats are not filter values, since equality on them is not reliable. `and_` and `or_`
need at least one clause.

### Writes that fail part way

An `upsert` of more than `metadata.upsert_batch` records goes in several requests, one after
another, so a failure part way leaves the earlier ones written, and a timeout can report a failure
for a write the database applied. Retrying the whole call is safe: writing the same records again
leaves the same result. A write the database answers without confirming it applied it raises
`WriteNotConfirmedError`; it may still land, and retrying is safe for the same reason.

### Errors

Every error is an `AnyVectorError`. None carries a response body, a URL or a key, because a
database's error text can quote a tenant's documents.

| Error | When |
|---|---|
| `AuthenticationError` | The key was refused, or the database wanted one. |
| `NotFoundError` | The collection does not exist. |
| `DimensionMismatchError` | A vector's length is not the collection's, or a collection exists with another dimension. Carries `expected` and `actual` where known. |
| `DistanceMismatchError` | A collection exists with the dimension asked but another distance. `expected` is the collection's, `actual` the one asked. |
| `WriteNotConfirmedError` | The database answered a write without saying it applied it. `state` is what it said instead (`acknowledged`, `wait_timeout`) or `None`. |
| `CapabilityNotSupportedError` | The call needs a capability the provider does not declare. |
| `KeywordIndexError` | Keyword search cannot run as asked: the collection has no keyword index that scores (`create_collection` builds or repairs it), the server dropped the scoring it was asked for, or the index was built for another `keyword_language`. The `tag` says which. |
| `ProviderTimeoutError` | No answer within `timeout`. |
| `ProviderError` | Anything else the database refused or failed, with a `tag` such as `bad_request`, `rate_limited`, `server_error`, `network`, `foreign_point` (a record this library did not write), or `invalid_response` and `unexpected_response` (an answer not shaped as the database documents it). |

A bad argument (a collection name that is not safe in a URL path, a blank keyword query, a limit
below one, a key with a dot, an id that is not a string of 1 to 256 characters) is a `ValueError`,
raised before any request, the capability check included.

## Qdrant

One REST API for Qdrant Cloud and a self-hosted server; the key goes in the `api-key` header.

- **Ids.** Qdrant takes only unsigned integers and UUIDs, so every id, a UUID included, is stored
  under the UUIDv5 of itself, and the id as written is kept in the payload under `_id`. Mapping
  every id the same way keeps `upsert`, `fetch` and `delete` on one record: an id shaped like the
  point id another record is stored under is a record of its own, never that one.
- **Payload.** `{"_id": ..., "text": ..., "metadata": {...}}`. A filter on key `k` reads
  `metadata.k`, and `indexed_keys` builds keyword indexes on those paths. A collection in strict
  mode can refuse a filter on a key with no index, deletes included: `ensure_indexes` adds one to
  a collection created before the key was filtered on.
- **Scores.** Cosine and dot come back as Qdrant sends them. Euclidean comes back from Qdrant as a
  distance and is returned as `1 / (1 + distance)`. The adapter reads a collection's distance and
  keeps it, and checks it against every answer: Qdrant gives a distance lowest first and never
  below zero, a similarity highest first, so an answer that disagrees makes the adapter read the
  distance again. A kept distance is also read again after 30 seconds, without a request on
  every search. **The limit:** if another client drops a collection and makes it again under the
  same name with the other kind of distance, a search in the next 30 seconds that returns one hit,
  or hits with equal scores, can be converted as the old distance would be. After that, or after
  `probe`, `describe_collection` or `create_collection` on this client, the score is right again.
- **Keyword and hybrid search need Qdrant v1.20 or later**, which scores a full-text index with
  BM25. `probe` reads the version from `GET /` and declares neither below v1.20.
  `create_collection` builds that index on `text` when the server can score it, and repairs one
  that does not score (made by another tool, or before the server was upgraded), so ensuring a
  collection again turns keyword search on. `keyword_language` (such as `english` or `french`)
  sets stemming and stop words; without it, words are matched as written, lowercased. An index
  built for another language is not rebuilt, scored or not: `create_collection` raises
  `KeywordIndexError`, so a caller that forgot the language cannot change or drop it. An index
  that does not score and has no language may gain the one asked when it is repaired. Pass the language the collection was built
  with, or drop it and create it again.
- Hybrid search prefetches both sides under the filter and fuses them with RRF on the server,
  with Qdrant's default: each side adds `1 / (rank + 2)`, ranks counted from zero, so a hit first
  on both sides scores 1.
- Writes wait for the server to apply them (`wait=true`), so the next call reads them on a single
  node. An answer other than `completed` raises `WriteNotConfirmedError`. **On a cluster that replicates the collection this is not guaranteed:** Qdrant reads one
  replica by default, and `wait` names no number of replicas, so a count right after a delete can
  read a replica that has not applied it yet. The adapter does not set Qdrant's `ordering` or read
  `consistency` parameters. An operator who replicates a collection should set its
  `write_consistency_factor` to its `replication_factor`, which makes a write fail rather than
  succeed on fewer replicas.

## Pinecone

The Documents API of serverless indexes, at version `2026-10`, pinned in one constant. Pinecone
supports a version for at least twelve months. To move to another, read its changelog and run the
live tests below against it.

- **Collections are namespaces.** An index has one vector width, one metric and one region, fixed
  for good. The provider makes an index the first time a collection needs that combination, named
  `<label>-<dimension>-<distance>-<cloud>-<region>`, and every collection of the same shape shares
  it. **It never deletes an index:** dropping a collection deletes its namespace only. Plans limit
  both: 5 indexes and 100 namespaces per index on the free one, reported as `index_limit_reached`
  and `namespace_limit_reached`.
- **The key** must be able to list and create indexes and to write data. One that may not create
  them gives `index_creation_refused`.
- **Finding a collection.** Its index is looked up by asking each of the label's indexes, then
  remembered in the process. Another `region` later changes where new indexes go, and collections
  made before are still found.
- **Hosts.** Only the control plane's address is configured. Each index's host is read from its
  answers and refused unless it is a plain name under `pinecone.io`.
- **Reads lag writes**, by under a second in the runs so far; Pinecone's documentation says up to a
  minute. A write returns its place in the namespace's log, and `is_searchable` compares it with the
  place a search has read up to.
- **A write would make a dropped namespace again.** `upsert` checks that it exists first, which
  leaves a short gap, so a caller that drops a collection while writes may be in flight should drop
  it again later.
- **Large integers.** Pinecone keeps every number as a double. An integer a double does not hold
  exactly, which starts past 2^53, comes back exact but cannot be filtered on: a filter naming one
  raises `ValueError`. Store such an id as a string to filter on it.
- **Text** goes in a full-text field: at most 100,000 bytes and 10,000 words. Pinecone refuses a
  word over 1,024 bytes, so a longer one (base64, for example) is stored with spaces put in and
  comes back without them. Metadata is at most 40,960 bytes a record. What cannot be held is a
  `ValueError` before anything is sent, a vector of zeros included.
- **Keyword search** matches words as written, lowercased. `keyword_language` is refused, since a
  language would be fixed for every collection in the index. A query is cut at 10,000 bytes.
- **Hybrid search** fuses on the server with RRF. Scores are scaled so a hit first on both sides
  scores 1. Euclidean scores are returned as `1 / (1 + distance)`.
- **Not used:** Pinecone's older vector indexes, which have another API.

## Tests

```bash
uv run pytest -v any-vector/tests
```

The suite runs against `tests/qdrant_fake.py`, an in-memory Qdrant that answers the REST calls
the adapter makes in the server's shapes, at 1.20.3 and, for what depends on the version, 1.19.0.
To run the suite against a real Qdrant as well:

```bash
docker run -d -p 127.0.0.1:6333:6333 qdrant/qdrant:latest
ANY_VECTOR_QDRANT_URL=http://127.0.0.1:6333 uv run pytest -v -rs any-vector/tests
```

`ANY_VECTOR_QDRANT_API_KEY` adds a key. A live run creates and drops its own collections, named
`anyvector_conformance_<random>` and `anyvector_server_<random>`. CI runs it weekly and on a pull
request that changes the library, against Qdrant 1.20.3 and 1.19.0
(`.github/workflows/otari-libs-live.yml`).

Against Pinecone, name a key of a project kept for tests. The run makes indexes there, named
`anyvector-tests-...`, and deletes them at the end. CI runs it weekly, once the repository has a
`PINECONE_API_KEY` secret:

```bash
ANY_VECTOR_PINECONE_API_KEY=... uv run pytest -v -rs any-vector/tests -k pinecone
```

The fakes and the real servers are held to the same tests, which
is what keeps the fake honest: the first live run found that Qdrant stores cosine vectors scaled
to unit length, which the fake now does too.

## Adding a database

1. Write `src/any_vector/providers/<name>.py`: a subclass of `AnyVector` with `METADATA` and the
   underscored calls, sending through `self._http.request`. `METADATA` says how wide a vector the
   database holds (`max_dimension`) and how many records the provider puts in one request
   (`upsert_batch`). Read the database's documentation
   for ids, score direction, filter syntax and consistency, and write down in the module's
   docstring how each maps onto the interface. List it in `_registry.py`.
2. Translate the filter model and normalize the score so higher is better. Map ids the database
   cannot take, and give them back as written.
3. Turn every HTTP failure into one of the errors above without reading body text into it, except
   numbers a typed error needs.
4. Declare only what the database does, and read version-dependent capabilities from the server
   in `_discover_capabilities`.
5. Add a fake of the database to `tests/` and a scenario to `SCENARIOS` in
   `tests/test_conformance.py`; `test_every_provider_has_a_scenario` fails until you do. Add unit
   tests for the requests it sends and the answers it reads.
6. Run the conformance suite against a real server, and add the database to the table above with
   the version and date of that run.
