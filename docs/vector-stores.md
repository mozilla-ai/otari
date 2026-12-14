# Vector stores

Otari serves OpenAI's vector store API, so an OpenAI client pointed at Otari
creates and manages vector stores unchanged. The difference is where the
documents go: their chunks and vectors are written to a vector database your
workspace runs, and Otari keeps only its own records of which stores, files and
chunk ids exist. It never stores your document text or your vectors.

This page is the reference for the management API and for how attached files
are ingested. Searching a store and the `file_search` tool are not available
yet.

## Supported databases

Otari reaches a database through [any-vector](https://github.com/mozilla-ai/otari/tree/main/any-vector).
Today that is Qdrant, Cloud or self-hosted. Keyword and hybrid search need
Qdrant 1.20 or later.

## Connect your database

Each workspace has one vector database connection. A workspace owner or admin
sets it from a dashboard session or with the master key:

```bash
curl -X PUT http://localhost:8000/api/v1/workspaces/<workspace-id>/vector-database \
  -H "Otari-Key: <master-key>" \
  -H "Content-Type: application/json" \
  -d '{
    "provider": "qdrant",
    "api_base": "https://my-cluster.cloud.qdrant.io:6333",
    "api_key": "<qdrant-key>",
    "default_embedding_model": "openai:text-embedding-3-small",
    "default_embedding_dimension": 1536
  }'
```

| Route | What it does |
| --- | --- |
| `GET /api/v1/workspaces/{workspace_id}/vector-database` | Read the connection. Any member of the workspace may. The key is never returned, only `last4`. |
| `PUT /api/v1/workspaces/{workspace_id}/vector-database` | Create or replace the connection. |
| `PATCH /api/v1/workspaces/{workspace_id}/vector-database` | Change the fields sent. |
| `DELETE /api/v1/workspaces/{workspace_id}/vector-database` | Remove it. Refused (409) while a vector store uses it. |
| `POST /api/v1/workspaces/{workspace_id}/vector-database/test` | Ask the database what it can do and record the answer in `last_probe`. |

Rules the connection follows:

- **`api_base` must reach public addresses.** An address that resolves to a
  private, loopback or cloud metadata address is refused, and every call is
  dialed to the address that was checked, so a later DNS change cannot point it
  somewhere internal. To use a database on a private network, run Otari
  yourself and configure it as the deployment's database (below).
- **A key needs https.** A connection that holds an `api_key` must have an
  `https://` `api_base`, on `PUT` and on `PATCH`, so the key is never sent in
  the clear. A database without a key may use `http://`.
- **The key is encrypted** with `OTARI_SECRET_KEY`, as provider keys are.
- **A connection that stores use cannot move.** Its `provider` and `api_base`
  are fixed while any store keeps chunks there; its key and defaults can
  change. A new `api_base` on a connection that holds a key needs the key in the
  same request, since the next call would send it there.
- **A failed test is an answer, not an error.** `POST .../test` answers 200
  with `last_probe.ok` false and `last_probe.error` naming the kind of failure.

### The deployment's database

On a deployment you run, the operator can configure one database for every
workspace that has not connected its own. This one may be on a private network,
and may use `http://` even with a key: it is the operator's own network, and a
self-hosted Qdrant on it often runs without TLS. Use `https://` wherever the
traffic leaves a network you trust.

```yaml
vector_store_database_provider: qdrant
vector_store_database_url: http://qdrant.internal:6333
vector_store_database_api_key: ${QDRANT_API_KEY}
vector_store_default_embedding_model: openai:text-embedding-3-small
vector_store_default_embedding_dimension: 1536
```

A store remembers which database it was created on. Connecting a workspace
database later does not move the stores already on the deployment's.

## Vector stores

The routes are OpenAI's and take an API key holding the `vector-stores:read` or
`vector-stores:write` [scope](api-keys.md#scopes). Neither is in a new key's
default scopes. A store belongs to the key's workspace, and the master key is
refused because it names no workspace.

| Route | Scope |
| --- | --- |
| `POST /api/v1/vector_stores` | `vector-stores:write` |
| `GET /api/v1/vector_stores` | `vector-stores:read` |
| `GET /api/v1/vector_stores/{vector_store_id}` | `vector-stores:read` |
| `POST /api/v1/vector_stores/{vector_store_id}` | `vector-stores:write` |
| `DELETE /api/v1/vector_stores/{vector_store_id}` | `vector-stores:write` |
| `POST /api/v1/vector_stores/{vector_store_id}/files` | `vector-stores:write` |
| `GET /api/v1/vector_stores/{vector_store_id}/files` | `vector-stores:read` |
| `GET /api/v1/vector_stores/{vector_store_id}/files/{file_id}` | `vector-stores:read` |
| `POST /api/v1/vector_stores/{vector_store_id}/files/{file_id}` | `vector-stores:write` |
| `DELETE /api/v1/vector_stores/{vector_store_id}/files/{file_id}` | `vector-stores:write` |

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/api/v1", api_key="<otari-api-key>")
store = client.vector_stores.create(name="handbook")
uploaded = client.files.create(file=open("handbook.pdf", "rb"), purpose="assistants")
client.vector_stores.files.create(vector_store_id=store.id, file_id=uploaded.id)
```

The routes need the [Files API](files.md); a deployment with `files_api_enabled`
off answers 404 on all of them. Errors come back as `{"detail": "..."}`, as on
the Files and Batches routes, rather than OpenAI's `{"error": {...}}`; OpenAI's
SDKs still raise the matching exception from the status code.

### The embedding model

A store is pinned to one embedding model when it is created. Otari reads it
from these, in order:

1. `embedding_model` in the create request (an Otari addition to OpenAI's body),
2. the workspace connection's `default_embedding_model`,
3. the deployment's `vector_store_default_embedding_model`.

With none of them, creation is refused (400). The store answers with
`embedding_model` and `embedding_dimension` beside OpenAI's fields. A request to
change either later is refused (400): the stored vectors were made by that
model. Create a new store to use another one.

When the dimension is known (`embedding_dimension` in the request, or the
default that goes with the default model), the store's collection is created in
your database straight away, named `otari_<store id>_v1`. The number is the
index version, so a later re-index can build its collection beside the one in
use. When the dimension is not known, the collection is created once the first
file is ingested. If the workspace's connection changes while a store is being
created, the request answers 409, and the collection it made is dropped again.

### Files

Attaching a file needs a file the Files API serves to the same key, in the same
workspace, and a key that also holds `files:read` (403 otherwise), since a
store's search hands the file's text back. The same goes for `file_ids` when
creating a store. The file is recorded as `in_progress` and queued for
ingestion, and turns `completed` or `failed` once a worker has read it (see
[Ingestion](#ingestion)). The OpenAI SDKs' polling helpers
(`create_and_poll`, `upload_and_poll`) wait for that and return.
`POST .../files/{file_id}` replaces its `attributes`; `null` clears them.

`chunking_strategy` is kept as asked; `auto`, or none, is recorded as static
chunks of 400 tokens with 60 tokens of overlap. That is smaller than OpenAI's
`auto` (800 tokens, 400 overlap), deliberately. Send a `static` strategy to get
OpenAI's sizes.

### Deleting

Deleting a file from a store deletes its chunks in your database first, by
filtering on the file's id where the database can and by the recorded chunk ids
where it cannot. Deleting a store drops its whole collection. Only once the
database has answered does Otari drop its own records.

If the database cannot be reached, the request answers 502, nothing is removed,
and the same request can be retried. The file itself stays in the Files API
either way.

## Ingestion

A background worker in each Otari process takes queued files one at a time. For
each file it reads the bytes from the Files API, extracts the text (the same
extractors the Files API uses), cuts it into chunks, embeds them in batches
with the store's embedding model, and writes them to your database. When the
store has no collection yet, the first batch's vectors give its dimension and
the collection is created then, once, even with several files ingesting at the
same time.

Each chunk is written under an id derived from the store, the file and the
chunk's position, so a retried file overwrites its chunks rather than adding
copies. Its record in your database carries the chunk's text and, as metadata,
`file_id`, `vector_store_id`, `chunk_index`, `start_char` and `end_char` (its
character span in the extracted text) and `filename`, plus the file's
`attributes`. An attribute whose name your database cannot store as a key, or
whose value is a list or object, is left out of the chunk, and so is one that
reuses a name from that list. Otari records the chunk ids, never the text.

**Chunk sizes are estimated.** Otari counts tokens with an estimate rather than
a tokenizer, since a store's model may be any provider's. Against OpenAI's
tokenizer it reads 2 to 9 percent high on English prose, up to about 19 percent
high on source code and about 9 percent low on Chinese, so a chunk of "400
tokens" holds a little less text than OpenAI would put in it.

**The embedding calls are billed** to the API key that attached the file, as
the same requests to `POST /api/v1/embeddings` would be: one usage row per
batch, under the key's user, workspace and budgets. When a budget refuses a
batch, the file fails with that reason and the chunks already written for it
are deleted, so a file is never left half in the store. A key that is revoked,
expired or deleted before its file is ingested fails the file the same way.

**A finished file** is `completed` with `usage_bytes` set to the size of its
chunks' text. A failed one is `failed`, with `last_error` in OpenAI's shape:

| `last_error.code` | When |
| --- | --- |
| `unsupported_file` | The file has no text Otari can extract (an image, a binary, an empty file). |
| `invalid_file` | The file is larger than `vector_store_ingestion_max_file_bytes`, makes more chunks than `vector_store_ingestion_max_chunks_per_file`, or cannot be read. |
| `server_error` | Anything else: a budget or the provider refused the embedding call, the key that attached the file is gone, the model's vectors do not match the store's dimension, or your database kept failing. The message says which. |

A failure that may pass (your database unreachable, the provider rate limiting
or down) is retried, waiting 15 seconds and then four times longer each time,
up to 15 minutes, and the file fails after
`vector_store_ingestion_max_attempts` tries. A worker that dies mid-file holds
it for `vector_store_ingestion_lease_sec`, after which another worker takes it
over and carries on from the last batch written.

A file removed from its store, or a store deleted, while its file is being
ingested stops the work; whatever was written for it is deleted. The worker can
be turned off with `vector_store_ingestion_enabled`, and files attached
meanwhile wait in the queue. The other settings are on the
[Configuration](configuration.md) page.
