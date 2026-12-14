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
`POST .../files/{file_id}` replaces its `attributes`; `null` clears them. An
attribute value that is `NaN` or infinite is refused (422).

Deleting a file through the Files API, letting it expire, or deleting the
account that uploaded it does not yet remove its chunks from your vector
database: remove the file from each store it is attached to first.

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
extractors the Files API uses), cuts it into chunks, checks your database
answers, embeds the chunks in batches with the store's embedding model, and
writes them to your database. When the store has no collection yet, the first
batch's vectors give its dimension and the collection is created then, once,
even with several files ingesting at the same time.

Attaching a file needs a key holding `inference:run` as well as `files:read`
(403 otherwise), since the file is embedded on its behalf.

Each chunk is written under an id derived from the store, the file, the
attachment's ingestion job and the chunk's position, so a retried file
overwrites its chunks rather than adding copies, and a file removed and
attached again starts a new set the old one's cleanup cannot touch. Its record
in your database carries the chunk's text and, as metadata, `file_id`,
`ingestion_id` (the job), `vector_store_id`, `chunk_index`, `start_char` and
`end_char` (its character span in the extracted text) and `filename`, plus the
file's `attributes`. An attribute whose name your database cannot store as a
key, or whose value is a list or object, is left out of the chunk, and so is one
that reuses a name from that list. Otari records the chunk ids, never the text.

**Chunk sizes are estimated.** Otari counts tokens with an estimate rather than
a tokenizer, since a store's model may be any provider's. Against OpenAI's
tokenizer it reads 3 to 17 percent high on prose in English, French, Russian
and Chinese, on source code and on base64, and up to 5 percent low on hex
digests and on prose dense with numbers. When a model refuses a chunk as too
long anyway, the chunk is cut in two near its middle until the parts fit, at
most four times (16 parts), and each part is written as its own record with a
`chunk_part` field. Only any-llm's context-length error, or a 400 or 413 that
says the input is too long, counts as that refusal: a rate limit or a timeout
is retried whatever its message says. A chunk that still does not fit fails the
file as `invalid_file`.

**The embedding calls are billed** to the API key that attached the file, as
the same requests to `POST /api/v1/embeddings` would be: one usage row per
batch, under the key's user, workspace and budgets. A provider's country list
(`provider_supported_countries`, or a hosted provider's) is checked against the
country of the request that attached the file. Where no source knew that
country, a list refuses the calls and the file fails saying so.

**A failed write costs no new embedding.** A write your database refuses for a
reason that may pass is tried again at once, twice, with the same vectors. A
later attempt carries on after the last batch written, so only a batch whose
write never landed is embedded, and billed, again.

**A finished file** is `completed` with `usage_bytes` set to the size of its
chunks' text. A failed one is `failed`, with `last_error` in OpenAI's shape:

| `last_error.code` | When |
| --- | --- |
| `unsupported_file` | The file has no text Otari can extract (an image, a binary, an empty file). |
| `invalid_file` | The file is larger than `vector_store_ingestion_max_file_bytes`, makes more chunks than `vector_store_ingestion_max_chunks_per_file`, cannot be read, holds a piece the model refuses even cut small, or holds more text than one extraction returns (16 MiB of text, or 1,000 pages of a PDF). A file cut short there fails rather than being indexed without its end; split it and attach the parts. |
| `server_error` | Anything else: a budget or the provider refused the embedding call, the key that attached the file is gone or lost `inference:run`, the model's vectors do not match the store's dimension, your database refused the connection's key or settings, the store's database is not configured or its key cannot be read, or your database kept failing. The message says which. |

**Some failures keep what was paid for.** When a budget or a balance refuses
the embedding calls, a failure that may pass outlasts its retries (a file whose
worker died on its last try included), your database refuses the connection's
key or settings, or the store's database is not configured or its key cannot
be read, the chunks already written
stay in your database and Otari keeps its place. The file shows `failed`, with
`usage_bytes` counting the chunks kept, and its message ends "The chunks
already embedded are kept for 7 days: attach the file again to carry on."
Attaching the same file to the same store again, with no `chunking_strategy` or
`attributes` in the request, puts it back to `in_progress` and carries on after
those chunks; one with either is refused (409), as for any file already
attached. A resume carries on only when the text, how it is cut (the chunking
settings and Otari's chunker), the file's attributes and the store's model are
all as they were; otherwise it deletes the kept chunks and starts from the
first. If nobody resumes the file within
`vector_store_ingestion_kept_chunks_days` (7 by default), the worker deletes
the kept chunks and says so in the file's message once they are gone, and the
file can no longer resume. A worker looks for kept chunks that are due at least
once a minute, busy or not. Removing the file deletes them at once. Every other
failure deletes what was written.

**A cleanup that cannot finish is not taken as done.** Each delete a worker
makes to clean up waits at most `vector_store_ingestion_cleanup_timeout_sec`
(60 seconds by default) on your database. One that takes longer, fails, or is
answered "not found" while the store still exists leaves the chunk ids recorded
in Otari, so removing the file later still finds them.

**Kept chunks look like any other in your database.** Each chunk's
`ingestion_id` names the job that wrote it, and only Otari's records say whether
that job succeeded. Search over a store must therefore ask your database for
more hits than it returns, and keep a hit only when its `ingestion_id` belongs
to a job that succeeded, checked against Otari's records after the database
answers.

A failure that may pass (your database unreachable, the provider rate limiting
or down, an attempt running past `vector_store_ingestion_job_timeout_sec`) is
retried, waiting 15 seconds and then four times longer each time, up to 15
minutes, and the file fails after `vector_store_ingestion_max_attempts` tries.
A write to your database that is under way when the time limit or a shutdown
stops the attempt gets up to 2 more seconds to land and be recorded, so its
batch is not embedded again; one that takes longer is stopped, and its batch is
embedded again by the next attempt. Text extraction runs in
a thread, which the time limit cannot stop: an attempt stopped during it ends
only once that thread does. A worker stopped at shutdown hands its file back
within those few seconds, without using up a try. One that dies mid-file holds it for `vector_store_ingestion_lease_sec`,
after which another worker takes it over and carries on from the last batch
written. Workers take files in the order they became ready, so a file taken
over is not left behind queued ones.

A file removed from its store, or a store deleted or forgotten, while its file
is being ingested stops the work before its next write; whatever that
attachment's job wrote is deleted, and a collection it created for a store that
is gone is dropped. The worker can be turned off with
`vector_store_ingestion_enabled`, and files attached meanwhile wait in the
queue. The other settings are on the [Configuration](configuration.md) page.
