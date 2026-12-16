# Vector stores

Otari serves OpenAI's vector store API, so an OpenAI client pointed at Otari
creates and manages vector stores unchanged. The difference is where the
documents go: their chunks and vectors are written to a vector database your
workspace runs, and Otari keeps only its own records of which stores, files and
chunk ids exist. It never stores your document text or your vectors.

This page is the reference for the management API, for how attached files
are ingested, for searching a store, and for the [file search tool](#the-file-search-tool)
that lets a model search them during a Responses request.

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
| `POST /api/v1/vector_stores/{vector_store_id}/search` | `vector-stores:read`, `files:read` and `inference:run` |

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

**Attaching a file shares its text with the workspace.** A store belongs to the
workspace, not to the key that made it, so any key of that workspace allowed to
search the store reads the text of every file attached to it, whoever attached
it. Attach a file only to a store everyone who may search it may read.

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
long anyway, the chunk is cut in two near its middle until the parts fit, and
each part is written as its own record with a `chunk_part` field.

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
| `invalid_file` | The file is larger than `vector_store_ingestion_max_file_bytes`, makes more chunks than `vector_store_ingestion_max_chunks_per_file`, cannot be read, or holds a piece the model refuses even cut small. |
| `server_error` | Anything else: a budget or the provider refused the embedding call, the key that attached the file is gone or lost `inference:run`, the model's vectors do not match the store's dimension, or your database kept failing. The message says which. |

**Some failures keep what was paid for.** When a budget or a balance refuses
the embedding calls, or a failure that may pass outlasts its retries, the
chunks already written stay in your database and Otari keeps its place. The
file shows `failed`, and its message ends "The chunks already embedded are
kept: attach the file again to carry on." Attaching the same file to the same
store again, with no `chunking_strategy` or `attributes` in the request, puts
it back to `in_progress` and carries on after those chunks; one with either is
refused (409), as for any file already attached. Removing the file instead
deletes its chunks. Every other failure deletes what was written.

A failure that may pass (your database unreachable, the provider rate limiting
or down, an attempt running past `vector_store_ingestion_job_timeout_sec`) is
retried, waiting 15 seconds and then four times longer each time, up to 15
minutes, and the file fails after `vector_store_ingestion_max_attempts` tries.
A worker stopped at shutdown hands its file back at once without using up a
try. One that dies mid-file holds it for `vector_store_ingestion_lease_sec`,
after which another worker takes it over and carries on from the last batch
written. Workers take files in the order they became ready, so a file taken
over is not left behind queued ones.

A file removed from its store, or a store deleted or forgotten, while its file
is being ingested stops the work before its next write; whatever that
attachment's job wrote is deleted, and a collection it created for a store that
is gone is dropped. The worker can be turned off with
`vector_store_ingestion_enabled`, and files attached meanwhile wait in the
queue. The other settings are on the [Configuration](configuration.md) page.

## Search

`POST /api/v1/vector_stores/{vector_store_id}/search` finds the chunks of a
store's files most relevant to a query. It takes OpenAI's request and answers
OpenAI's results page, so `client.vector_stores.search` works unchanged:

```python
results = client.vector_stores.search(
    vector_store_id=store.id,
    query="How long is parental leave?",
    max_num_results=5,
    filters={"type": "eq", "key": "team", "value": "people"},
)
for result in results:
    print(result.score, result.filename, result.content[0].text)
```

The key needs `files:read` and `inference:run` as well as `vector-stores:read`
(403 otherwise): results carry the files' text, and the query is embedded.
Search reads every file attached to the store, including files another user
of the workspace attached (see [Files](#files)). **The query's embedding is billed** to the key
as the same request to `POST /api/v1/embeddings` would be, with the store's
embedding model: the key's budgets, model allowlist and the provider's country
list apply, a refusal there is the search's answer with the same status, and one
usage row is written under the `/v1/embeddings` label. A search refused before
the query is embedded costs nothing: every refusal on this page with a 400 or
403, and a store with no completed file. Once the query is embedded it is
billed, whatever the database answers next.

**Results are one per chunk**, best first, so a file with several matching
chunks appears several times, each with one text part in `content`. `score` is
between 0 and 1, higher is better. `attributes` are the file's as Otari records
them now, and `filename` is the file's name when it was ingested. `has_more` is
always false and `next_page` null: there is no paging. The chunk text comes from
your database and is passed to the caller; Otari does not keep or log it, or
the query.

### Hybrid or vector search

Where your database can run hybrid search (Qdrant 1.20 or later), Otari runs it:
vector and keyword search fused by your database. Otherwise it runs vector
search. The page says which in `search_mode` (`hybrid` or `vector`, or `null`
when the store had nothing to search), an Otari addition. A request can choose
with `search_mode` in the body:

| `search_mode` | What runs |
| --- | --- |
| `auto` (default) | Hybrid where the database supports it and no `score_threshold` is set; vector otherwise. If the collection's keyword index cannot serve, it falls back to vector search. |
| `hybrid` | Hybrid, or 400 where the database cannot run it; 409 when the collection's keyword index cannot serve. |
| `vector` | Vector search only. |

A hybrid score is a rank fusion's, small and not a similarity, which is why
`ranking_options.score_threshold` turns `auto` into vector search and is refused
(400) with `hybrid`. A vector score is your database's similarity.

### Filters

`filters` take OpenAI's shape and act on the attributes stored on each chunk at
ingestion (see [Ingestion](#ingestion)):

| Operator | Supported |
| --- | --- |
| `eq` | Yes: a string, an integer or a boolean. The type must match: `2026` does not match an attribute `"2026"`. |
| `in` | Yes: a list of up to 100 strings or up to 100 integers. |
| `and`, `or` | Yes, nested up to 8 levels and 64 comparisons. |
| `ne`, `gt`, `gte`, `lt`, `lte`, `nin` | No: 400, naming the operator. |

Decimal numbers cannot be compared for equality and are refused (400), as is a
key that cannot be an attribute name (a letter or underscore, then letters,
digits or underscores). A filter matches the attributes a file had when it was
ingested: changing a file's attributes later changes what search returns in
`attributes`, but not what a filter matches.

### What is refused

| Request | Answer |
| --- | --- |
| `query` as a list of more than one string | 400. A list of one is searched as that string. |
| `query` longer than 8000 characters | 400. About 2,000 tokens, well inside what an embedding model takes. |
| `rewrite_query: true` | 400. Otari does not rewrite queries. |
| `max_num_results` outside 1 to 50, `score_threshold` outside 0 to 1 | 422, as OpenAI's bounds. |

`ranking_options.ranker` takes OpenAI's values (`auto`, `none`,
`default-2024-11-15`) and each means the same: Otari does not re-rank, so
results keep your database's order.

### What a failed file means for results

Only chunks of a **completed** file are returned. Each chunk names the
ingestion job that wrote it, and Otari serves it only when that job succeeded,
for a file still attached to the store and completed on the store's current
index. A file that failed part way can leave chunks in your database (to carry
on from, see [Ingestion](#ingestion)) that look like good ones; they are
skipped, as are chunks of a file still ingesting and anything in the collection
Otari did not write.

To still return `max_num_results` when some chunks are skipped, Otari asks your
database for twice as many, then eight times as many, then 200, stopping as soon
as it has enough or the database has no more. Results ranked below the first
200 are not reached, so a store with many skipped chunks above the good ones can
return fewer than asked.

### Empty stores and errors

A store with no completed file, or whose collection Otari has not created yet,
answers an empty page without embedding the query. A collection that Otari
created but your database no longer has also answers an empty page, but only
once the query has been embedded, so that search is billed. Errors from your
database answer without its own text, and the query's embedding is billed when
they come after it:

| Database answer | Status |
| --- | --- |
| Unreachable, refused the key, rate limited, or any other failure | 502 |
| No answer in time | 504 |
| The collection has another dimension or distance than the store's model gives | 409 |

An embedding model that answers with no vector is a 502 as well, and that
embedding is billed.

## The file search tool

A Responses request can let the model search the caller's vector stores on its
own, as OpenAI's `file_search` tool does. Declare the tool with the stores to
search:

```bash
curl http://localhost:8000/api/v1/responses \
  -H "Authorization: Bearer $OTARI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "anthropic:claude-sonnet-4-5",
    "input": "What is our refund window?",
    "tools": [{
      "type": "otari_file_search",
      "vector_store_ids": ["vs_..."],
      "max_num_results": 5,
      "filters": {"type": "eq", "key": "team", "value": "sales"}
    }],
    "include": ["file_search_call.results"]
  }'
```

Otari runs `otari_file_search` itself on every provider, OpenAI included,
because the stores are Otari's and no provider holds them. It is served on
`POST /api/v1/responses` only for now; declaring it on Chat Completions or
Messages answers 400.

**OpenAI's `file_search`.** The same declaration with OpenAI's type is decided
by the ids it lists, looked up in the calling key's workspace in one query:

| The listed ids are | What happens |
| --- | --- |
| all this workspace's vector stores | Otari runs the tool, as for `otari_file_search` |
| none of them | the declaration goes to the provider untouched, as for any provider tool, and the key needs none of the vector store scopes |
| some of each | 400: one declaration searches Otari's stores or OpenAI's, not both |

So a request that searches stores hosted at OpenAI keeps working through Otari.
OpenAI's type always goes to the provider on Chat Completions and Messages, with
a master key, with a key that lacks `vector-stores:read` (its ids are never
looked up, so it cannot learn which ones exist), and on a deployment with the
Files API off. An id that is not printable ASCII names no Otari store, so it is
never looked up either.

One request searches Otari's stores or OpenAI's: declaring the tool for this
workspace's stores and also an OpenAI `file_search` for OpenAI's answers 400.

**What the request controls.** `vector_store_ids` (1 to 10 stores),
`max_num_results` (1 to 50, default 10), `filters` on file attributes and
`ranking_options.score_threshold` come from the declaration. Filters and
ranking options follow the same rules as [search](#search): `eq` and `in`
joined by `and` and `or`, and every OpenAI ranker name, none of which re-ranks.
A declaration search would refuse answers 400 before the model runs, and so do
`ranking_options.hybrid_search` weights. The model is offered a
function, `otari_file_search`, whose only argument is `query`, so it cannot
name another store or change the filter; any other argument it sends is
ignored. `tool_choice: {"type": "file_search"}` forces that function, and an
`allowed_tools` choice that lists file search lists the function instead. A
function tool of the caller's own named `otari_file_search` answers 400.

**Checked before the model runs.** Every store must belong to the calling API
key's workspace: an unknown id and another workspace's id both answer 404, and
the model is never called. The key needs `vector-stores:read`, `files:read`
(the tool hands the model the files' text) and `inference:run`, or the request
answers 403; for `otari_file_search` that is checked before any budget is held.
A master key cannot use the tool, since a store belongs to a key's workspace.
With the Files API off (`files_api_enabled: false`) the tool answers 404, as
every vector store route does.

**What the model reads.** Each call searches every declared store with the
model's query and merges their hits by rank, taking one from each store in turn. The model
reads numbered passages under a notice that the text is untrusted data. Each
passage opens and closes with a marker line carrying a random value chosen per
call, so text inside a file cannot pass for the end of its passage or the start
of another; a file name loses any angle brackets and is cut at 200 characters.
One request may call the tool `file_search_max_calls` times (10 by default,
separate from the web tools' limit), and once it has, the tool is
withdrawn from the model. A query over 8,000 characters is refused to the model
with a short error, without searching or using up a call.

**How much the model reads.** At most 50 KiB per search, and at most 4,000
characters of each passage: a longer one is cut and ends in "…". Passages are
added until the next would pass 50 KiB, and the text then tells the model how
many more were left out. So with large chunks, a high `max_num_results` can
find more than the model reads. `results` still lists every passage found, in
full, including those the model did not read, and nothing in the response marks
which they are.

**Files still being indexed.** Only `completed` files are searched. Files still
`in_progress`, and files that `failed`, are skipped, and neither the model nor
the client is told. When nothing else matches, the model reads that no passages
matched the query, and may answer that the files do not cover the question. Wait
until a file's status is `completed` before asking about it.

When some stores fail and others answer, the model reads the passages that were
found, after a note saying how many stores could not be searched and why. One
call may take `file_search_call_timeout` seconds over all its stores (60 by
default); stores it has not reached by then count as failed with `timeout`.
Only when every store fails (an unreachable database, a refused embedding, the
deadline) does the model get a short tool error such as
`[tool error] file search failed (<reason>)`. Either way the request goes on.

**What the client receives.** One `file_search_call` output item per call,
with `queries` and a `status`: `completed` when every store was searched,
`incomplete` when some stores failed and others answered, so passages may be
missing, and `failed` when no store was searched: every store
failed, or the call was refused. Its `results` (each
hit's `file_id`, `filename`, `score`, `text` and `attributes`) are filled only
when `include` lists `file_search_call.results`; that value is never sent to the
provider. A stream announces each call with `response.output_item.added` (the item
`in_progress`, without results),
`response.file_search_call.in_progress`, `response.file_search_call.searching`,
`response.file_search_call.completed` (only when the status is `completed`) and
`response.output_item.done` (the finished item, whatever its status), once the
search has run. Otari does not add `file_citation` annotations yet: the answer's
`annotations` list is present and gets none from this tool, and citations placed
where the answer uses a passage are planned.

**Billing.** A call embeds the query once per embedding model among the stores
it searches, so stores sharing a model share one embedding. Each embedding is
billed as the request's own `POST /api/v1/embeddings` call would be: to the
request's end user when a service key names one in `user`, otherwise to the
calling key, under the same budgets, rate limit, model allowlist and country
rules. Each embedding writes one usage row in the request's group, labeled
`/v1/embeddings/file_search`, and the response keeps its own `Otari-Request-ID`.
`GET /api/v1/usage/requests/{id}` adds those rows' cost to the request's but
reads the request's status from its own rows alone, so a poll mid-stream does
not find it settled and a refused embedding does not make it an error. A refusal there fails that model's
stores for that call only.
A search that fails after its query was embedded is still billed for that
embedding, once. The tool's call is counted on the request's
usage row under `otari_file_search`, at no cost of its own. Neither the query
nor a passage is logged or kept in a trace.

A conversation continued by sending the previous `output` back as `input` may
include the gateway's `file_search_call` items: Otari takes them back off
before the provider sees them.
