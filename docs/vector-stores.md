# Vector stores

Otari serves OpenAI's vector store API, so an OpenAI client pointed at Otari
creates and manages vector stores unchanged. The difference is where the
documents go: their chunks and vectors are written to a vector database your
workspace runs, and Otari keeps only its own records of which stores, files and
chunk ids exist. Those records hold no document text and no vectors. The file
you attach is a different matter: it is uploaded through the Files API first,
which stops serving it once you delete it or `files_retention_hours` runs out.
Its bytes go only when the file sweep next runs after that, and with the sweep
turned off they stay until an operator removes them (see
[Files](files.md#configuration)).

This page is the reference for the management API and for how attached files
are ingested. Searching a store and the `file_search` tool are not available
yet. File batches (`vector_stores.file_batches` and its helpers) are not
served: attach files one at a time.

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
  are fixed while any store is recorded on it, an empty one included; its key
  and defaults can change. A new `api_base` on a connection that holds a key needs the key in the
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
vector_store_database_name: shared-qdrant
vector_store_default_embedding_model: openai:text-embedding-3-small
vector_store_default_embedding_dimension: 1536
```

A store remembers which database it was created on. Connecting a workspace
database later does not move the stores already on the deployment's.

The store records the database by `vector_store_database_name` when it is set,
and by the URL otherwise. Changing `vector_store_database_api_key` is always
fine. With a name, the URL's host, port and scheme can change too, as long as
the name stays. Without one, a new URL reads as another database: deleting a
store made before answers 502 and keeps it, rather than looking on the new
server, finding nothing, and losing track of chunks still on the old one. Point
the URL back to delete such stores, or forget them.

So set the name before you change the URL. Stores made before the name was set
are recorded by the URL. While that URL is still the one configured, they all
move to the name together, in one statement: when an instance with the name set
starts, and again when a store is created on the deployment's database, or one
of its stores is deleted or has a file removed. Reading or listing stores does
not move them. In order:

1. Set `vector_store_database_name` and keep the URL as it is.
2. Restart or roll out every instance, and wait until none still runs the
   configuration without the name and none of their requests is still running,
   since one of those goes on recording new stores by the URL.
3. Then, with the old URL still configured, restart one instance. During a
   rolling restart an unnamed instance can record a store after the named ones
   started, and this restart moves it too. It logs how many stores it moved to
   the name; zero means none is left under the URL.
4. Only then change the URL.

A store recorded by the old URL once the URL has changed reads as being on
another database, with the 502 described above.

Neither the name nor the URL can tell when the same URL is pointed at another
server, by DNS or a proxy, and the same holds for a workspace's own connection:
keep a database's address and contents together when you move it.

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

The example below uploads a file and attaches it, so its key needs four scopes:
`vector-stores:write`, `files:write` to upload, and `files:read` and
`inference:run` to attach.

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

The name can be an alias, a routing policy or a catalog id, which an operator
may later point at another model. Ingestion resolves the name as the attaching
key's embeddings call would, and pins the model it reached once that model has
embedded a first batch of the right dimension, before anything is written. A
name that first reaches a model that cannot embed (a chat model, say) fails the
file and pins nothing, so once it is fixed the next file uses it. Every
embedding call after the pin, a search's query included, uses the pinned model,
and is sent only if the name still reaches that model at that moment, so a
store never holds vectors of two models. A store not pinned yet holds no
chunks. If the pinned model stops resolving (its provider instance removed,
say), files fail before anything is embedded, with a message naming it, and
attaching one again answers 409; once the model is configured again, remove
the file and attach it anew.

A default model and its dimension go together. A `PATCH` that changes
`default_embedding_model` without sending `default_embedding_dimension` clears
the dimension, since the old one was the old model's; send both to keep it
known. A `PATCH` that leaves the model alone keeps the dimension, and a `PUT`
sets both from its body. On the deployment, change or unset
`vector_store_default_embedding_dimension` whenever you change the model.

When the dimension is known (`embedding_dimension` in the request, or the
default that goes with the default model), the store's collection is created in
your database straight away, named `otari_<store id>_v1`. An
`embedding_dimension` named in the request is also asked of the model on every
embedding call (`dimensions`), for a model that makes vectors of several sizes;
a model that does not take that parameter fails each file once, saying so.
Create such a store without `embedding_dimension`. A dimension taken from a
default, or from the first file, is only checked against the vectors. A store
created before the version that adds ingestion, with an explicit
`embedding_dimension`, is treated
as if the dimension came from a default (the request was not stored), so its
model is not asked for it: if that model's default size differs, files fail
with a dimension mismatch. Create the store again to fix it. The number is the
index version, so a later re-index can build its collection beside the one in
use. When the dimension is not known, the collection is created once the first
file is ingested.

If creating a store fails once its collection exists (the workspace's
connection changing meanwhile, which answers 409, a failure saving the store, or
the request being cancelled), Otari tries to drop the collection it made. That
cleanup is best effort, and a warning in the gateway's log names any collection
it left and its workspace:

- "was left behind ... and should be dropped" also names where it lives (the
  connection or the deployment's database) and the provider: the drop was tried
  and not confirmed. It may have succeeded anyway, so the collection may already
  be gone.
- "whether a store owns it is unknown": Otari could not check in time whether
  the store was saved after all, so it did not try to drop the collection. Check
  before dropping it by hand: its name is `otari_<store id>_v1`, and if that
  store exists (`GET /api/v1/vector_stores/<store id>` with a key of the
  workspace), the collection is the store's and must stay.

### Files

Attaching a file needs a file the Files API serves to the same key, in the same
workspace, and a key that also holds `files:read`, since a store's search
hands the file's text back, and `inference:run`, since the file is embedded on
its behalf (403 without either). The same goes for `file_ids` when creating a
store. The file is recorded as `in_progress` and queued for ingestion, and
turns `completed` or `failed` once a worker has read it (see
[Ingestion](#ingestion)). The OpenAI SDKs' polling helpers for a store's files
(`vector_stores.files.create_and_poll` and `upload_and_poll`) wait for that and
return. `POST .../files/{file_id}` replaces its `attributes`; `null` clears
them. An attribute value that is `NaN` or infinite is refused (422).

Deleting a file through the Files API, letting it expire, or deleting the
account that uploaded it does not yet remove its chunks from your vector
database: remove the file from each store it is attached to first.

`chunking_strategy` is kept as asked; `auto`, or none, is recorded as static
chunks of 400 tokens with 60 tokens of overlap. That is smaller than OpenAI's
`auto` (800 tokens, 400 overlap), deliberately. Send a `static` strategy to get
OpenAI's sizes.

### Deleting

Deleting a file from a store, or the store, first marks it as being deleted
and stops its ingestion: a worker checks for that mark before each write, and
sends nothing more once it finds it. The delete goes ahead at once. It deletes the file's chunks, by
filtering on the file's id and the generations it was ingested under where the
database can, and by every chunk id Otari recorded for the file where it
cannot, or drops the store's whole collection. Only once the database has
answered does Otari drop its own records.

A write can still land after the delete: one a worker had already sent, or one
whose check passed just before the mark and that it sends just after. Otari
cannot stop either. So every delete that
succeeds, of a file a worker had started on or a store one had written to,
leaves a record of what could land late: the file's generations, and
its chunk ids where the database cannot delete by filter, or the store's
collection names. **Nothing acts on that record yet.** The pass that will
delete those chunks again is not part of this version, and repeating the delete
does not do it: the file is no longer in the store, so the request answers 404.
Until that pass ships, such a chunk stays in your database. Search must never
return it: only the chunks of a file's published generation count, and a
removed file has none.

If the database cannot be reached, or answers without confirming the delete
went through, the request answers 502 and Otari's records are kept, still
marked. Make the same request again to finish it. The database itself may
already have applied a delete whose answer was lost; repeating it is safe
either way. Until the delete is finished, the file or store reads as before,
attaching it again answers 409, and its ingestion stays stopped. The file itself
stays in the Files API either way.

A store whose collection was never created (its dimension was not known yet)
is deleted, files included, whether or not the database answers. Ingestion may
still have made its collection without recording it (a worker that stopped
between creating it and saying so), so that collection is dropped too, best
effort, wherever the database can be reached; a warning in the log names one it
could not drop.

### Forgetting a store whose database is gone

If a workspace's own database is gone for good, deleting its stores can never
succeed, which also keeps its connection and its workspace from being deleted.
Try a normal delete first: a store that never got a collection is deleted
without reaching the database.
A workspace owner or admin can then forget the store, from a dashboard session
or with the master key. An API key cannot, whatever its scopes, and neither can
an ordinary member (403).

```bash
curl -X POST http://localhost:8000/api/v1/workspaces/<workspace-id>/vector-stores/<vector-store-id>/forget \
  -H "Otari-Key: <master-key>"
```

A store on the deployment's own database is not forgotten while that database
is still the one configured (409), whether or not it is reachable right now.
While it is reachable the normal delete works there; while it is down, deleting
answers 502 and keeps the store. Forgetting would leave a tenant's chunks among
other tenants' in a shared database where nobody could find them again. What the operator does
depends on what happened to that database:

- **The same database, restored or moved.** Keep its name (or, with no name,
  its URL) and point the URL at it. The normal delete works again. While it is
  down, deleting answers 502 and keeps the store, and forgetting still answers
  409.
- **A different database in its place, under the same name.** Otari cannot
  tell it apart from the old one, so forgetting still answers 409. The normal
  delete works instead: the new database has no such collection, which Otari
  takes as already dropped, so it removes its records. Any chunks left on the
  old database are the operator's to remove.
- **A different database under another name, or with no name and another
  URL.** The store can be deleted nowhere and can be forgotten; its record names
  the provider and the collections, but not the operator's address.

Forgetting removes Otari's records of the store, its files, chunk ids and jobs,
and never contacts the database. The normal delete never falls back to it. The
answer is a record that stays after the store, the connection and the workspace
are deleted. For a store on a workspace's own database it names the connection
(`connection_id`, `provider`, and `api_base` without any query string, fragment
or user info). For one on a former deployment database, `connection_id` and
`api_base` are null and only `provider` is given: the operator knows which
database that was from the deployment's own configuration. Either way it names
every collection the store had, a re-index's included (`collection_names`), who forgot it
(`forgotten_by`) and when (`forgotten_at`), so whoever runs that database can
find chunks that may still be there. Of two forgets of one store at once, the
second answers 404.

Who can read the records:

| Route | Who | When |
| --- | --- | --- |
| `GET /api/v1/workspaces/{workspace_id}/vector-stores/forgotten` | Any member of the workspace | While the workspace exists |
| `GET /api/v1/forgotten-vector-stores` | The deployment's operator: the master key, or the operator's own dashboard session | Always, deleted workspaces included; `workspace_id` narrows it to one |

Both are paged the way the store lists are (`limit`, `order`, `after`,
`before`), newest first by default.

There is no way to forget a single file. While its database is reachable, a file
can be removed normally, and so can any file of a store that never got a
collection, which needs no database. When the database is gone for good, every
file of a store that has a collection is stuck the same way, so the store is
what gets forgotten. A file left
attached blocks nothing else: neither the Files API's own delete nor the
connection waits on it.

## Ingestion

**Upgrading to the version that adds ingestion:** stop every instance of the
older version before the first new one starts, rather than replacing them one by
one. The new version changes the database as it starts, and an older instance
still running then fails every request that attaches a file. Files attached
before the upgrade were never ingested, and Otari did not record which API key
to bill for them, so the upgrade marks them failed with a message saying so:
remove each from its store and attach it again.

A background worker in each Otari process takes queued files one at a time. For
each file it reads the bytes from the Files API, extracts the text (the same
extractors the Files API uses), cuts it into chunks, checks your database
answers, embeds the chunks in batches with the store's embedding model, and
writes them to your database. When the store has no collection yet, the first
batch's vectors give its dimension and the collection is created then, once,
even with several files ingesting at the same time.

Each chunk is written under an id derived from the store, the file, the
job's current generation and the chunk's position. A generation is a random id
the job keeps while its attempts hand over cleanly, so a retried file
overwrites its chunks rather than adding copies. A job whose earlier attempt
ended with a write unconfirmed (a timeout, an unconfirmed answer, a broken
connection, a stop in the middle of the call) gets a new generation instead,
since that write may still land, and so does a file removed and attached again,
whose new set the old one's cleanup cannot touch. A batch that did land but
whose attempt ended before recording it is deleted before the next attempt
writes, so a generation only ever holds batches cut and embedded once. Its record
in your database carries the chunk's text and, as metadata, `file_id`,
`ingestion_id` (the generation), `vector_store_id`, `chunk_index`, `start_char` and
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
reason that may pass is tried again twice, after 1 and then 4 seconds, with the
same vectors. A
later attempt carries on after the last batch Otari recorded as written, so
only a batch whose write never landed, or landed but could not be recorded
(Otari's own database failed just then), is embedded, and billed, again. Two
cases start from the first chunk instead, and bill batches already written a second time: a write
your database never confirmed, and a worker that died mid-file, whose file
another takes over.

**A finished file** is `completed` with `usage_bytes` set to the size of its
chunks' text. A failed one is `failed`, with `last_error` in OpenAI's shape:

| `last_error.code` | When |
| --- | --- |
| `unsupported_file` | The file has no text Otari can extract (an image, a binary, an empty file). |
| `invalid_file` | The file is larger than `vector_store_ingestion_max_file_bytes`, makes more chunks than `vector_store_ingestion_max_chunks_per_file`, cannot be read, holds a piece the model refuses even cut small, or reaches a ceiling of extraction: 16 MiB of text, 1,000 pages of a PDF, or as many spreadsheet cells as one file is read for. A file cut short there fails rather than being indexed without its end, with a message naming the ceiling it reached; split it and attach the parts. |
| `server_error` | Anything else: a budget or the provider refused the embedding call, the key that attached the file is gone, revoked or expired, moved to another workspace, or lost one of the scopes attaching needs (checked before the file is read and before each embedding call), the model refuses the store's `embedding_dimension`, the model's vectors do not match the store's dimension, your database refused the connection's key or settings, the store's database is not configured, has changed since the store was created (a deployment database pointed elsewhere), or its key cannot be read, or your database kept failing. The message says which, in fixed words: a budget's or a provider's own refusal text goes to the gateway's log, not to the file, since anyone who can read the store can read the file's message. |

**Some failures keep what was paid for.** When a budget or a balance refuses
the embedding calls, a failure that may pass outlasts its retries (a file whose
worker died on its last try included), your database refuses the connection's
key or settings, or the store's database is not configured, has changed since
the store was created, or its key cannot be read, the chunks already written
stay in your database and Otari keeps its place. The file shows `failed`, with
`usage_bytes` counting the chunks kept, and its message ends "The chunks
already embedded are kept for 7 days: attach the file again to carry on." (the
number of days being `vector_store_ingestion_kept_chunks_days`).
Attaching the same file to the same store again, with no `chunking_strategy` or
`attributes` in the request, puts it back to `in_progress` and carries on after
those chunks; one with either is refused (409), as for any file already
attached. A resume carries on only when the text, how it is cut (the chunking
settings and Otari's chunker), the file's attributes and the store's model are
all as they were; otherwise it starts from the first chunk under a new
generation, embedding and billing every chunk again, and Otari tries to delete
the kept chunks when it completes or fails. If nobody resumes the file within
`vector_store_ingestion_kept_chunks_days` (7 by default), the worker deletes
the kept chunks and says so in the file's message once they are gone, and the
file can no longer resume. Each worker looks for kept chunks that are due
between files, about once a minute, cleaning up at most 10 files each time
while other files wait to be ingested. A worker busy on one long file looks again only once
that file is done, so with every worker busy a deletion can wait that long.
A deletion that fails is tried again a day later. Removing the file deletes
them at once. Every other
failure deletes what was written.

**A cleanup that cannot finish is not taken as done.** Each delete a worker
makes to clean up has the same deadline as removing a file (60 seconds), plus
up to 5 seconds to close its connection to your database. One that takes
longer, fails, or finds the collection missing while the store still exists
leaves the chunk ids recorded in Otari, so removing the file later still finds
them.

**Only a published generation is live.** When a file completes, Otari records
the generation that wrote it as the attachment's published one, then tries once
to delete the chunks of every other generation it has on record for the file.
The file is completed whether or not that works: chunks it could not delete stay
in your database, and on record, until the file is removed. Kept chunks,
a superseded attempt's chunks and a write that lands late all look like any
other chunk in your database until then, and a late write can land after that
delete. Search over a store must therefore keep a hit only when its
`ingestion_id` is the published generation of a completed file in the store:
filter on `ingestion_id` with those generations, or ask for more hits than it
returns and check them against Otari's records after the database answers.

A failure that may pass (your database unreachable, the provider rate limiting
or down, an attempt running past `vector_store_ingestion_job_timeout_sec`) is
retried, from the first chunk under a new generation when the attempt ended with
a write unconfirmed, and otherwise after the batches already written. It waits
15 seconds and then four times longer each time, up to 15 minutes, and the file
fails after `vector_store_ingestion_max_attempts` tries.
A write to your database that is under way when the time limit or a shutdown
stops the attempt gets up to 2 more seconds to land and be recorded, so its
batch is not embedded again. One that takes longer is stopped, but the request
may still land later, so the next attempt cannot trust what the stopped one
wrote: it starts from the first chunk under a new generation, embedding and
billing the whole file again, and Otari tries to delete the earlier generation's
chunks when it completes or fails. Text extraction runs on a small pool of
threads, as many as `vector_store_ingestion_concurrency`, which the time limit
cannot stop: an attempt stopped during it ends, but its thread runs on and holds
its place in the pool until the extraction finishes. A retry of the same file in
the same process waits for that thread, within its own time limit, before
extracting again. A worker stopped at shutdown tries to hand its file back
within those few seconds, without using up a try; if the hand-back fails, the
file waits for its lease as below, and the try counts. One that dies mid-file
holds it for `vector_store_ingestion_lease_sec`, after which another worker
takes it over. The dead worker may still have writes on their way, so the
takeover starts from the first chunk under a new generation, embedding and
billing the whole file again; nothing the dead worker sends later can change
or remove what the takeover publishes. A worker reports on its file every
third of that time, stamped with its own clock, so the clocks of every process
sharing the database must agree to well within the other two thirds (NTP does
this). Workers take files in the order they became ready, so a file taken
over is not left behind queued ones.

A file removed from its store, or a store deleted or forgotten, while its file
is being ingested stops the work before its next write. What that attachment's
job wrote is deleted by the removal itself, and again by the worker, best
effort, when it next finds the attachment gone. A collection it created for a
store that is gone is dropped. All of it only wherever the database can still be
reached (a forgotten store's often cannot, and a warning in the log says so). A
write that lands after both, or after the worker died, stays in your database:
the removal recorded it, and cleaning it up from that record is still to come
(see [Deleting](#deleting)). The worker can be turned off with
`vector_store_ingestion_enabled`, and files attached meanwhile wait in the
queue. The other settings are on the [Configuration](configuration.md) page.

### Downgrading

Downgrading the gateway's database below the revision that added the ingestion
worker (`c5e7a9b1d3f2`) is refused, before anything changes, while any vector
store holds a file: the earlier schema cannot record what ingestion wrote for
it. Remove the files from their stores, or delete the stores, first. It is
refused as well while a store's deletion is unfinished, since the earlier
schema would bring the store back: repeat the delete until it succeeds.

It is refused too while `vector_store_leftovers` holds a record, which removing
a file a worker had started on, or a store one had written to, leaves. Nothing
empties that table until the cleanup described under [Deleting](#deleting)
ships, so an installation that has ever done either must empty it by hand to
downgrade:

```sql
DELETE FROM vector_store_leftovers;
```

That gives up the only list of chunks and collections that may have reached a
vector database after their deletion. Anything that did stays there with nothing
in Otari pointing at it, so check the collections the records name first, or
keep a copy of the table.

### Limits

**Workspaces below their cap go first.** A workspace with
`vector_store_ingestion_max_running_per_workspace` files being ingested
(default 1), counted across every process sharing the database, is passed over
while a workspace below its cap has a file waiting: a free worker takes that
one's oldest file first. When every waiting workspace is at its cap, a free
worker takes the oldest waiting file, whichever workspace it is in, so a
deployment with one workspace still uses every worker. A file whose worker died stops counting once its lease runs
out. Set it to 0 to drop the preference entirely and take files purely by age.

So the cap bounds a workspace's share only while a workspace below its cap is
waiting. A
workspace that attaches thousands of files while the workers are idle can hold
every one of them; a workspace that queues a file afterwards waits only until
one of those files is done and a worker comes free, not for the whole backlog.
The cap counts files being ingested, not the workers there are, so with more
processes or more workers a busy workspace still yields all but its cap to
workspaces below theirs whenever they have files waiting.

What the cap does not do: it is not round-robin. Among the workspaces below
their cap, the one with the oldest waiting file goes first, and a workspace
gets no more than one worker back at a time as files finish. On PostgreSQL,
workers that claim at the very same moment do not see each other's claims, so N
of them can each take a workspace's last place under its cap and go over it by
up to N - 1 until those files are done. On SQLite claims take turns, and the
order is exact.
