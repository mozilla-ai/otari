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

This page is the reference for the management API. Searching a store and the
`file_search` tool are not available yet, and neither is ingestion: a file you
attach is queued and stays `in_progress` until ingestion ships. The OpenAI
SDKs' polling helpers for a store's files (`vector_stores.files.create_and_poll`
and `upload_and_poll`) reach the routes below but wait for a file to finish, so
they will not return until then. File batches (`vector_stores.file_batches` and
its helpers) are not served: attach files one at a time.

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
default scopes. A store belongs to the key's workspace and, unless it is shared,
to the person whose key created it (see [Who reaches a store](#who-reaches-a-store)).
The master key is refused because it names no workspace.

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

The example below uploads a file and attaches it, so its key needs three scopes:
`vector-stores:write`, `files:write` to upload, and `files:read` to attach.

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

### Who reaches a store

A new store is private to the person who created it: the user the creating key
belongs to. Any of that person's keys in the workspace reaches it, given the
scopes. To everyone else in the workspace a private store does not exist: every
route above answers 404 for it, never 403, and lists leave it out.

To share a store with the workspace, send `visibility` (an Otari addition to
OpenAI's body) as `"workspace"` when creating it or in a later update. The
store answers with `visibility` beside OpenAI's fields. With the OpenAI SDK:

```python
store = client.vector_stores.create(name="handbook", extra_body={"visibility": "workspace"})
client.vector_stores.update(store.id, extra_body={"visibility": "private"})
```

A shared store works for every key of the workspace that holds the scopes: it
can read the store, rename it, attach its own files, remove any file and delete
the store. Attaching a file to a shared store shares that file's text with the
workspace, since searching the store hands its chunks back.

Rules that go with it:

- **Only the creator changes `visibility`.** Anyone else who reaches the store
  (a colleague, on a shared one) may not change it: a request that would is
  answered 403, and nothing in it is changed. Sending the visibility the store
  already has changes nothing and is accepted from anyone.
- **A store turns private only once all its files are the creator's.** While a
  shared store holds a file someone else uploaded, making it private is
  refused (409): that person could no longer see or remove their file.
  Remove those files from the store first (any key that reaches the store
  can), then make it private.
- **Stores made before stores recorded their creator are shared.** They have no
  creator, so nobody can make them private. Create a new store to get a private
  one.
- **Keys minted with the master key without a `user_id`** all belong to one
  shared user, so they reach each other's private stores, as they already
  share files and budget. Name a `user_id` when minting a key to keep its
  stores apart.
- **A key that belongs to no user** reaches shared stores only, and can create a
  store only with `visibility` set to `"workspace"` (400 otherwise): a private
  store it made would be reachable by no key.

Privacy here is between the members of a workspace, not from the people who run
it. Whoever manages the workspace's vector database holds its credentials and
can read every chunk there directly, private stores' included; on the
deployment's own database, that is the operator. Inside Otari, a workspace's
owners and admins, from a dashboard session or with the master key, can see
that every store exists and delete or forget any of them, so a store is never
stranded. They get no route to a private store's files or search:

| Route | What it does |
| --- | --- |
| `GET /api/v1/workspaces/{workspace_id}/vector-stores` | List every store of the workspace, private ones included: `id`, `name` (null for a private store), `visibility`, `created_by` (the creator's user id), `created_at`, `file_count` and `usage_bytes`. Paged like the store lists. |
| `DELETE /api/v1/workspaces/{workspace_id}/vector-stores/{vector_store_id}` | Delete any store of the workspace, exactly as `DELETE /api/v1/vector_stores/{vector_store_id}` does, 502 included. |
| `POST /api/v1/workspaces/{workspace_id}/vector-stores/{vector_store_id}/forget` | Forget a store whose database is gone (see [below](#forgetting-a-store-whose-database-is-gone)). |

An ordinary member gets 403 on all three. A store's visibility does not change
what a connection change counts: moving or deleting the workspace's connection
is refused while any store, private or shared, is on it.

When the creator leaves:

- **Removed from the workspace** (or from its organization): their keys there
  are switched off, and their private stores stay private to them, reached by
  no key while they are away and again if they come back with a key. A
  workspace owner or admin can delete or forget them meanwhile.
- **Account deleted**: their files are deleted, and their stores are not,
  since deleting an account never reaches a vector database. Their private
  stores lose their creator (`created_by` becomes null) and stay private,
  reached by no key, until a workspace owner or admin deletes them; their chunks
  stay in the database until then. Their shared stores stay shared.
- **User deleted with `DELETE /api/v1/users/{user_id}`** (the API's users, not
  a sign-in account): that is a soft delete. The user's keys are switched off,
  so nothing reaches their private stores, and the stores still name them in
  `created_by`. Recreating a user with the same id (`POST /api/v1/users`)
  restores the user, and any key of that id that is switched back on or minted
  afresh reaches those private stores again, as it reaches the user's files.
  Reuse a deleted id only for the same person. A workspace owner or admin can
  delete or forget the stores meanwhile.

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

A default model and its dimension go together. A `PATCH` that changes
`default_embedding_model` without sending `default_embedding_dimension` clears
the dimension, since the old one was the old model's; send both to keep it
known. A `PATCH` that leaves the model alone keeps the dimension, and a `PUT`
sets both from its body. On the deployment, change or unset
`vector_store_default_embedding_dimension` whenever you change the model.

When the dimension is known (`embedding_dimension` in the request, or the
default that goes with the default model), the store's collection is created in
your database straight away, named `otari_<store id>_v1`. The number is the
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

Attaching a file needs a store the key reaches, a file the Files API serves to
the same key, in the same workspace, and a key that also holds `files:read`
(403 otherwise), since a store's search hands the file's text back. The same goes for `file_ids` when
creating a store. The file is recorded as `in_progress` and queued for
ingestion. `POST .../files/{file_id}` replaces its `attributes`; `null` clears
them.

`chunking_strategy` is kept as asked; `auto`, or none, is recorded as static
chunks of 400 tokens with 60 tokens of overlap. That is smaller than OpenAI's
`auto` (800 tokens, 400 overlap), deliberately. Send a `static` strategy to get
OpenAI's sizes.

### Deleting

Deleting a file from a store deletes its chunks in your database first, by
filtering on the file's id where the database can and by the recorded chunk ids
where it cannot. Deleting a store drops its whole collection. Only once the
database has answered does Otari drop its own records.

If the database cannot be reached, or answers without confirming the delete
went through, the request answers 502 and Otari's records are kept, so the same
request can be retried. The database itself may already have applied a delete
whose answer was lost; retrying is safe either way. The file itself stays in the
Files API either way.

A store whose collection was never created (its dimension was not known yet)
has nothing in the database, so deleting it, files included, never reaches the
database and works whether or not the database answers.

### Forgetting a store whose database is gone

If a workspace's own database is gone for good, deleting its stores can never
succeed, which also keeps its connection and its workspace from being deleted.
Try a normal delete first: a store that never got a collection is deleted
without reaching the database.
A workspace owner or admin can then forget the store, private or shared, from a
dashboard session or with the master key. An API key cannot, whatever its scopes, and neither can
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
find chunks that may still be there. A private store's record leaves its name
out (`vector_store_name` is null), and only its creator and the workspace's
owners and admins see it in the workspace's list. Of two forgets of one store
at once, the second answers 404.

Who can read the records:

| Route | Who | When |
| --- | --- | --- |
| `GET /api/v1/workspaces/{workspace_id}/vector-stores/forgotten` | Any member of the workspace: owners and admins see every record, anyone else the records of shared stores and of private stores they created | While the workspace exists |
| `GET /api/v1/forgotten-vector-stores` | The deployment's operator: the master key, or the operator's own dashboard session | Always, every record, deleted workspaces included; `workspace_id` narrows it to one |

Both are paged the way the store lists are (`limit`, `order`, `after`,
`before`), newest first by default.

There is no way to forget a single file. While its database is reachable, a file
can be removed normally, and so can any file of a store that never got a
collection, which needs no database. When the database is gone for good, every
file of a store that has a collection is stuck the same way, so the store is
what gets forgotten. A file left
attached blocks nothing else: neither the Files API's own delete nor the
connection waits on it.
