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

This page is the reference for the management API, for how attached files are
ingested, for searching a store, and for the [file search tool](#the-file-search-tool)
that lets a model search them during a Responses request. File batches (`vector_stores.file_batches` and its helpers) are not
served: attach files one at a time.

## Supported databases

Otari reaches a database through [any-vector](https://github.com/mozilla-ai/otari/tree/main/any-vector).
Today that is:

| Database | `provider` | Needs |
| --- | --- | --- |
| Qdrant, Cloud or self-hosted | `qdrant` | 1.20 or later for keyword and hybrid search |
| PostgreSQL, self-hosted or from a provider | `pgvector` | The pgvector extension, 0.8.0 or later. For a workspace's own database, a setting the operator turns on. See [PostgreSQL with pgvector](#postgresql-with-pgvector). |
| Pinecone, its serverless indexes | `pinecone` | A key that may create indexes. See [Pinecone](#pinecone) for what Otari creates in your project. |

## Connect your database

Each workspace has one vector database connection. A workspace owner or admin
sets it from a dashboard session or with the master key, [within its
reach](#what-the-master-key-reaches):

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
| `GET /api/v1/workspaces/{workspace_id}/vector-database` | Read the connection. Any member of the workspace may. The key is never returned, only `last4`, and no part of a PostgreSQL password: `has_api_key` says one is set. |
| `PUT /api/v1/workspaces/{workspace_id}/vector-database` | Create or replace the connection. |
| `PATCH /api/v1/workspaces/{workspace_id}/vector-database` | Change the fields sent. |
| `DELETE /api/v1/workspaces/{workspace_id}/vector-database` | Remove it. Refused (409) while a vector store uses it. See [after a connection is deleted](#after-a-connection-is-deleted-or-moved). |
| `POST /api/v1/workspaces/{workspace_id}/vector-database/test` | Ask the database what it can do and record the answer in `last_probe`. |

Rules the connection follows:

- **`api_base` must reach public addresses.** An address that resolves to a
  private, loopback or cloud metadata address is refused, and every call is
  dialed to the address that was checked, so a later DNS change cannot point it
  somewhere internal. To use a database on a private network, run Otari
  yourself and configure it as the deployment's database (below).
- **A key needs https.** A connection that holds an `api_key` must have an
  `https://` `api_base`, on `PUT` and on `PATCH`, so the key is never sent in
  the clear. A database without a key may use `http://`. PostgreSQL is always
  reached over TLS, with the server's certificate verified.
- **The key is encrypted** with `OTARI_SECRET_KEY`, as provider keys are.
- **Some providers have one address.** Leave `api_base` out for Pinecone; any
  other value is refused. Every other provider needs it, and none takes
  Pinecone's address.
- **A connection that stores use cannot move.** Its `provider` and `api_base`
  are fixed while any store is recorded on it, an empty one included; its key,
  `ca_certificate` and defaults can change. A new `api_base` on a connection that holds a key needs the key in the
  same request, since the next call would send it there.
- **A failed test is an answer, not an error.** `POST .../test` answers 200
  with `last_probe.ok` false and `last_probe.error` naming the kind of failure.

### PostgreSQL with pgvector

A workspace can connect a PostgreSQL database of its own only where the operator
has turned it on. It is off by default:

```yaml
vector_store_workspace_postgres_enabled: true
```

Turn it on where you trust the database servers your workspaces connect, such
as one team's self-hosted gateway. A server you do not control should not be
allowed yet, so leave it off on a deployment open to others. Otari checks and
bounds what these servers answer (see [Poolers and
connections](#poolers-and-connections)); that is a limit, not a guarantee.

Set it the same on every instance and worker. While it is off, connecting,
changing or testing such a database answers 403 and names the setting. If you
turn it off later, the connections already stored are not used: a search that
needs the database and a new store answer 403 (a search with no file to look in
still answers an empty page), files being ingested fail and can be attached again once it is
on, and data of deleted stores waiting to be removed is given up after a day and
listed with the [forgotten stores](#forgetting-a-store-whose-database-is-gone),
reason `database_not_allowed`, for you to delete by hand.
Such a connection can still be deleted, or replaced by one to another kind of database.

[The deployment's own database](#the-deployments-database) does not need the
setting.

Connect a PostgreSQL database that has the
[pgvector](https://github.com/pgvector/pgvector) extension by its connection
string:

```bash
curl -X PUT http://localhost:8000/api/v1/workspaces/<workspace-id>/vector-database \
  -H "Otari-Key: <master-key>" \
  -H "Content-Type: application/json" \
  -d '{
    "provider": "pgvector",
    "api_base": "postgresql://otari@db.example.com:5432/app",
    "api_key": "<password>",
    "default_embedding_model": "openai:text-embedding-3-small",
    "default_embedding_dimension": 1536
  }'
```

You can also paste the string as your provider shows it, password included, and
leave `api_key` out. Otari takes the password out and stores it as it stores a
key: encrypted, and never returned.

#### Prepare the database

Otari never installs the extension, which takes rights its user should not have.
Install it once, then give Otari a user of its own:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE ROLE otari LOGIN PASSWORD '<password>';
CREATE SCHEMA otari AUTHORIZATION otari;
```

That is all the user needs where every user may connect to the database and use
the schema the extension is in, as PostgreSQL's defaults allow. Otherwise add
`GRANT CONNECT ON DATABASE app TO otari` and `GRANT USAGE ON SCHEMA <schema> TO
otari`. pgvector 0.8.0 is the oldest Otari takes; install the newest your
provider offers, since later releases fix bugs in it.

Otari makes one table per store, in a schema named `otari`, and touches nothing
else. To use another schema, add `?schema=<name>` to the address. A connection
that stores use cannot change its schema, any more than its server.

#### Change the password or the user

**The same user with a new password** is always accepted. Change it in
PostgreSQL, then send it as `api_key` with `PATCH`. For the deployment's
database, change it where it already is, in `vector_store_database_url` or in
`vector_store_database_api_key`, and restart: Otari does not start with a
password in both. Calls fail with `authentication` between the two steps.

**Another user** is part of the address, so on a workspace's connection it is a
move: `PUT` and `PATCH` answer 409 while any store is recorded on the
connection, an empty one included. Do not hand the tables to another user or
take rights from the current one while there are stores: Otari goes on signing
in as the current user. To replace it, delete the workspace's stores, change the
connection, and keep the old user as it is until [their removals
end](#after-a-connection-is-deleted-or-moved), about a day as a rule, since
Otari still signs in as it to remove what those stores left. The new user needs the rights above.

The deployment's database takes another user while stores are on it. A table
belongs to the user that made it, and only its owner can drop it, so go in the
order below. From step 2 on, starting Otari with the old user again is not
enough to go back: it has no rights on the tables the new user makes or is
given. To go back, stop Otari, swap the membership with
`REVOKE otari FROM otari_new; GRANT otari_new TO otari;`, and only then start it
with the old user. If step 5 has run, let the old user sign in again first, with
`ALTER ROLE otari LOGIN;`.

1. In that database, as a superuser, make the new user a member of the old one.
   It can then use and drop every table there is:

   ```sql
   CREATE ROLE otari_new LOGIN PASSWORD '<password>';
   GRANT otari TO otari_new;
   GRANT USAGE, CREATE ON SCHEMA otari TO otari_new;
   ```

   Give it directly any other right the old user was granted, such as `CONNECT`.
   Then sign in to that database as `otari_new`, from where Otari runs, and
   check that this answers `t` twice. Nothing has changed for Otari yet:

   ```sql
   SELECT pg_has_role('otari', 'USAGE'), has_schema_privilege('otari', 'CREATE');
   ```
2. Change the user in `vector_store_database_url`, and the password. Stop every
   instance and worker before the first one starts with the new user: one still
   on the old user cannot use a store made with the new one.
3. Once they all run as the new user, hand over the tables the old one owns in
   the schema, with their indexes, and nothing else:

   ```sql
   DO $$
   DECLARE
     store regclass;
   BEGIN
     FOR store IN
       SELECT oid FROM pg_class
       WHERE relnamespace = 'otari'::regnamespace AND relowner = 'otari'::regrole AND relkind = 'r'
     LOOP
       EXECUTE format('ALTER TABLE %s OWNER TO otari_new', store);
     END LOOP;
   END $$;
   ```

4. Take the membership away, so that the new user stands on its own:

   ```sql
   ALTER SCHEMA otari OWNER TO otari_new;
   REVOKE otari FROM otari_new;
   ```

   Check it: search a store made before the change, then create a store, ingest
   a file into it, search it and delete it. If one fails, `GRANT otari TO
   otari_new` gives the rights back while you find the one that is missing.
5. Only then retire the old user:

   ```sql
   ALTER ROLE otari NOLOGIN;
   ```

#### What a connection test says

`POST .../test` says what is missing. `last_probe.error` is one of these, beside
the general ones such as `authentication`, `network` and `timeout`:

| `last_probe.error` | What to do |
| --- | --- |
| `extension_missing` | Run `CREATE EXTENSION vector` in this database. |
| `extension_too_old` | Update pgvector to 0.8.0 or later. |
| `certificate_refused` | The server's certificate could not be verified. Send `ca_certificate`, and check that the address uses the host name on the certificate. |
| `database_not_found` | The server has no database of the name in the address. |
| `permission_denied` | Let the user create tables in the schema. |
| `read_only` | The address leads to a read replica. Use the primary's. |

#### TLS and the CA certificate

On a workspace's connection, Otari always verifies the server's certificate and
its host name, as `sslmode=verify-full` does. An address that asks for `require`
or `verify-ca` is accepted and verified in full all the same; one that asks for
less is refused. [The deployment's database](#the-deployments-database) follows
the `sslmode` its URL gives, and `require` there does not verify the certificate.

Otari does not support channel binding, so an address with
`channel_binding=require`, as Neon shows it, is refused. Remove that parameter;
a workspace's connection still verifies the certificate and the host name.

Some providers sign their servers' certificates with an authority of their own,
which no system knows, Amazon RDS and Supabase among them. Download the
provider's certificate and send its text as `ca_certificate`:

```bash
jq -n --rawfile ca provider-ca.pem '{ca_certificate: $ca}' |
  curl -X PATCH http://localhost:8000/api/v1/workspaces/<workspace-id>/vector-database \
    -H "Otari-Key: <master-key>" -H "Content-Type: application/json" -d @-
```

It must hold PEM certificates and nothing else, a private key least of all, in
at most 262,144 characters. It replaces the public authorities for this
connection. Reads show only `has_ca_certificate`; send `null` to remove it. A
server whose certificate does not carry the host name you connect to cannot be
used, even with its CA certificate.

#### Poolers and connections

Each Otari process holds at most four connections per sign-in, opened when
needed and closed after 30 seconds without use. The four are those in use or
ready for it: one that is closing can overlap with the next for a moment. A
sign-in is one address, user,
password and CA certificate, so the limit is not one for the whole database:
after you change the password, connections with the old one can stay open beside
the new ones until they have gone 30 seconds without use, and workspaces that
connect one database as different users have four each. Count four for every
sign-in and process, and twice that while a password changes. A pooler in
front, such as PgBouncer, works in session and in transaction mode.

Otari checks and bounds what the server answers, and ends a connection that
breaks those rules, which `last_probe.error` shows as `network`. Limits a
healthy server can meet:

- TLS 1.2 needs an ECDHE cipher, which every current server and pooler offers.
- The server's certificates are together at most about 16 KB.
- A password is stored with at most 100,000 `scram_iterations` (PostgreSQL's
  default is 4,096).

The answers being read from every workspace's PostgreSQL database together hold
at most 32 MB in one Otari process. Past that the largest search fails with
"too much is being read from vector databases at once" and can be made again.

#### Limits and search

- Vectors have at most 4,000 dimensions. Up to 2,000 they are stored in full,
  and above that at half the precision, which is what pgvector can index.
- A chunk's text and attributes are together at most 64 KiB. A chunk with more
  than 32 KiB of text, such as a table padded with long runs of spaces, is cut in
  parts, each its own record with a `chunk_part` field.
- Vector search uses an approximate index. When it finds fewer chunks than
  asked, Otari searches again without the index, so a narrow filter still finds
  every chunk it matches.
- Hybrid search is always there. Its keyword half ranks with PostgreSQL's
  `ts_rank`, which counts how often a word occurs but not how rare it is across
  the store, as Qdrant's BM25 does.
- Words are matched as written, in lower case, in every language: `refund` does
  not find `refunds`. English words such as `the` and `what` are left out of the
  query. Those of other languages are not, so a question in another language
  leans more on them; `search_mode: "vector"` avoids that.

### Pinecone

A key is all it takes:

```json
{
  "provider": "pinecone",
  "api_key": "<pinecone-key>",
  "region": "aws/us-east-1",
  "default_embedding_model": "openai:text-embedding-3-small"
}
```

The key must be allowed to list and create indexes and to read and write data.
One that may not create them fails a file with "the key may not create indexes".

**Otari creates the indexes.** A Pinecone index holds vectors of one width, in
one region, for good. So Otari creates one the first time a store needs it,
named for example `otari-1536-cosine-aws-us-east-1`, and keeps each store in a
namespace of its own there. Stores with vectors of the same width share the
index. A first file can wait up to a minute while its index gets ready.

**Otari never deletes an index.** Deleting a store deletes its namespace.
Deleting the connection leaves the indexes, empty once the stores' data is gone;
delete them in Pinecone's console if you want them gone.

**`region` says where new indexes go**, as `cloud/region`. Left out, it is
`aws/us-east-1`, the only region Pinecone's free plan offers. Changing it moves
nothing: a store with data stays where it is and keeps working.

**Your plan's limits apply.** On the free plan that is 5 indexes, so stores of at
most 5 different vector widths, and 100 stores in each. Past a limit, a file
fails and its message names the limit. Attach it again once there is room.
Pinecone also holds at most 100,000 bytes of text in a record. A chunk over that,
such as a table padded with long runs of spaces, is cut in parts, each its own
record with a `chunk_part` field.

**A new key must be for the same project.** Every Pinecone project has the same
address, so Otari looks for one of the workspace's collections with the new key
before it saves it. While stores have data, it refuses (400) a key that finds
none of them, or any new key while Pinecone does not answer.

**Keep the old key valid for a day after deleting your last store.** With no
store left to look for, a new key is saved even when Otari could not tell whose
project it is for. Data still waiting to be [deleted](#deleting) is then removed
with the old key, and the answer's `notice` says so. If you revoke the old key
first, Otari tries the new one, and uses it only where it finds the data. Where
it finds none, the removal is retried for a day and then listed with the
[forgotten stores](#forgetting-a-store-whose-database-is-gone), even if nothing
was left.

**A file is completed once searches find it.** Pinecone's searches see a write a
moment after it is made, usually under a second. Otari waits for that, for at
most two minutes, then completes the file anyway and logs a warning.

**Removed chunks go a moment after Pinecone accepts the delete.** A removal
counts as finished once Pinecone has taken it. Someone searching the project
directly can still see the chunks until its searches catch up, usually under a
second. Otari's own search leaves them out from the start.

**A key change while a first file is ingested leaves an empty namespace, for a
while.** The store then takes a new name for its collection, such as
`otari_<store id>_v1_1a2b3c4d`, and a worker deletes the old namespace with the
key it was made with. The store never goes back to the old name, so this is safe
even if you put the old key back. The old key must stay valid for this too, and
the answer's `notice` says so. If the namespace cannot be deleted for a day, it is
listed with the forgotten stores under its own name.

**Upgrade first.** Connect Pinecone only once every instance and worker runs a
version that supports it: an older one cannot ingest into it or delete from it.

### After a connection is deleted or moved

Deleting a connection, or the workspace that holds it, answers at once, and the
connection is gone from every read, list and test straight away; a new one can
be made at once. If data of deleted stores is still waiting to be removed from
the database (see [Deleting](#deleting)), Otari keeps the old address and key
until that removal ends, then erases them: about a day at most, once the window
for late writes has passed, or once it still fails 24 hours after it was made.
The exception is a removal that Otari keeps putting off because it is itself
busy, reading too much from PostgreSQL databases at once: that one is not given
up, and its address and encrypted key are kept until it runs, however long that
takes. The operator sees it as `outcome="deferred"` in the
`otari_vector_store_removals_total` counter. The key stays encrypted as
it was, nothing in the API or the dashboard can read or use it, and it is erased
as soon as the last of those removals is done or given up. With nothing
waiting, the delete erases everything at once.

Pointing a connection at another `api_base` works the same way: for up to a
day, or longer for a removal put off as above, Otari still contacts the old
address with the old key to remove deleted stores' data there, and deletes
nothing on the new one.

On PostgreSQL those removals also use the CA certificate saved with them, which
can no longer be changed: let them finish before you give the server a
certificate that CA does not validate, or they are given up and listed with the
forgotten stores, for you to delete by hand.

Erasing the account that owned the workspace blanks a kept key at once, as it
does the workspace's live keys. The removals waiting on it then fail, and are
given up and listed with the forgotten stores a day after they were made.

### The deployment's database

On a deployment you run, the operator can configure one database for every
workspace that has not connected its own. This one may be on a private network,
and may use `http://` even with a key: it is the operator's own network, and a
self-hosted Qdrant on it often runs without TLS. Use `https://` wherever the
traffic leaves a network you trust. Pinecone is always reached over `https://`:
Otari does not start with an `http://` address for it.

For PostgreSQL, `vector_store_database_url` is `postgresql://user@host:5432/database`
and `vector_store_database_api_key` the user's password. The server's
certificate is verified unless the URL says otherwise: add `?sslmode=disable`
for a server without TLS, `?sslmode=require` for TLS with a certificate that is
not checked, or `?sslrootcert=/path/to/ca.pem` to name the authority that signed
it. `sslrootcert` goes with `verify-ca` or `verify-full`, the default, and is
refused beside another `sslmode`. Give it a database of its own rather than the gateway's: a large ingestion
would compete with every request for it.

```yaml
vector_store_database_provider: qdrant
vector_store_database_url: http://qdrant.internal:6333
vector_store_database_api_key: ${QDRANT_API_KEY}
vector_store_database_name: shared-qdrant
vector_store_default_embedding_model: openai:text-embedding-3-small
vector_store_default_embedding_dimension: 1536
```

For Pinecone, leave `vector_store_database_url` out, and set
`vector_store_database_region` if new indexes should go elsewhere than
`aws/us-east-1`. The URL cannot tell two Pinecone projects apart, so
`vector_store_database_name` is required: give it another value whenever you
change to a key of another project. If you forget, Otari logs a warning at
startup when the key finds none of the stores it looks for, at most 10. A
removal that does not find a store's collection is not taken as done either: it
is retried for a day, then listed with the forgotten stores as
`database_changed`. The same happens if you deleted the namespace yourself.

After a move to another Pinecone project, a namespace whose creation was cut
short just before the move can stay behind, empty, in the former project. Delete
it by hand: its name starts with `otari_<store id>_v`. If you forgot to change
`vector_store_database_name`, the forgotten stores may not list it.

A store remembers which database it was created on. Connecting a workspace
database later does not move the stores already on the deployment's.

The store records the database by `vector_store_database_name` when it is set,
and by the URL otherwise. Changing `vector_store_database_api_key` is always
fine, except to another Pinecone project's (above). For Pinecone, change it when
no removal is waiting: Otari cannot tell a new key of the same project from
another project's, so a store already deleted once, but not yet a second time,
can end up listed with the forgotten stores although nothing is left. With a name, the URL's host,
port and scheme can change too, as long as the name stays; on PostgreSQL the
user can change even without one, in [this order](#change-the-password-or-the-user).
Without one, a new URL reads as another database: deleting a
store made before still answers at once, but the worker does not look for its
chunks on the new server, where it would find nothing and lose track of the
ones still on the old one. It keeps trying for a day, then lists the removal
with the [forgotten stores](#forgetting-a-store-whose-database-is-gone). Point
the URL back within that day and the removal finishes.

So set the name before you change the URL. Stores made before the name was set
are recorded by the URL. While that URL is still the one configured, they all
move to the name together, in one statement: when an instance with the name set
starts, and again when a store is created on the deployment's database. Reading,
listing or deleting stores does not move them. In order:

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
another database, as described above.

Neither the name nor the URL can tell when the same URL is pointed at another
server, by DNS or a proxy, and the same holds for a workspace's own connection:
keep a database's address and contents together when you move it.

## Vector stores

The routes are OpenAI's and take an API key holding the `vector-stores:read` or
`vector-stores:write` [scope](https://docs.otari.ai/guides/control/api-keys#scopes). Neither is in a new key's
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
| `POST /api/v1/vector_stores/{vector_store_id}/search` | `vector-stores:read`, `files:read` and `inference:run` |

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

Text that cannot be stored is refused (422) wherever a request carries it: a
store's `name`, the keys and values of its `metadata`, and the keys and values
of a file's `attributes`, on create, attach and update alike. That is a NUL
character, or half of a surrogate pair (what is left of an emoji cut in two, as
`"\ud83d"`). Versions up to 0.76 took the half pair. Where one is already
stored, answers show the replacement character (U+FFFD) in its place.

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
workspace: [search](#search) hands its chunks back to anyone who reaches the
store.

Rules that go with it:

- **Only the creator changes `visibility`.** Anyone else who reaches the store
  (a colleague, on a shared one) may not change it: a request that would is
  answered 403, and nothing in it is changed. Sending the visibility the store
  already has changes nothing and is accepted from anyone.
- **A store turns private only once all its files are the creator's.** While a
  shared store holds a file someone else attached, making it private is
  refused (409): that person could no longer see or remove their file. The
  answer names up to five of those files and counts the rest. Remove them from
  the store first (any key that reaches the store can), then make it private.
  A file deleted from the Files API leaves every store it was in, so it no
  longer stands in the way.
- **A store an earlier version left half deleted keeps its visibility.** Before
  this version a delete that could not reach the database answered 502 and left
  the store or file marked. A change of visibility is refused (409) while such a
  mark remains; repeat the delete, which now answers at once.
- **Stores made before stores recorded their creator are shared.** They have no
  creator, so nobody can make them private. Create a new store to get a private
  one.
- **Keys minted with the master key without a `user_id`** all belong to one
  shared user, so they reach each other's private stores, as they already
  share files and budget. Name a `user_id` when minting a key to keep its
  stores apart.
- **A service key minted in the dashboard** belongs to a user of its own, not to
  the person who minted it. The private stores it creates are reached by that key
  alone, so share the ones people need too.

Privacy here is between the members of a workspace, and from its owners and
admins in the dashboard. It is not privacy from the people who run things:

- Whoever manages the workspace's vector database holds its credentials and can
  read every chunk there directly, private stores' included. On the deployment's
  own database, that is the operator.
- Whoever holds the master key can, [within its
  reach](#what-the-master-key-reaches), mint a key for the creator of a private
  store and read it with that key. Elsewhere that is refused, but they also
  administer every account, password links included, so do not count on it to keep
  a private store from them.

A workspace's owners and admins can see that every store exists and delete or
forget any of them, from a dashboard session or, [within its
reach](#what-the-master-key-reaches), with the master key. These routes show
nothing of a private store's files or search:

| Route | What it does |
| --- | --- |
| `GET /api/v1/workspaces/{workspace_id}/vector-stores` | List every store of the workspace, private ones included: `id`, `name` (null for a private store), `visibility`, `created_by` (the creator's user id), `created_at`, `embedding_model`, `file_count` and `usage_bytes`. Paged and shaped like the store lists. |
| `DELETE /api/v1/workspaces/{workspace_id}/vector-stores/{vector_store_id}` | Delete any store of the workspace, exactly as `DELETE /api/v1/vector_stores/{vector_store_id}` does. |
| `POST /api/v1/workspaces/{workspace_id}/vector-stores/{vector_store_id}/forget` | Forget a store whose database is gone (see [below](#forgetting-a-store-whose-database-is-gone)). |

An ordinary member gets 403 on all three, and someone who cannot see the
workspace gets 404. A manager removed or demoted while a delete or forget is
starting gets 403, and nothing is changed. None of these answers says whether the
store exists. An owner's or admin's own API key is a
key like any other: it reaches shared stores and its user's private ones, not a
colleague's. These three routes work with `files_api_enabled` off too, so stores
can still be cleaned up when no key reaches them. A store's visibility does not change
what a connection change counts: moving or deleting the workspace's connection
is refused while any store, private or shared, is on it.

When the creator leaves:

- **Removed from the workspace** (or from its organization): their keys there
  are switched off, which fails any file of theirs still waiting to be
  ingested, and their private stores stay private to them, reached by
  no key while they are away and again if they come back with a key. A
  workspace owner or admin can delete or forget them meanwhile.
- **Account deleted**: a private store stays private with no creator
  (`created_by` becomes null), so no key reaches it. A workspace owner or admin
  can still list it, delete it or forget it, and its chunks stay in the database
  until one of them deletes it. If nobody else was active in the organization,
  nobody is left to do that: the chunks stay until someone removes them in the
  vector database directly. So if you are alone in your organization, delete your
  stores before your account. Shared stores stay shared. The records of their
  forgotten stores lose their creator the same way. The person's files are
  deleted, which removes them from every store they were attached to, shared
  ones included, and any still waiting to be ingested fails. The
  deletion waits its turn for each store it clears, so ingestion into a busy
  one can delay it, and other changes to the person's organizations and
  workspaces wait with it, each wait bounded by `db_command_timeout` and
  `db_statement_timeout_ms`.
- **User deleted with `DELETE /api/v1/users/{user_id}`** (the API's users, not
  a sign-in account): that is a soft delete. The user's keys are switched off,
  so nothing reaches their private stores, and the stores still name them in
  `created_by`. Recreating a user with the same id (`POST /api/v1/users`)
  brings that user back: once one of their keys is switched on again, or a new
  one is minted for that id, it reaches their private stores and files again.
  Reuse a deleted id only for the same person. A workspace owner or admin can
  delete or forget the stores meanwhile.

#### What the master key reaches

On a workspace's routes the master key acts as the [bootstrap
operator](sign-in.md#the-bootstrap-operator)'s account, in that account's active
organization. It manages vector stores and their database there only where that
account is an owner or admin: as a plain member it gets 403. A workspace of any
other organization answers 404, when minting a key for it too.

### The embedding model

A store is pinned to one embedding model when it is created. Otari reads it
from these, in order:

1. `embedding_model` in the create request (an Otari addition to OpenAI's body),
2. the workspace connection's `default_embedding_model`,
3. the deployment's `vector_store_default_embedding_model`.

With none of them, creation is refused (400). The store answers with
`embedding_model` and `embedding_dimension` beside OpenAI's fields. Updating the
store with another value for either is refused (400): the stored vectors were
made by that model. [Re-index the store](#re-indexing-to-another-model) to move
it to another one. Changing the workspace's or the deployment's default moves no
existing store.

The name can be an alias, a routing policy or a catalog id, which an operator
may later point at another model. Ingestion resolves the name as the attaching
key's embeddings call would, and pins the model it reached once that model has
embedded a first batch of the right dimension, before anything is written. A
name that first reaches a model that cannot embed (a chat model, say) fails the
file and pins nothing, so once it is fixed the next file uses it. Every
embedding call after the pin uses the pinned model, so a store never holds
vectors of two models, and search embeds its queries with it too. The
store's name for the model is not read again: pointing an alias elsewhere
changes nothing for a store that is pinned. What is checked, at the start of
each attempt and at each embedding call, is that the pinned provider instance
and model still resolve on the deployment. A store not pinned yet holds no
chunks.

If the pinned model stops resolving (its provider instance removed, say), files
fail with a message naming the store's model, and attaching one again answers
409; once the model is configured again, remove the file and attach it anew. A
file that has not started fails before anything is embedded. One part way
through was already billed for the batches embedded before, and Otari tries to
delete its chunks.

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
`embedding_dimension`, is treated as if the dimension came from a default (the
request was not stored), so its model is not asked for it: if that model's
default size differs, files fail with a dimension mismatch. Create the store
again to fix it. The number is the index version, so a later re-index can build
its collection beside the one in use. When the dimension is not known, the
collection is created once the first file is ingested. A file whose vectors are
wider than the database holds (65,536 dimensions on Qdrant, 20,000 on Pinecone, 4,000 on PostgreSQL) fails, and leaves
the store unpinned and without a collection.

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
  before dropping it by hand: its name starts with `otari_<store id>_v1`, and if that
  store exists (`GET /api/v1/vector_stores/<store id>` with a key of the
  workspace), the collection is the store's and must stay.

### Re-indexing to another model

A re-index moves a store to another embedding model, or to another dimension of
the same one, while it stays searchable:

```bash
curl -X POST http://localhost:8000/api/v1/vector_stores/<store-id>/reindexes \
  -H "Otari-Key: <key>" \
  -H "Content-Type: application/json" \
  -d '{"embedding_model": "openai:text-embedding-3-large"}'
```

Workers embed every file again into a second index. Searches use the old index
until all files are in the new one, then the store changes to it in one step.
These routes are Otari's own: OpenAI's API has none for this.

| Route | What it does |
| --- | --- |
| `POST /api/v1/vector_stores/{id}/reindexes/estimate` | What one would cost. Takes `embedding_model` and `embedding_dimension`, and starts nothing. |
| `POST /api/v1/vector_stores/{id}/reindexes` | Start one. Takes `embedding_model`, `embedding_dimension` (the model's own when left out) and `skip_failed_files`. |
| `GET /api/v1/vector_stores/{id}/reindexes` | List the store's re-indexes, newest first, a page at a time. |
| `GET /api/v1/vector_stores/{id}/reindexes/{reindex_id}` | Read one: its `status`, its `file_counts`, and in `error` why it is paused or failed. |
| `GET .../{reindex_id}/files` | List its files, a page at a time. `filter=failed` lists those that failed, each with its `last_error`. |
| `POST .../{reindex_id}/resume` | Carry on with a paused one. Takes `skip_failed_files` and `retry_skipped_files`. |
| `POST .../{reindex_id}/cancel` | Stop one that has not completed. The store keeps its model and index. |
| `POST .../{reindex_id}/roll_back` | Go back to the model and index the store had before a completed one. |
| `POST .../{reindex_id}/delete_old_index` | Delete the index a completed one left, before its time. |

The store itself answers `reindex`, the id and status of its latest one, null if
it never had any.

**What it costs.** The estimate answers `estimated_cost_usd` and
`estimated_tokens`, from the size of the files' text at about four bytes a token.
That runs high for text outside the Latin alphabet. A model with no known price
answers null, not zero, and where the deployment requires prices
(`require_pricing`), starting that re-index is refused (402). It also gives `estimated_index_bytes`, the text and
vectors the new index will hold before what the database adds, when you name an
`embedding_dimension`, and `passages_split_above_tokens`, above which passages are
cut for the new model. It needs `vector-stores:read` only, and answers whatever
is left of the key's budgets or the organization's balance. The re-index keeps the figure it started with in
`estimated_cost_usd`, and adds up what its calls cost in `cost_usd`, which stays
null until one had a price.

**Who may.** Any key that may change the store: `vector-stores:write`, and for a
store shared with the workspace, any key of the workspace. Starting and resuming
also need `files:read` and `inference:run`, as attaching a file does.

**Who pays.** The key that started the re-index, and after a resume the key that
resumed it. Each embedding call is billed as its own usage row. Before a start
or a resume, Otari checks that the files still to embed, at about four bytes a
token, fit the dollar and token limits of the budgets that apply to the key, and
refuses otherwise (403). It answers 402 when the organization's balance is too low,
or when the model has no price and the deployment requires one. A budget's limit
on requests is only checked for one more request: how many calls the re-index will
make is not known yet. A resume with nothing left to embed needs no budget. Nothing
is held for the whole re-index: other spending can still use the budget up
meanwhile, and the re-index then pauses.

**One at a time.** Starting the re-index that is already under way answers that
one. Starting another while it is under way answers 409, except that asking for
the model and dimension the store already uses answers 400.

**When it pauses.** `status` is `paused`, `error.code` says why, and
`error.message` what to do. Files already in the new index are not embedded
again after a resume.

| `error.code` | What stopped it |
| --- | --- |
| `api_key` | The paying key was deleted, turned off or expired, or lost a scope |
| `budget` | A budget or balance is spent |
| `access` | The key may not use the model |
| `embedding_model` | The new model does not answer, or no longer resolves |
| `embedding_dimension` | The model has begun to answer with vectors of another size than the new index holds |
| `vector_database` | The workspace's database refuses or cannot be used |
| `files_failed` | Some files could not be brought over |
| `unexpected` | Something failed in Otari itself. The gateway's log says what |

**When it fails.** `status` is `failed` when no resume could help. The store keeps
its model and index, and `error` says why. The new index is deleted; one the store
was going back to stays for as long as it is kept. Start another once that is put
right.

| `error.code` | What ended it |
| --- | --- |
| `embedding_dimension` | The new model, or the earlier one when going back, does not make vectors of the dimension asked, or of one the database can hold |
| `embedding_model` | The new model does not resolve on the deployment, or takes too little text at once for the store's passages |
| `nothing_to_change` | The name reaches the model and dimension the store already uses |
| `vector_database` | The database refuses an index of that dimension, or something other than Otari deleted the new index, or the one to go back to |

**Files that fail.** The store does not change while a file has failed. Resume to
try those files again, or resume with `skip_failed_files: true` to go on without
them: each then shows as `failed` in the store and can be attached again. A file
skipped this way stays skipped at later resumes, and a file that fails later
pauses the re-index again, unless the start allowed for it.
`retry_skipped_files: true` brings the skipped ones back. With
`skip_failed_files: true` at the start, the re-index does not pause for failed
files as long as they are at most one file in ten, after a resume too. The
re-index shows that in `skip_failed_files`.

**What a search key needs.** Searches embed their query with the store's model,
so a key with a model allowlist must allow the new one. The estimate and the
answer to a start have `search_access`: how many of the workspace's keys can
search the store now (`active_keys`, those allowed its current model), and how
many of those may not use the new model (`keys_without_model`). It is a count for
you to act on and blocks nothing.

**The old index** stays in your database for 7 days after the change
(`vector_store_reindex_kept_index_days`), until `old_index_kept_until`, and takes
its space until then. `delete_old_index` has a worker delete it now. A file that
is still only in the old index then shows as failed and can be attached again.
While the store is being re-indexed again from the index this re-index built,
`delete_old_index` answers 409: the new re-index may still need the old index. It
still goes on its date.

**Going back.** While the old index is kept, `roll_back` returns the store to it
and to the model it was built with:

```bash
curl -X POST http://localhost:8000/api/v1/vector_stores/<store-id>/reindexes/<reindex-id>/roll_back \
  -H "Otari-Key: <key>"
```

It answers a new re-index, whose `rolls_back` is the id of the one it undoes.
Follow it, resume it or cancel it like any other.

- Files added since the change are embedded with the earlier model first, and the
  key that asked pays for them. Until they are all in, the store stays as it is.
  With no such file, the store changes within seconds and nothing is billed. The
  one exception is a store that had no file before the change: its earlier index is
  made, or checked against the model, which embeds a few sample texts. A budget can
  refuse that. If that index is for vectors of another size than the model answers
  with now, going back fails and the store stays as it is. The code is
  `embedding_dimension` when the store was created with an `embedding_dimension` of
  its own, and `vector_database` otherwise. Point the model's name back if it was
  pointed elsewhere, start a re-index to the earlier model, or delete the old index.
- If going back is cancelled while it is making the earlier index, going back again
  uses the same model, whatever its name reaches by then. An index made with the
  store, because its dimension was known, is still empty and tied to no model, so
  going back again uses whatever the name reaches then.
- If the earlier index had files, and the earlier model has since begun to answer
  with vectors of another size, going back pauses with `embedding_dimension` when
  there are files to embed. With none it completes, as nothing is embedded, and
  searches fail until the model answers as before.
- Files that were left out of the change are searchable again, with nothing to
  attach or pay.
- The index the store leaves is kept as long as any other, 7 days unless
  `vector_store_reindex_kept_index_days` says otherwise, counted from the going
  back. So you can roll back the going back too, with its own id.
- Going forward again that way embeds only the files the newer index does not have:
  those added since the store went back. Files that the first re-index left out, and
  that were not attached again since, stay left out and show as `failed` again. If
  that one was started with `skip_failed_files`, so is this one.
- Asking twice answers the same re-index. Cancelling it keeps the store on the
  newer model, and the old index until its time is over.
- While it is under way, paused included, the old index is not deleted even if its
  time runs out.

It needs the scopes a start needs, and a key that may use the earlier model.
Otari answers 409 when the re-index has not completed, when its old index was
deleted or its time is over, when another re-index is under way, when the store is
being deleted, or when it has changed index again since: roll back the latest one
first. It also answers 409 when a store that had no file before the change already
uses the earlier model, under another name. It answers 400 when the earlier model
no longer resolves, even with nothing to embed, since no search would work after
the change.

#### Every store of a workspace

Changing a connection's `default_embedding_model` applies to new stores only. To
move the stores you have, make one call:

```bash
curl -X POST http://localhost:8000/api/v1/vector_stores/reindexes \
  -H "Otari-Key: <key>" \
  -H "Content-Type: application/json" \
  -d '{"embedding_model": "openai:text-embedding-3-large"}'
```

It starts one re-index per store, each as described above, and this key pays for
all of them.

| Route | What it does |
| --- | --- |
| `POST /api/v1/vector_stores/reindexes/estimate` | What moving them would cost, in total and per store, and how each store stands. Takes `embedding_model` and `embedding_dimension`, and starts nothing. |
| `POST /api/v1/vector_stores/reindexes` | Start them. Takes `embedding_model`, `embedding_dimension` and `skip_failed_files`, which applies to each store. |
| `POST /api/v1/vector_stores/reindexes/resume` | Resume every paused one. Takes `skip_failed_files` and `retry_skipped_files`, which apply to each. |
| `GET /api/v1/vector_stores/reindexes` | List the re-indexes of every store, newest first, a page at a time. `filter=paused` lists those that wait for you. |

**Which stores.** Those the key reaches: the workspace's shared stores and its
user's private ones. Private stores of other people are not moved, and no answer
mentions them. Their owners move them with their own keys; owners and admins of
the workspace see each store's `embedding_model` in the
[list of every store](#who-reaches-a-store).

**How each store stands.** `store_counts` counts the stores, and `data` lists them
a page at a time, each with its `standing`:

| `standing` | What it means | What a start does |
| --- | --- | --- |
| `to_move` | On another model or dimension | Starts its re-index |
| `moving` | Being re-indexed to this model, paused included | Nothing: it is not started again |
| `moving_elsewhere` | Being re-indexed to another model or dimension, even if it is on this one today | Nothing: cancel that one first |
| `on_model` | Already on this model and dimension | Nothing |

A store is on the model by the model's name. One [pinned](#the-embedding-model) to what the name used
to point at counts as `on_model`, so a start does not move it.

**The budget.** The start is refused (403), and no store moves, when the stores
left to move do not fit the dollar and token limits of the budgets that apply to
the key together. As for one store, nothing is held afterwards. If the budget runs out during the move, each
store not finished pauses.

**Resuming.** One call resumes every paused re-index of the stores the key
reaches, whatever model each moves to, those going back included, and this key
pays from then on. It is
refused, and nothing resumes, when what they still have to embed does not fit the
key's budgets together (403) or the organization's balance (402). A re-index
whose model this key may not use, or that has no price where one is required,
stays paused, and the others go on. The answer counts the `resumed`, the
`refused` and those `left`, and `data` gives each store with its `refusal`. If
`left` is above zero, make the same call again: one call stops after 20 seconds or
500 resumed, one that pauses meanwhile waits for the next, and some are held up for
a reason that passes, such as `store_busy` (something else was changing the store)
or `check_unavailable` (what the key may spend could not be checked). One refused
when its store grew during the call is in `left` whatever its code, even
`budget_exceeded`: the next call gives the final answer. After a call that resumed
none, wait a moment first.

Stop when `left` is zero, when the call itself is refused, or when `left` has not
fallen from one call to the next. One that a worker pauses again during the call
counts as `left` and as `resumed`, so files that keep failing would otherwise be
tried, and may be paid for, at every call. Then list the paused ones with
`filter=paused`, read why in `error`, and act on it: for `files_failed`, resume that
store's with `skip_failed_files`, or put the files right; for a budget, raise it.

Those `refused` need what their `refusal` says put right, but `server_error` may
pass: try it a few more times. Only what is paused is resumed. A 503 for the whole
call passes too: nothing resumed.

**Calling again is safe.** It starts only the stores still `to_move`. The answer
says how many it `started`. If `store_counts.to_move` is above zero, make the same
call again: one call stops starting after 20 seconds, and a store added since it
began waits for the next. `refusals` says why for each store that could not be
started. `store_busy` and `check_unavailable` pass: wait a moment and repeat.
`server_error` may pass. Stop when `to_move` is zero, when the call itself is
refused, or when a few calls in a row have started none and give nothing but
`server_error`. A budget that no longer covers what is left refuses the next call as
a whole. A 503 for the whole call passes: nothing started.

A store that gained text since the budget was checked is checked again before it
starts, twice at most, together with what the call still has to embed for the
others. After that it starts anyway, as a single store does, and
each embedding call is checked when it is made. A resume does the same.

A store whose re-index to this model failed or was cancelled is `to_move` again, so
another call starts it again, and embeds its files again. Look at `filter=failed`
and `filter=cancelled` in the list first. A store that went back from this model is
`to_move` too: another call moves it forward again, and embeds all its files again.

**Undoing it.** Call `roll_back` for each store, as [above](#re-indexing-to-another-model):
it uses the index the store left, so it only works while that index is kept, 7 days
by default. A start for the earlier model does not. It makes a
new index for each store and embeds every file again.

**Following it.** Ask for the estimate again: the move is over when `on_model`
equals `total`. A store that stays `moving_elsewhere` has a re-index to another model
or dimension: let that one end or [cancel it](#re-indexing-to-another-model), then
start again. Following a move works to the end, even if the model's name is changed
or removed meanwhile. Each estimate, start and resume counts as one request against
the key's rate limit. List the re-indexes for the progress of each and for why
one is paused.

### Files

Attaching a file needs a store the key reaches, a file the Files API serves to
the same key, in the same workspace, and a key that also holds `files:read`,
since searching a store
hands the file's text back, and `inference:run`, since the file is embedded on
its behalf (403 without either). The same goes for `file_ids` when creating a
store. The file is recorded as `in_progress` and queued for ingestion, and
turns `completed` or `failed` once a worker has read it (see
[Ingestion](#ingestion)). The OpenAI SDKs' polling helpers for a store's files
(`vector_stores.files.create_and_poll` and `upload_and_poll`) wait for that and
return. `POST .../files/{file_id}` replaces its `attributes`; `null` clears
them. An attribute value that is `NaN` or infinite is refused (422).

Replacing a file's attributes changes Otari's record of the file, which is what
[search filters](#filters) match and what results show, so the next search uses
the new ones. The copy on each chunk in your database does not change: it is
the attributes the file had when the attempt that wrote the chunk started, and
Otari does not read it back. Replaced between two tries, or before a failed
file is resumed, they make the next attempt start over from the first chunk,
embedding and billing every chunk again. To put new attributes on the chunks of
a completed file, for something else that reads your database, remove it from
the store and attach it again.

Deleting a file through the Files API, or deleting the account that uploaded
it, removes it from every store it is attached to, as if each had been removed
by hand (see [Deleting](#deleting)). A file that expires is removed the same
way when the Files API's sweep takes it, within `files_sweep_interval_sec` (an
hour by default). Search stops returning it as soon as it expires, but it stays
attached, and its chunks stay in the vector database, until the sweep takes
it; with the sweep turned off (`0`), expired files stay attached until removed
by hand.

`chunking_strategy` is kept as asked; `auto`, or none, is recorded as static
chunks of 400 tokens with 60 tokens of overlap. That is smaller than OpenAI's
`auto` (800 tokens, 400 overlap), deliberately. Send a `static` strategy to get
OpenAI's sizes.

### Deleting

Deleting a file from a store, or the store, answers at once without reaching
your database. Otari drops its own records of the file or store in that same
request, so it is gone from every list and from search straight away, and a
file can be attached again at once. Earlier versions deleted from your
database first and answered 502 when it could not be reached; a delete no
longer fails that way. What was written to your database is deleted afterwards
by a worker, from a record the request leaves:

- for a file a worker had started on, the generations it was written under,
  and every chunk id Otari recorded for them;
- for a store that has, or may have, a collection, the names of its
  collections, a re-index's included.

A file no worker had started on, and a store that never got a collection, leave
nothing to delete.

A file attached at the very moment it is deleted from the Files API can stay
attached until the Files API's sweep takes the deleted file (within
`files_sweep_interval_sec`), which then removes it like any other. Search does
not return it meanwhile, since the file is no longer served.

The worker deletes a file's chunks by filtering on the file's id and its
recorded generations where the database can, and by the recorded chunk ids
where it cannot, and drops a store's collections. A collection or chunk already
gone counts as deleted. It never touches a generation it did not record, so a
file attached again, which writes under a new generation, keeps its new chunks.
Files removed from one store are deleted together, up to 50 in one call. Each
call has 20 seconds, plus up to 5 to close the connection.

**Every removal is deleted twice.** A write can still land after the first
delete: one an ingestion worker had already sent, or one that passed its last
check just before the removal. So once the first delete succeeds, the worker
deletes again once the longest such a write can take has passed
(`vector_store_ingestion_job_timeout_sec` plus one database call, about 31
minutes by default), and only then drops the record. A first delete that
already starts after that time is the only one.

**A delete that fails is retried.** The record is kept in the gateway's
database, so a restart loses nothing. The worker tries again after 1 minute,
then 4, 16, and every hour after that; the waits start from 1 minute again once
a delete works. A failure also holds back every other removal waiting on the
same database for as long, without trying them, so a database that is down
costs one try per wait, whatever the number of removals on it. Once it answers
again, those removals go when their wait ends, at most an hour later. A failure
of a kind Otari does not expect is retried and given up the same way. A removal
still failing a day after it was made is given up and listed with the [forgotten
stores](#forgetting-a-store-whose-database-is-gone), with `reason` saying why:

| `reason` | What happened |
| --- | --- |
| `unreachable` | Your database could not be reached or refused the delete for a day, or its key could not be decrypted. |
| `database_changed` | The store is on the deployment's database, which is no longer configured, or is configured as another one (see above), or its Pinecone key does not find the store's collection. |
| `database_not_allowed` | The store is on a workspace's PostgreSQL database and [the deployment does not allow those](#postgresql-with-pgvector). Otari did not contact it, so what the record names is still there to delete by hand. |
| `connection_removed` | The connection was gone and nothing of it was kept, as when it was deleted outside Otari. |

Every process with `vector_store_ingestion_enabled` runs these removals, up to
two at once, apart from the files it ingests, so neither holds up the other.
With it off in every process, removals wait in the gateway's database until one
is turned on. With none due, a process looks again every
`vector_store_ingestion_poll_interval_sec` (2 seconds by default), so a first
removal can wait that long. While no removal is left to do, a process that
serves the API and has an interval under 30 seconds looks less and less often,
down to every 30 seconds, and goes back to the interval once a file or store is
removed through it. Within a process, the two never work at once on databases
with the same provider and address, whichever connection they are reached
through and however the address is written. So one that does not answer keeps
one of the two waiting, 25 seconds a try as a rule, while the other goes on with
other databases' removals. One server reached under two host names counts as
two databases, and each process has its own two. All Pinecone connections share
one address, so they count as one database here.

The `otari_vector_store_removals_total` counter counts removals finished
(`outcome="deleted"`), failed tries (`retried`), tries put off for a minute
because Otari was reading too much from every database at once (`deferred`, which
never counts toward giving up) and removals given up (`given_up`). Each failed try and each removal given up also logs a warning,
once per wait rather than once per pass. A record given up names the database's
provider and address as they were when the removal was made, so it still says
where the chunks are once the connection or the workspace is gone. A workspace's
records outlive it in the operator's list (`GET /api/v1/forgotten-vector-stores`).

### Forgetting a store whose database is gone

If a workspace's own database is gone for good, deleting a store still answers
at once, and its removal is given up after a day. Forgetting does the same without the wait, and leaves a
record naming who forgot it. A workspace owner or admin can forget the store,
private or shared, from a
dashboard session or, [within its reach](#what-the-master-key-reaches), with the
master key. An API key cannot, whatever its scopes, and neither can an ordinary
member (403).

```bash
curl -X POST http://localhost:8000/api/v1/workspaces/<workspace-id>/vector-stores/<vector-store-id>/forget \
  -H "Otari-Key: <master-key>"
```

A store on the deployment's own database is not forgotten while that database
is still the one configured (409), whether or not it is reachable right now.
Forgetting would leave a tenant's chunks among other tenants' in a shared
database with nobody trying to delete them. Deleting the store works instead,
and its removal is retried for a day. What the operator does depends on what
happened to that database:

- **The same database, restored or moved.** Keep its name (or, with no name,
  its URL) and point the URL at it within the day, and the removal finishes.
- **A different database in its place, under the same name.** Otari cannot
  tell it apart from the old one, so forgetting still answers 409. Deleting
  works: the new database has no such collection, which Otari takes as already
  dropped. Any chunks left on the old database are the operator's to remove.
- **A different database under another name, or with no name and another
  URL.** The store can be forgotten, and a removal is given up after a day as
  `database_changed`. Either record names the provider and the collections, but
  not the operator's address.

Forgetting removes Otari's records of the store, its files, chunk ids and jobs,
and never contacts the database. The answer is a record that stays after the
store, the connection and the workspace are deleted. A removal given up leaves
the same kind of record, with `forgotten_by` set to `otari` and its `reason`.
One for a single file also names the file (`file_id`) and the generations its
chunks were written under (`generations`): delete the points whose `file_id` and
`ingestion_id` match from the collections named. A record of a whole store has
both null. For a store on a workspace's own database it names the connection
(`connection_id`, `provider`, and `api_base` without any query string, fragment
or user info). For one on a former deployment database, `connection_id` and
`api_base` are null and only `provider` is given: the operator knows which
database that was from the deployment's own configuration. Either way it names
every collection the store had, a re-index's included (`collection_names`), who forgot it
(`forgotten_by`) and when (`forgotten_at`), and whether the store was private
(`visibility`) and whose it was (`created_by`), so whoever runs that database can
find chunks that may still be there. A private store's record leaves its name
out (`vector_store_name` is null), and only its creator and the workspace's
owners and admins see it in the workspace's list. Of two forgets of one store
at once, the second answers 404.

Who can read the records:

| Route | Who | When |
| --- | --- | --- |
| `GET /api/v1/workspaces/{workspace_id}/vector-stores/forgotten` | Any member of the workspace: owners and admins see every record, anyone else the records of shared stores and of private stores they created, with `created_by` null | While the workspace exists |
| `GET /api/v1/forgotten-vector-stores` | The deployment's operator: the master key, or the operator's own dashboard session | Always, every record, deleted workspaces included; `workspace_id` narrows it to one |

Both are paged the way the store lists are (`limit`, `order`, `after`,
`before`), newest first by default.

There is no way to forget a single file, and no need: removing a file always
answers at once, and its removal is given up after a day if the database stays
gone.

## Ingestion

Each Otari process with `vector_store_ingestion_enabled` (the default) runs
`vector_store_ingestion_concurrency` workers (2 by default), and each worker
takes one queued file at a time. An `otari worker` process serves no API and
takes 8 files at once by default. It also carries out removals, cleans up kept
chunks and runs the background jobs every instance runs; see
[Separate ingestion workers](https://docs.otari.ai/self-hosting/deployment#separate-ingestion-workers). For each
file, a worker reads the bytes from the Files API, extracts the text (the same
extractors the Files API uses), cuts it into chunks, checks your database
answers, embeds the chunks in batches with the store's embedding model, and
writes them to your database. When the store
has no collection yet, the first batch's vectors give its dimension and the
collection is created then, once, even with several files ingesting at the same
time.

Each chunk is written under an id derived from the store, the file, the job's
current generation and the chunk's position. A generation is a random id the
job keeps from one attempt to the next, so a retried file overwrites its chunks
rather than adding copies, and a write of an earlier attempt that lands late
puts the same chunk in the same place. The job gets a new generation only when
the file would now be cut or embedded otherwise, so a generation never holds
two versions of a chunk. A file removed and attached again gets one too, which
the old one's cleanup cannot touch. A chunk's record in your database carries
the chunk's text and, as metadata, `file_id`, `ingestion_id` (the generation),
`vector_store_id`, `chunk_index`, `start_char` and `end_char` (its character
span in the extracted text) and `filename`, plus the file's `attributes` as
they were when the attempt started. An attribute whose name your database
cannot store as a key, or whose value is a list or object, is left out of the
chunk, and so is one that reuses a name from that list. Otari records the chunk
ids, never the text.

**Chunk sizes are estimated.** Otari counts tokens with an estimate rather than
a tokenizer, since a store's model may be any provider's. Against OpenAI's
cl100k tokenizer it reads 3 to 17 percent high on English and French prose and
on Python, Markdown, Russian and Chinese, 3 to 7 percent high on base64 and
JWTs, and up to 5 percent low on hex digests and on prose dense with numbers.
Minified code reads about 26 percent high, and identifiers built of several
two-letter words up to about 80 percent high. When a model refuses a chunk as
too long anyway, the chunk is cut in two near its middle until the parts fit,
at most four times (16 parts), and each part is written as its own record with
a `chunk_part` field. Only any-llm's context-length error, or a 400 or 413 that
says the input is too long, counts as that refusal: a rate limit or a timeout
is retried whatever its message says. A chunk that still does not fit fails the
file as `invalid_file`.

**The embedding calls are billed** to the API key that attached the file, as
the same requests to `POST /api/v1/embeddings` would be: one usage row per
embedding call, under the key's user, workspace and budgets. That is normally
one call per batch. A batch the model refuses as too long is sent again in
parts, each its own call, and when two files of a new store both embed a first
batch, the one that did not pin the store's model embeds its batch again if the
other pinned a different one. A call that takes longer than
`provider_request_timeout_seconds` is given up, and the file is retried. A
provider's country list (`provider_supported_countries`, or a hosted
provider's) is checked against the country of the request that attached the
file. Where no source knew that country, a list refuses the calls and the file
fails saying so.

**A failed write is first tried again with the same vectors.** A write that
fails for a reason that may pass is sent again twice, after 1 and then 4
seconds, at no new embedding cost. When one of those gets through and the file
completes, nothing was embedded twice.

**A later attempt carries on where it can.** It starts after the last batch
Otari recorded as written, so only a batch that was embedded but not recorded
is embedded, and billed, again. That holds however the earlier attempt ended: a
write that failed or went unconfirmed, the time limit, a shutdown, or a worker
that died mid-file. It starts from the first chunk instead, and bills every
batch again, when:

- the text extracted from the file, its chunking, its attributes, Otari's
  chunker or the store's model is not what it was;
- the model now takes whole a chunk of the unrecorded batch that it refused as
  too long before, or the other way round.

**A finished file** is `completed` with `usage_bytes` set to the size of its
chunks' text. A failed one is `failed`, with `last_error` in OpenAI's shape:

| `last_error.code` | When |
| --- | --- |
| `unsupported_file` | The file has no text Otari can extract (an image, a binary, an empty file). |
| `invalid_file` | The file is larger than `vector_store_ingestion_max_file_bytes`, makes more chunks than `vector_store_ingestion_max_chunks_per_file`, cannot be read, holds a piece the model refuses even cut small, or reaches a ceiling of extraction: 16 MiB of text, 1,000 pages of a PDF, or as many spreadsheet cells as one file is read for. A file cut short there fails rather than being indexed without its end, with a message naming the ceiling it reached; split it and attach the parts. |
| `server_error` | Anything else: a budget or the provider refused the embedding call, the key that attached the file is gone, revoked or expired, lost one of the scopes attaching needs, or was given to another user since it attached the file (checked before the file is read, before each embedding call and before the file completes), the model refuses the store's `embedding_dimension`, its vectors are wider than your database holds, the model's vectors do not match the store's dimension, your database refused the connection's key or settings, the store's database is not configured, has changed since the store was created (a deployment database pointed elsewhere), or its key cannot be read, or your database kept failing. The message says which, in fixed words: a budget's or a provider's own refusal text goes to the gateway's log, not to the file, since anyone who can read the store can read the file's message. |

**Some failures keep what was paid for.** When a budget or a balance refuses
the embedding calls, a failure that may pass outlasts its retries, your database refuses the connection's
key or settings, or the store's database is not configured, has changed since
the store was created, or its key cannot be read, the chunks already written
stay in your database and Otari keeps its place. The file shows `failed`, with
`usage_bytes` counting the chunks kept, and its message ends "The chunks
already embedded are kept for 7 days: attach the file again to carry on." (the
number of days being `vector_store_ingestion_kept_chunks_days`). Attaching the
same file to the same store again, with no `chunking_strategy` or `attributes`
in the request, puts it back to `in_progress` and carries on after those
chunks; one with either is refused (409), as for any file already attached.

A file that failed this way before its first batch was recorded shows
`usage_bytes` of 0, and its message ends "Attach the file again to try once
more." Attaching it again starts from the first chunk.

A resume carries on only when the text, how it is cut (the chunking settings
and Otari's chunker), the file's attributes and the store's model are all as
they were; otherwise it starts from the first chunk under a new generation,
embedding and billing every chunk again. Otari tries to delete the earlier
chunks when that attempt completes, or fails in a way that keeps nothing; when
it fails in a way that keeps its chunks, both sets wait for the deletion
described next.

If nobody resumes the file within `vector_store_ingestion_kept_chunks_days` (7
by default), a worker deletes the kept chunks. From the moment it starts, the
file can no longer resume: its `usage_bytes` is 0, its message says the chunks
are being deleted, then that they were, and it must be removed and attached
again. Only a process with `vector_store_ingestion_enabled` does this, so with
ingestion off in every process kept chunks stay. Such a process looks for kept
chunks that are due about once a minute, apart from the files it ingests, and
deletes those of one file after another. A deletion that fails is tried again a
day later. If the database itself failed, by not answering or refusing the key,
its other files are left for 10 minutes. Databases share this one cleanup, so
each one that does not answer delays the others' by up to about a minute every
10 minutes. Removing the file deletes them as described under
[Deleting](#deleting).

After every other failure Otari tries to delete what was written, and attaching
the file again answers 409: the key is gone, revoked, expired, short of a scope
or now another user's, a country list or the provider refused the call, the
model refuses the store's dimension or no longer resolves, the collection is
missing or does not match, or the file itself was refused.

**A cleanup that cannot finish is not taken as done.** Each delete a worker
makes to clean up has the same deadline as removing a file (60 seconds), and
dropping the collection of a store deleted meanwhile has 20 seconds, each plus
up to 5 seconds to close the connection to your database. One that takes
longer, fails, or finds the collection missing while the store still exists
leaves the chunk ids recorded in Otari, so removing the file later still finds
them.

**Only a published generation is live.** When a file completes, Otari records
the generation that wrote it as the attachment's published one, then tries once
to delete the chunks of every other generation it has on record for the file.
The file is completed whether or not that works: chunks it could not delete
stay in your database, and on record, until the file is removed. Kept chunks, a
superseded attempt's chunks and a write that lands late all look like any other
chunk in your database until then, and a late write can land after that delete.
[Search](#search) therefore counts a hit only when its
`ingestion_id` is the published generation of a completed file in the store.
Anything else that reads your collections must do the same.

A failure that may pass (your database unreachable, the provider rate limiting
or down, an attempt running past `vector_store_ingestion_job_timeout_sec`) is
retried, after the batches already written. It waits 15 seconds and then four
times longer each time, up to 15 minutes, and the file fails after
`vector_store_ingestion_max_attempts` tries. A write to your database that is
under way when the time limit or a shutdown stops the attempt gets up to 2 more
seconds to land and be recorded, so its batch is not embedded again. One that
takes longer is stopped, and the next attempt embeds and writes that batch
again. Text extraction runs on a small pool of threads, as many as
`vector_store_ingestion_concurrency`, which the time limit cannot stop: an
attempt stopped during it ends, but its thread runs on and holds its place in
the pool until the extraction finishes. A retry of the same file in the same
process waits for that thread, within its own time limit, before extracting
again. A worker stopped at shutdown tries to hand its file back within those
few seconds, without using up a try; if the hand-back fails, the file waits for
its lease as below, and the try counts. One that dies mid-file holds it for
`vector_store_ingestion_lease_sec`, after which another worker takes it over.
The takeover carries on after the last batch the dead worker recorded, and
nothing that worker sends later can change or remove what the takeover
publishes. A worker reports on its file every third of that time, stamped with
its own clock, so the clocks of every process sharing the database must agree
to well within the other two thirds (NTP does this). Among the files of
workspaces below their cap (one file at a time by default, see
[Limits](#limits)), workers take the one that became ready first, so a file
taken over is not left behind queued ones.

A file removed from its store, or a store deleted or forgotten, while its file
is being ingested stops the work before its next write. What that attachment's
job wrote is deleted by the removal (see [Deleting](#deleting)), whose second
delete also catches a write that lands late, and by the ingestion worker, best
effort, when it next finds the attachment gone. A collection it created for a
store that was deleted is dropped. A forgotten store's chunks and collection
are left as they are, since forgetting touches nothing in the database: the
record of it names the collection, one a worker had only just created included.
The worker can be turned off with
`vector_store_ingestion_enabled`, and files attached meanwhile wait in the
queue. The other settings are on the [Configuration](https://docs.otari.ai/self-hosting/configuration) page,
and the steps for upgrading to this version, or downgrading from it, on the
[Deployment](https://docs.otari.ai/self-hosting/deployment#upgrading-to-vector-store-ingestion-and-private-stores) page.

### Limits

**Workspaces below their cap go first.** A workspace with
`vector_store_ingestion_max_running_per_workspace` files being ingested
(default 1), counted across every process sharing the database, is passed over
while a workspace below its cap has a file waiting: a free worker takes that
one's oldest file first. When every waiting workspace is at its cap, a free
worker takes the oldest waiting file, whichever workspace it is in, so a
deployment with one workspace still uses every worker. A file whose worker died
stops counting once its lease runs out. Set it to 0 to drop the preference
entirely and take files purely by age.

So the cap bounds a workspace's share only while a workspace below its cap is
waiting. A workspace that attaches thousands of files while the workers are
idle can hold every one of them; a workspace that queues a file afterwards
waits only until one of those files is done and a worker comes free, not for
the whole backlog. The cap counts files being ingested, not the workers there
are, so with more processes or more workers a busy workspace still yields all
but its cap to workspaces below theirs whenever they have files waiting.

What the cap does not do: it is not round-robin. Among the workspaces below
their cap, the one with the oldest waiting file goes first, and a workspace
gets no more than one worker back at a time as files finish. On PostgreSQL,
workers that claim at the very same moment do not see each other's claims, so N
of them can each take a workspace's last place under its cap and go over it by
up to N - 1 until those files are done. On SQLite claims take turns, and the
order is exact.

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
(403 otherwise): results carry the files' text, and the query is embedded. A
key searches the stores it [reaches](#who-reaches-a-store): the ones shared
with its workspace, and its user's private ones. Any other store answers 404,
exactly as one that does not exist. In a store it reaches, search reads every
file attached, including files another user attached. **The query's embedding
is billed** to the key as the same request to `POST /api/v1/embeddings` would
be, with the model the store is [pinned to](#the-embedding-model), and at the
`embedding_dimension` the store was created with where one was asked for: the
key's rate limit, budgets, model allowlist and the provider's country list apply, a refusal
there is the search's answer with the same status, and one usage row is written
under the `/v1/embeddings` label. A search refused for what it asks or for
the key's scopes does not count against the rate limit: the 422s, the 403s, and
the 400s for the query, `rewrite_query`, `ranking_options` and the filter.
Any other counts once, before the store is read, so one that finds nothing to
search, names an unknown store, or asks `search_mode: hybrid` of a database
without hybrid search (a 400 found only once the database is opened) counts too. The budget is checked before your database is
contacted. A search refused before the query is embedded
costs nothing: the 400s and 403s on this page, an unknown store, a database
that is no longer configured, a missing collection found before the query is
embedded, a store with no completed file, and a filter that matches no file
(except in a [very large store](#which-chunks-count), where that is found out
only after the query is embedded and billed).
Once the query is embedded it is billed, whatever the database answers next, a 400 included: a database that
reported hybrid search and then refuses it during a search with `search_mode:
hybrid` answers 400 after the embedding.

**Results are one per chunk**, best first, so a file with several matching
chunks appears several times, each with one text part in `content`. `score` is
between 0 and 1, higher is better. `attributes` are the file's as Otari records
them now, and `filename` is the file's name when it was ingested. `has_more` is
always false and `next_page` null: there is no paging. The chunk text comes from
your database and is passed to the caller; Otari does not keep or log it, or
the query.

### Hybrid or vector search

Where your database can run hybrid search (Qdrant 1.20 or later, PostgreSQL, Pinecone), Otari runs it:
vector and keyword search fused by your database. Otherwise it runs vector
search. The page says which in `search_mode` (`hybrid` or `vector`, or `null`
when the store had nothing to search), an Otari addition. A request can choose
with `search_mode` in the body:

| `search_mode` | What runs |
| --- | --- |
| `auto` (default) | Hybrid where the database supports it and no positive `score_threshold` is set; vector otherwise. If the collection's keyword index cannot serve, or the database refuses hybrid search during the search, it falls back to vector search. |
| `hybrid` | Hybrid, or 400 where the database cannot run it; 409 when the collection's keyword index cannot serve. |
| `vector` | Vector search only. |

A hybrid score is a rank fusion's, small and not a similarity, which is why
a positive `ranking_options.score_threshold` turns `auto` into vector search
and is refused (400) with `hybrid`. A vector score is your database's similarity.

### Filters

`filters` take OpenAI's shape and pick files by their attributes as Otari
records them now, before your database is searched. Change a file's attributes
and the next search filters on the new ones; what a result shows in
`attributes` is always what the filter matched. A filter only narrows the files
a search would read without it.

| Operator | Supported |
| --- | --- |
| `eq` | Yes: a string, a number or a boolean. |
| `in` | Yes: a list of up to 100 strings and numbers. |
| `and`, `or` | Yes: up to 7 of them one inside another, and 64 comparisons in all. |
| `ne`, `gt`, `gte`, `lt`, `lte`, `nin` | No: 400, naming the operator. |

Values are compared by type: the string `"1"`, the number `1` and `true` are
three different values, and strings match exactly, case included. Numbers match
by what they are worth, so `1` matches `1.0`. A number of 2^53 or more
(9,007,199,254,740,992), either side of zero, is refused (400), and one stored
on a file matches nothing: send a large id as a string. A number nearer to 0
than 1e-50, other than 0, is refused too (400): SQLite reads some of them as
the number next to them, so two different values would match. A number too
small for a 64-bit float, such as `1e-324`, is read as 0 and matches 0. A
filter string longer than 512 characters is refused (400), since no attribute
holds one; OpenAI documents no such limit on a filter. A file without the attribute
matches no comparison on it, under `eq` and `in` alike: inside `or` it can still
match another comparison, inside `and` it cannot match. A filter that matches no
file answers an empty page, and the query is neither embedded nor billed, except
in a [very large store](#which-chunks-count), where the query is embedded and
billed before Otari finds that no file matches.

### What is refused

| Request | Answer |
| --- | --- |
| `query` as an empty list or a list of more than one string | 400. A list of one is searched as that string. |
| `query` longer than 8000 characters | 400. About 2,000 tokens of English, inside what OpenAI's embedding models take; a model with a smaller limit can still refuse a shorter query. |
| `rewrite_query: true` | 400. Otari does not rewrite queries. |
| `max_num_results` outside 1 to 50, `score_threshold` outside 0 to 1 | 422, as OpenAI's bounds. |
| `query` holding a NUL character or half of a surrogate pair | 422. |
| Any other field, in the body, in `ranking_options` or in a filter | 422. OpenAI's search takes none either; `hybrid_search` weights belong to its `file_search` tool. |

`ranking_options.ranker` takes OpenAI's values (`auto`, `none`,
`default-2024-11-15`) and each means the same: Otari does not re-rank, so
results keep your database's order.

### Which chunks count

Only chunks of a file's published generation are returned (see
[Ingestion](#ingestion)), and only while the file is `completed`, is not being
removed from the store, and is still served by the Files API: a file deleted or
expired there is not searched, even while its chunks remain in your database.
Chunks of a failed file, of a file still being ingested, of an earlier or
late attempt, and anything in the collection Otari did not write are skipped.

Otari asks your database for the live generations of the files the filter
matches, then checks each hit against its own records again, since a file can be
removed or changed, or a store turned private, while the query is being
embedded. A store turned private, or a file removed, after that last check
does not change the answer of a search that passed it: the search answers as
it stood then. It first makes sure the collection indexes `ingestion_id`, which a
Qdrant collection in strict mode needs before it filters on it. Search creates no
index for your attributes.

**A search of more than 1,000 files is looser.** That many live files, after the
filter, are too many to name in one request, so your database is asked without
naming them and only the second check applies. The same goes for a store with
10,000 completed files or more, filter or not, and for one whose files take
Otari more than a second to read: it reads its records of a store's files, 500
at a time, to find the ones that match, and stops at either. A second is about
ten times what 10,000 files of ordinary attributes take, so only a very large
store, or one whose files carry attributes near their size limits, answers this
way. A filter no file matches is then found out only after the query is embedded
and billed. To still return `max_num_results` when some chunks are skipped, Otari
asks your database for twice as many, then eight times as many, then 200,
stopping as soon as it has enough or the database has no more. Results ranked
below the first 200 are not reached, so such a search can return fewer than
asked when many skipped chunks rank above the good ones. The page then says
`incomplete: true`, an Otari addition: more chunks may match than it returned.
Those it returned are still the best-ranked ones. In a store of fewer than
10,000 files that Otari reads within its second, a narrower filter that matches
1,000 files or fewer avoids this.

`incomplete` is also true when a file the filter still selects was ingested
again while the search ran: its old chunks are dropped and its new ones were not
looked for. Searching again finds them. A file whose new attributes no longer
match has nothing to add, so it does not make the page incomplete. A search
past the limits above, which does not name the matching files to your database,
cannot tell such a file from chunks an earlier ingestion left behind, so there
`incomplete` does not cover a file ingested again while the search ran.

`incomplete` is true as well when checking the hits against Otari's records has
taken a second in all before `max_num_results` were found and your database
could have had more: Otari asks it for no more and returns what it has checked.
A round in which your database returned fewer chunks than asked is complete
however long the check took.

### Empty stores and errors

A store with no completed file the Files API still serves, whose collection
Otari has not created yet, or none of whose files the filter matches, answers an
empty page without embedding the query. In a [very large store](#which-chunks-count)
a filter that matches no file, or a store none of whose files the Files API
still serves, is found out only after the query is embedded and billed: the
bounded walk of the store's files can stop before it finds that out.
Errors answer without your database's own text. The query's embedding is billed
even when the search then fails, and the usage row carries the `Otari-Request-ID` the error
response does:

| Answer | Status | Billed |
| --- | --- | --- |
| An option, filter or query Otari refuses (see above) | 400 | No |
| The key lacks `files:read` or `inference:run` | 403 | No |
| The key reaches no such store | 404 | No |
| The search needs a workspace's PostgreSQL database and the deployment does not allow those | 403 | No |
| The store is being deleted | 409 | No |
| The model the store is pinned to no longer resolves on the deployment | 409 | No |
| The key is over its rate limit | 429 | No |
| The embeddings call is refused (budget, model allowlist, country) | As `POST /api/v1/embeddings` answers | No |
| The deployment's vector database is no longer configured or is another one now, or the database's key cannot be decrypted | 502 | No |
| Your database is unreachable, refused the key, or no longer has the collection, found out before the query is embedded | 502 | No |
| The embedding model answered with no vector | 502 | Yes |
| The query's vector has another dimension than the store's, or the collection has another dimension or distance | 409 | Yes |
| Your database is unreachable, rate limited, lost the collection, or failed during the search | 502 | Yes |
| The database part of the search ran past `vector_store_search_timeout_sec` (30 seconds by default) | 504 | Only once the query is embedded |
| The store was deleted or turned private, or its deletion started, while the query was being embedded | 404 or 409 | Yes |

The deadline covers every call the search makes to your database together,
not each call. Time Otari spends on its own records is not counted.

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
by the ids it lists, looked up in one query among the stores the calling key
[reaches](#who-reaches-a-store):

| The listed ids are | What happens |
| --- | --- |
| all stores the key reaches | Otari runs the tool, as for `otari_file_search` |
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

**Checked before the model runs.** Every store must be one the calling key
[reaches](#who-reaches-a-store): an unknown id, another workspace's store and
another member's private store all answer 404, and the model is never called.
A store the key reaches whose deletion has started answers 409, as search does;
that is checked only once every id is known to be reached, so it never tells of
a store the key cannot reach. The key needs `vector-stores:read`, `files:read`
(the tool hands the model the files' text) and `inference:run`, or the request
answers 403; for `otari_file_search` that is checked before any budget is held.
A master key cannot use the tool, since a store belongs to a key's workspace.
With the Files API off (`files_api_enabled: false`) the tool answers 404, as
every vector store route does.

**What the model reads.** Each call searches every declared store with the
model's query and merges their hits by rank, taking one from each store in turn. A passage
found in two stores (one file attached to both, chunked the same way) is read once,
as the first store in turn found it, and counts once toward `max_num_results`. The model
reads passages labeled with citation markers under a notice that the text is
untrusted data, and is asked to cite them (see **Citations** below). Each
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

**Files still being indexed.** Only the chunks [search counts](#which-chunks-count)
are read: files still `in_progress`, and files that `failed`, are skipped. The
model reads a note above the passages saying how many such files the searched
stores hold, as counts without names, so it can say its answer may be
incomplete. The count covers every such file in the stores that answered,
whatever the declared filter, and is left out when the call's deadline passes
before it is taken. The client is not told on the `file_search_call` item: read
the store's `file_counts`. Wait until a file's status is `completed` before
asking about it.

When some stores fail and others answer, the model reads the passages that were
found, after a note saying how many stores could not be searched and why. One
call may take `file_search_call_timeout` seconds over all its stores (60 by
default); stores it has not reached by then count as failed with `timeout`.
Work already under way when the deadline passes finishes first, so a call can
run past it by the longest of these waits, plus up to 5 seconds to close the
store's database connection and the time to record the embedding's charge:

- an embedding already sent, which `provider_request_timeout_seconds` bounds.
  It is charged when the provider answers; one the provider fails or that times
  out takes the usual error path, with a failed usage row and its hold given
  back.
- readying the store's database before the embedding is sent, which
  `vector_store_search_timeout_sec` bounds. Nothing is then sent or charged,
  and the hold is given back.

These waits are not a hard bound. Holding budget before the embedding is sent
and recording its charge after the provider answers are writes to Otari's own
database, with no timeout of their own; they normally take milliseconds.

A store whose deletion starts after the request was admitted, or whose embedding
model no longer resolves, fails too. Only when every store fails (an unreachable database, a refused embedding, the
deadline) does the model get a short tool error such as
`[tool error] file search failed (<reason>)`. Either way the request goes on.

**What the client receives.** One `file_search_call` output item per call,
with `queries` and a `status`: `completed` when every store was searched,
`incomplete` when some stores failed and others answered, or a store
[may hold more matches](#which-chunks-count) than it returned, so passages may be
missing, and `failed` when no store was searched: every store
failed, or the call was refused. Its `results` (each
hit's `file_id`, `filename`, `score`, `text` and `attributes`) are filled only
when `include` lists `file_search_call.results`; that value is never sent to the
provider. When a guardrail on `tool_results` withholds a call's passages from the model,
the item is `failed` and carries no `results`, so the client never gets what the
model was kept from. A stream announces each call with `response.output_item.added` (the item
`in_progress`, without results),
`response.file_search_call.in_progress`, `response.file_search_call.searching`,
`response.file_search_call.completed` (only when the status is `completed`) and
`response.output_item.done` (the finished item, whatever its status), once the
search has run.

**Citations.** Each passage the model reads is labeled with a marker such as
`【3f2a†3】`: a tag drawn fresh for each request, then the passage's number. The
model is asked to copy a passage's marker right after a claim it took from that
passage. Otari takes every marker of this shape out of the answer's text, with
one space or tab before it when punctuation, a space or the end of the text
follows (so a marker between two words leaves them apart), and for each one that carries this request's tag and
names a passage the model was shown, puts a `file_citation` annotation
(`file_id`, `filename`, `index`) on the `output_text` where the marker stood, as
OpenAI's file search does: `index` is where the citation goes in the text the
client receives, counted in characters (Unicode code points). Two markers of one
file side by side give one annotation. A marker with another tag, such as one
copied from an earlier answer, or with a number no passage had, is removed
without an annotation. A marker the model writes malformed, such as one
missing its closing bracket or with capital letters in its tag, stays in the text
as written. The shape was chosen so that ordinary text, code,
Markdown, CJK punctuation and web search's own `[1]` markers never match it, and
they stay as written. A passage a guardrail withheld from the model is never
cited. So only the files the answer cites are annotated, and a model that writes
no markers gets none. Annotations the provider added are kept, their positions
moved to match the text. A stream holds back the end of a text delta that could
still become a marker, or a whole marker whose space depends on what follows it
(at most 14 characters, the space included), until the next delta settles it,
so no marker reaches the client, and sends each citation as
`response.output_text.annotation.added` after the delta it lands in. Those
events go out in the order they are made, so a provider's annotation that comes
late can follow a citation placed after it; the finished part, item and response
list every annotation in position order, the same text and annotations, in the
same order, as an answer that is not streamed. An annotation the provider gives
only in a finished snapshot is kept there, its positions moved to match.
Text still held when a content part, the stream, or the request ends or fails is
sent before that end.

**Billing.** A call embeds the query at most once per embedding model and
requested dimensions among the stores it searches (a call whose stores are all
empty embeds nothing, except that a very large store can be found empty only
after its query is embedded: see [Empty stores and errors](#empty-stores-and-errors)), so stores that share both share one embedding; stores of one model at different dimensions each get their own. Each embedding is
billed as the request's own `POST /api/v1/embeddings` call would be: to the
request's end user when a service key names one in `user`, otherwise to the
calling key, under the same budgets, model allowlist and country rules. The
request counted once against the rate limit and a budget's `request_limit` when
it arrived, and its embeddings are not counted again on either: the budget pays
the cost of each one, and `file_search_max_calls` bounds how many calls make them. Each embedding writes one usage row in the request's group, labeled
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
