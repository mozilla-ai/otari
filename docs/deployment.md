# Deployment

Otari publishes `mzdotai/otari` on Docker Hub. For local setup, use the
[Self-hosted quickstart](self-hosted-quickstart.md); this page covers production.

## Production checklist

- Use PostgreSQL and back it up. The default SQLite database is for evaluation
  and single-node local use.
- Keep a strong master key in a secret store.
- Set and back up `OTARI_SECRET_KEY`, which encrypts stored provider credentials.
  Only a SQLite deployment generates one for itself, in a file beside the
  database (see
  [Runtime provider management](configuration.md#runtime-provider-management)).
- Set `OTARI_PROVIDER_ACCOUNT_PEPPER` to its own random value. Without it,
  provider copies of attached files are off (see
  [Provider copies](configuration.md#provider-copies)).
- Configure explicit pricing, or turn on default pricing deliberately.
- Terminate TLS in front of the gateway.
- Restrict database and management access.
- Monitor `/api/v1/health/readiness` and, with `enable_metrics` (see
  [Common settings](configuration.md#common-settings)), `/metrics`.
- Pin an image version, [verify it](#verify-the-image), and test migrations
  before upgrading.

### Behind a reverse proxy

Set `forwarded_allow_ips` (`OTARI_FORWARDED_ALLOW_IPS`) to the proxy's
addresses or networks, comma-separated, so Otari reads the client address from
`X-Forwarded-For`.

Without it, every request seems to come from the proxy. The dashboard sign-in
limit and the public-catalog limit count failures per client address, so ten
wrong passwords from one visitor lock everyone out of the dashboard for a
minute. A [country file](#the-country-file) also looks up the client address.

Use `*` only where the proxy is the only path to the container:
any peer in the list can set its own client address. When the setting is unset,
uvicorn's `FORWARDED_ALLOW_IPS` applies, and without that only `127.0.0.1` is
trusted.

### Watch the connection pool

On PostgreSQL, requests share a fixed pool of database connections, and when
it runs out every request fails at once. Alert when checked-out connections
stay close to capacity. These `/metrics` series carry a `pool` label (`request`
for request traffic, `log` for the usage-log writer):

| Metric | Meaning |
| --- | --- |
| `gateway_db_pool_connections_checked_out` | Connections in use right now |
| `gateway_db_pool_connections_idle` | Connections available to hand out |
| `gateway_db_pool_overflow_connections` | Connections open beyond the pool's base size |
| `gateway_db_pool_capacity` | Most connections the pool hands out at once: `db_pool_size` plus `db_max_overflow` for `request`, `db_log_pool_size` for `log` (no overflow) |

SQLite has no pool, so these series do not appear there. The pool settings are
in [Database connections](configuration.md#database-connections).

### Watch providers and refusals

`/metrics` reports each upstream attempt by provider instance and model, so a
dashboard can follow one provider's errors, latency and spend:

| Metric | Labels | Meaning |
| --- | --- | --- |
| `gateway_upstream_attempts_total` | `provider`, `model`, `outcome` (`success` or `error`), `status_code`, `fallback` | One per attempt on the completion, embedding, image, audio, moderation and rerank routes, including a routing policy's failed candidates. `status_code` is `200` for a success, the HTTP status of a failure (a timeout is `504`, an unclassified connection failure `502`), or `none` for a failure with no status, such as a stream that ended without reporting usage. `fallback` is `true` for any candidate after the first |
| `gateway_attempt_duration_seconds` | `provider`, `model`, `outcome` | From the start of the request to the end of the attempt, for the first candidate only |
| `gateway_time_to_first_token_seconds` | `provider`, `model` | From the start of the request to a streamed attempt's first chunk, for the first candidate only |
| `gateway_output_tokens_per_second` | `provider`, `model` | A successful attempt's output tokens over its whole duration, time to first token included, for the first candidate only and for responses of 20 output tokens or more |
| `gateway_tokens_total` | `provider`, `model`, `type` | Input and output tokens |
| `gateway_request_cost_dollars` | `provider`, `model` | Each request's cost in USD |
| `gateway_abandoned_attempts_total` | `provider`, `model`, `reason`, `position` | Attempts given up before their first chunk |
| `gateway_refusals_total` | `code`, `budget_scope` | Responses refused with an [`Otari-Error-Code`](api-reference.md#error-codes), by code and, for `budget_exceeded`, the refusing scope (`user`, `api_token`, ...; empty otherwise) |

`model` is the model name sent to the provider. Each distinct `provider:model`
a caller names adds a series, so where callers are not trusted to pick, restrict
keys to the models they may use.

### Verify the image

Each published image carries a signed build provenance attestation tying it to
the `mozilla-ai/otari` repository and the workflow that built it. Check it
before you deploy a tag:

```sh
gh attestation verify oci://docker.io/mzdotai/otari:<tag> --repo mozilla-ai/otari
```

The command fails for an image this repository's workflow did not build, such
as one pushed to Docker Hub with stolen credentials.

## Docker Compose

The repository's Compose stack runs Otari and PostgreSQL. The
[Self-hosted quickstart](self-hosted-quickstart.md) covers its first start and
the `.env` secrets it needs.

To test source changes, add `docker-compose.build.yml`:

```bash
docker compose -f docker-compose.yml -f docker-compose.build.yml up --build
```

## Optional services

Compose profiles start the bundled service backends:

```bash
docker compose --profile code-exec up -d
docker compose --profile web-search up -d
docker compose --profile object-storage up -d
```

- `object-storage` runs an S3-compatible store for uploaded files; see
  [Object storage with Docker Compose](files.md#object-storage-with-docker-compose).
- Web search needs no container when a search tool names a licensed API, such
  as `tavily` or `brave`, with its key; see [Search tools](configuration.md#search-tools).

A request that needs a backend you have not configured fails; ordinary
inference is unaffected. See [Built-in tools](tools.md) and
[Guardrails](guardrails-reference.md).

## Upgrading from hosted or hybrid mode

From hosted mode:

- Set `OTARI_PROVIDER_ACCOUNT_PEPPER` to keep provider copies of attached files
  on. Without it, startup turns them off and logs a warning.
- `web_search_workspace_default` and `code_execution_workspace_default` default
  to `true`. Set them to `false` to keep web access and code execution off for
  workspaces with no policy of their own.

From hybrid mode, the gateway now serves from its own database. Leftover
`OTARI_MODE`, `OTARI_AI_TOKEN` and `OTARI_DATA_PLANE_URL` are ignored; declare
providers and create keys and budgets as for a new deployment.

## Upgrading to vector store ingestion and private stores

Stop every instance of the older version before the first new one starts,
rather than replacing them one by one. The new version changes the database as
it starts, and an older instance still running then fails every request that
attaches a file to a vector store. It also knows nothing of private stores: it
serves every one of them, files included, to every key of the workspace that
holds the vector store scopes, which can then read, change and delete it. A
store it creates records no creator, so once it stops no key reaches that store
and only a workspace owner or admin can delete it.

What changes on upgrade:

- **Existing stores stay shared** with their workspace (`visibility` is
  `"workspace"`), and so do the records of forgotten stores. They have no
  recorded creator, so nobody can make them private.
- **New stores are private** to the user whose key creates them. An application
  that creates a store with one user's key and reads it with another's now gets
  404 on the read: send `visibility: "workspace"` when creating the store. See
  [Who reaches a store](vector-stores.md#who-reaches-a-store).

Files attached before the upgrade were never ingested, and Otari did not record
which API key to bill for them, so the upgrade marks them failed with a message
saying so: remove each from its store and attach it again. See
[Ingestion](vector-stores.md#ingestion) for how files are ingested from then on.

### Downgrading below private vector stores

Downgrading the gateway's database below the revision that added private vector
stores (`e6c8a0b2d4f7`) is refused, before anything changes, while any store, or the
record of any forgotten store, is private: the earlier version would show it to
its whole workspace, and upgrading again could not tell which had been private.

A store's creator can share it. A workspace owner or admin
can delete any store with
`DELETE /api/v1/workspaces/{workspace_id}/vector-stores/{vector_store_id}`,
which is the only way out for one with no creator. Records of forgotten stores
cannot be deleted. To accept sharing everything that is left:

```sql
UPDATE vector_stores SET visibility = 'workspace' WHERE visibility = 'private';
UPDATE forgotten_vector_stores SET visibility = 'workspace' WHERE visibility = 'private';
```

### Downgrading below vector store ingestion

Downgrading the gateway's database below the revision that added the ingestion
worker (`c5e7a9b1d3f2`) is refused, before anything changes, while any vector
store holds a file: the earlier schema cannot record what ingestion wrote for
it. Remove the files from their stores, or delete the stores, first. It is
refused as well while a store's deletion is unfinished, since the earlier
schema would bring the store back: repeat the delete until it succeeds.

It is refused too while `vector_store_leftovers` holds a record, which removing
a file a worker had started on, or a store one had written to, leaves until the
ingestion workers have deleted what it names (see
[Deleting](vector-stores.md#deleting)). Wait for the table to empty, with
`vector_store_ingestion_enabled` on in at least one process, or empty it by
hand:

```sql
DELETE FROM vector_store_leftovers;
```

That gives up the only list of chunks and collections still waiting to be
deleted from a vector database. Anything that was there stays with nothing in
Otari pointing at it, so check the collections the records name first, or keep
a copy of the table.

### Upgrading to retried vector store removals

Rolling upgrades stay supported. While instances of both versions run, a
connection moved or deleted through an older instance does not keep its old
address, so the removals waiting on it are given up and listed with the
forgotten stores rather than carried out. Avoid moving or deleting vector
database connections until the rollout is complete.

Before this version a delete that could not reach the vector database answered
502 and left the store or file marked as being deleted. Such a store or file
still answers 409 to a change of visibility and to attaching the file again,
until its delete is made once more, which now answers at once and leaves the
rest to the workers. Find any left after the upgrade with:

```sql
SELECT workspace_id, id FROM vector_stores WHERE removing_at IS NOT NULL;
SELECT vector_store_id, file_id FROM vector_store_files WHERE removing_at IS NOT NULL;
```

and repeat `DELETE /api/v1/vector_stores/{id}` or
`DELETE /api/v1/vector_stores/{id}/files/{file_id}` for each, or the managers'
`DELETE /api/v1/workspaces/{workspace_id}/vector-stores/{id}` for a store no key
reaches.

A deleted vector database connection's address and encrypted key are kept, in
`vector_store_removal_databases`, while removals of its deleted stores' data
still wait, then erased. A removal ends once its second delete runs after the
window for late writes (`vector_store_ingestion_job_timeout_sec` plus about a
minute), or once it still fails 24 hours after it was made; a worker running late adds to
either. Nothing reads them but the removal
workers, and it is a worker that erases them, so with
`vector_store_ingestion_enabled` off in every process they stay until one runs.

The earlier version did not record which address a removal was made for. A
removal record left before the upgrade is carried out at its connection's
current address, unless that connection may have been moved or given a new key
since: it has been moved or re-keyed at some point (`revision` above 0), it
changed after the removal, and its last connection test is not one from before
the removal (a move or a new key clears it). Such a record may name a database
the connection no longer reaches, so the upgrade lists it with the forgotten
stores, reason `database_changed`, with no address, instead of carrying it out.
The rule can list a removal whose connection did not move after all, such as
one moved earlier and only tested since; nothing records more than that.
Find which database holds its collections, then delete by hand what it names: a
record without `file_id` names whole collections, which you drop; a record with
`file_id` names one file's chunks, so delete only the points whose `file_id` and
`ingestion_id` match the record's file and generations, and keep the
collections, which hold other files.

### Downgrading below retried vector store removals

Downgrading below `f2b6d8a4c0e1`, the revision that retries removals in the
background, is refused before anything changes while `vector_store_leftovers`
holds a removal still waiting, since the earlier version never carries one out.
Let the ingestion workers empty it (at least one process with
`vector_store_ingestion_enabled`), which takes the window for late writes after
the last delete while the database answers: `vector_store_ingestion_job_timeout_sec`
plus about a minute, so about half an hour with the default timeout.

It is refused as well while `forgotten_vector_stores` holds a record of one
file's chunks given up (`file_id` set): the earlier schema would read it as a
whole store left behind. Stop every gateway process first, so no worker gives
up another removal while you work. Then, for each such record, delete its
chunks from the vector database (the points whose `file_id` and
`ingestion_id` match the record, in the collections it names), and delete that
record alone once they are gone:

```sql
SELECT id, workspace_id, collection_names, file_id, generations
FROM forgotten_vector_stores WHERE file_id IS NOT NULL;
DELETE FROM forgotten_vector_stores WHERE id = '<record id>';
```

## Upgrading to the file search tool

As for any release, stop every instance of the older version before the first
new one starts: an older instance does not know the file search tool's usage
rows or its `otari_fs_` items, so it would count those rows in a request's
status and send those items, replayed in `input`, to the provider. After a
rollback to an older version, a client should drop `otari_fs_` items from the
history it replays.

## Upgrading to ingestion that carries on after an interruption

Stop every instance of the older version before the first new one starts, as
for any release. Once each has exited cleanly, handing back the file it was on,
nothing below applies. An instance that is killed, runs out of memory or loses
its host hands nothing back, and its vector database may still carry out a
request it had sent. Waiting for `vector_store_ingestion_lease_sec` to pass
does not rule that out. After such a stop, or if you replace instances one by
one, use the query below to find the files to attach again.

An older instance assumes that a file interrupted in the middle of a write
starts over, and the new version carries it on, so a file that passes from one
version to the other in the middle of a write can end in one of these states. A
rollback to the older version passes files the other way, with the same risk
even after a clean stop. If you do replace instances one by one, finish
quickly.

- **Passages found twice.** An older instance picks up a file whose last write
  by a new one is still on its way, and the embedding model now takes whole a
  chunk it refused as too long before, or the other way round. Up to one
  write's chunks (`vector_store_ingestion_embedding_batch`, 64 by default) are
  then published both whole and in parts.
- **Passages missing from a file marked completed.** An older instance deletes
  the chunks of an unfinished batch, and is killed or stalls for longer than
  `vector_store_ingestion_lease_sec` before the delete is carried out. A new
  one takes the file over and writes them, and the delete lands after. This too
  is at most one batch.
- **Chunks left behind.** An older instance picks up a file a new one left with
  a write on its way, fails it for good and forgets the chunks it had recorded,
  then the write lands. No search returns those chunks. Removing the file
  deletes them, except on a database that cannot delete by filter.

Otari does not record which files this happened to. Among completed files, it
can only be one of these:

```sql
SELECT vector_store_id, file_id FROM vector_store_jobs
WHERE status = 'succeeded' AND attempts > 1 AND updated_at >= '<when the first instance was stopped>';
```

Remove each from its store and attach it again, which embeds, and bills, the
whole file once more.

## The country file

A provider that serves only some countries needs each request's country
([Supported countries](configuration.md#supported-countries)). Where no proxy
sets a country header, Otari looks up the client address in a MaxMind DB
country file, such as GeoLite2 Country or DB-IP Lite Country. Otari ships the
reader but not the file.

The simplest way to provide it: upload the file in the **Country file** card on
the dashboard's **Settings** page. Otari stores it in the database, so every
replica reads it. Upload each new release to keep it current (DB-IP Lite
monthly, GeoLite2 twice a week).

DB-IP Lite is under CC BY 4.0: credit DB-IP where your service names its data
sources, for example with a link to `https://db-ip.com`.

### A mounted country file

Where you control the containers, mount the folder that holds the file and set
its path. In Compose, with the file at `./geoip/countries.mmdb`, add to the
`otari` service:

```yaml
    volumes:
      - ./geoip:/app/geoip:ro
    environment:
      - OTARI_CLIENT_COUNTRY_DATABASE=/app/geoip/countries.mmdb
```

- Otari rereads a replaced file without a restart, so a scheduled job such as
  [geoipupdate](https://github.com/maxmind/geoipupdate) keeps it current.
- Replace the file atomically (write a new file, then rename it over the old
  one).
- Mount the folder, not the file: a single-file mount keeps the old file after
  a rename.
- Every replica needs its own copy.
- While `client_country_database` is set, an uploaded file is not read.

## Configuration

Otari accepts a mounted YAML file, scalar environment variables, or a complete
YAML document in `OTARI_CONFIG_YAML` or `OTARI_CONFIG_B64`. See
[Configuration](configuration.md) for precedence and security notes.
