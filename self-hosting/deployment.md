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
- Where outbound traffic is filtered, allow the gateway and every worker to
  reach the [vector databases](https://docs.otari.ai/reference/gateway/vector-stores#supported-databases) workspaces
  connect. For PostgreSQL that is 5432, 6543 for a pooler, or whichever port the
  customer's database uses, over TCP and not through an HTTP proxy.
- Monitor `/api/v1/health/readiness` and, with `enable_metrics` (see
  [Common settings](configuration.md#common-settings)), `/metrics`.
- Pin an image version, [verify it](#verify-the-image), and test migrations
  before upgrading.

### Gate pods on migrations

`otari serve --no-auto-migrate` checks the database schema on startup and exits
non-zero if the image's migrations have not been applied yet. To hold a pod in
`Init` while a separate migrations Job finishes, run `otari migrate --check` in
an init container:

```yaml
initContainers:
  - name: wait-for-migrations
    image: mzdotai/otari:<tag>
    command: ["otari", "migrate", "--check", "--timeout", "300"]
    env:
      - name: OTARI_DATABASE_URL
        valueFrom:
          secretKeyRef:
            name: otari-database
            key: url
```

An init container inherits neither the application container's environment nor
its config mounts, so give it the same database the Job migrates (the `env`
above, or the mounted config file with `--config`). With nothing set, the image
falls back to its bundled SQLite database and the check never passes.

`otari migrate --check` exits 0 once the database is at or past the revision
the image ships, and 1 otherwise. `--timeout` bounds how long it polls in
seconds (`OTARI_MIGRATION_CHECK_TIMEOUT_S`, default 0 for a single check);
`--interval` sets the gap between attempts (`OTARI_MIGRATION_CHECK_INTERVAL_S`,
default 5). Set Kubernetes `activeDeadlineSeconds` if you need a hard deadline
around a hung connection. A database stamped with revisions this image does not
ship is treated as ahead so pods can still start against a newer release's
schema during rolling deploys or rollbacks. The database user used by the check
(and by `otari serve --no-auto-migrate`) only needs `SELECT` on
`alembic_version`, not DDL privileges.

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
| `gateway_refusals_total` | `code`, `budget_scope` | Responses refused with an [`Otari-Error-Code`](https://docs.otari.ai/reference#error-codes), by code and, for `budget_exceeded`, the refusing scope (`user`, `api_token`, ...; empty otherwise) |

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
  [Object storage with Docker Compose](https://docs.otari.ai/reference/gateway/files#object-storage-with-docker-compose).
- Web search needs no container when a search tool names a licensed API, such
  as `tavily` or `brave`, with its key; see [Search tools](configuration.md#search-tools).

A request that needs a backend you have not configured fails; ordinary
inference is unaffected. See [Built-in tools](https://docs.otari.ai/reference/gateway/tools) and
[Guardrails](https://docs.otari.ai/reference/gateway/guardrails-reference).

## Separate ingestion workers

`otari serve` ingests the files attached to [vector stores](https://docs.otari.ai/reference/gateway/vector-stores#ingestion)
beside the API, which is enough for most deployments. To ingest more without
slowing the API, run `otari worker` processes. A worker ingests files and
deletes the data of removed ones, and serves no API: only `/api/v1/health` and
its probes, and `/metrics` with `enable_metrics` on.

A worker is the same image with another command. With the bundled Compose stack,
save this as `docker-compose.worker.yml` beside `docker-compose.yml`:

```yaml
services:
  otari:
    volumes:
      - otari_files:/app/otari-files

  otari-worker:
    extends:
      file: docker-compose.yml
      service: otari
    command: ["otari", "worker", "--config", "/app/config.yml"]
    ports: !reset []
    environment:
      - OTARI_VECTOR_STORE_INGESTION_ENABLED=true
    volumes:
      - otari_files:/app/otari-files
    depends_on:
      otari:
        condition: service_healthy
    stop_grace_period: 30s

volumes:
  otari_files:
```

The shared volume holds the uploaded files, at the default `files_local_dir`.

- **Files in another local directory**, either another `files_local_dir` or
  `fsspec` with a `file://` `files_url`: mount the volume at that path in both
  services, and use it in place of `/app/otari-files` in the commands below. Run
  them even if nothing was uploaded, since the one that fills the volume also
  makes it writable. `/data` alone is not shared: each container gets its own.
- **Files in a remote store** that both services reach, either `s3` or `fsspec`
  with a remote URL such as `gcs://`: leave out the volume and skip the copy.

**Copy existing uploads first.** The bundled stack keeps uploaded files inside
the `otari` container, and starting the example replaces that container, which
deletes them. If anything was ever uploaded, do this before starting it. The API
is down from the first command until the stack starts again.

```bash
docker compose stop otari
```

```bash
mkdir -m 700 ~/otari-files-copy
```

```bash
docker compose cp otari:/app/otari-files ~/otari-files-copy/files
```

```bash
docker compose -f docker-compose.yml -f docker-compose.worker.yml run --rm --no-deps --user root -v ~/otari-files-copy/files:/copy:ro otari sh -c 'cp -a /copy/. /app/otari-files/ && chown -R otari:otari /app/otari-files && diff -r /copy /app/otari-files && find /app/otari-files -type f | wc -l'
```

The second command makes a directory only you can read, since the copy holds
every user's files. The last one compares every file and prints how many there
are. If it prints a difference or an error, stop there: the old container still
has the files, and `docker compose start otari` brings the API back as it was.
If the third one says the directory does not exist, nothing was
uploaded.

Then start the stack:

```bash
docker compose -f docker-compose.yml -f docker-compose.worker.yml up -d
```

From now on, pass both files to every `docker compose` command. An `up` with
`docker-compose.yml` alone starts the API without the volume, so without the
uploaded files.

Once an older file opens, delete the copy:

```bash
rm -rf ~/otari-files-copy
```

**Going back to no worker.** The uploaded files now live in the volume, so the
API must keep mounting it. Remove the worker:

```bash
docker compose -f docker-compose.yml -f docker-compose.worker.yml rm --stop --force otari-worker
```

Then delete the `otari-worker` service from `docker-compose.worker.yml`, keep the
rest, and go on passing both files to every command. If you had set
`vector_store_ingestion_enabled: false` for the API, set it back to `true` and
recreate the API, or attached files and removals stay in the queue:

```bash
docker compose -f docker-compose.yml -f docker-compose.worker.yml up -d --force-recreate otari
```

Never delete the `otari_files` volume, as `docker compose down -v` does: it holds
the only copy.

- **Give it everything the API instances have**: the config, the database,
  `OTARI_SECRET_KEY` and the other secrets, and `OTARI_BOOTSTRAP` if you set
  one.
- **It must read the same uploaded files.** With `files_backend: local`, mount
  the same directory in both; otherwise use [object storage](https://docs.otari.ai/reference/gateway/files).
- **To stop the API instances ingesting**, set
  `vector_store_ingestion_enabled: false` for them. A worker that reads the
  same setting refuses to start, so set the variable above for the worker; it
  wins over the file.
- **A change to `config.yml` needs new containers.** Each process reads it once,
  at startup, and `up -d` alone does not notice the change. Add
  `--force-recreate otari otari-worker`.
- **It never migrates the database.** It refuses to start until the database is
  at its own version, so start an API instance of that version or run
  `otari migrate` first. Until then it exits with an error and relies on
  whatever supervises it to start it again: a restart policy in Docker, which
  the example inherits, or the default on Kubernetes and ECS.
- **It listens on the same port as `otari serve`** unless told otherwise. On one
  host, give it another with `OTARI_PORT` or `--port`.
- **It generates no master key and no first API key.** The first API instance
  does. Like any instance, it applies the budgets and API keys the config
  declares.
- **It still runs the background jobs every instance runs**, such as budget
  sweeps and catalog refreshes.

### Size a worker

A worker ingests 8 files at once, against 2 in `otari serve`. Setting
`vector_store_ingestion_concurrency` changes either, and applies to both if they
share the setting.

An idle worker takes about 500 MB of memory. Each file is read whole, up to
`vector_store_ingestion_max_file_bytes` (64 MiB), so 8 of the largest add about
512 MB, and extracting text from PDF and Office files takes more on top. Start at
2 GB and adjust to what your files need. To use less, lower the concurrency or
the file size limit.

Most of the time goes on waiting for the embedding provider, whose rate limits
cap what more workers can do. To ingest more than 8 files at once, add workers
rather than raise the concurrency: reading and cutting files shares one CPU core
with everything else in the process, its health checks included.

### Scale the workers

These `/metrics` series count the whole deployment, not one process:

| Metric | Meaning |
| --- | --- |
| `gateway_vector_store_ingestion_waiting` | Files a worker could start on now, including those whose worker died and whose lease has run out |
| `gateway_vector_store_ingestion_running` | Files being ingested, including those of a killed worker until their lease runs out (5 minutes by default) |
| `gateway_vector_store_ingestion_oldest_waiting_seconds` | How long the file waiting longest has been ready |
| `gateway_vector_store_reindex_waiting` | Files of re-indexes a worker could start on now |
| `gateway_vector_store_reindex_running` | Files being brought to another index of their store |
| `gateway_vector_store_reindex_oldest_waiting_seconds` | How long the file of a re-index waiting longest has been ready |
| `gateway_vector_store_removals_waiting` | Removals due now |
| `gateway_vector_store_removals_oldest_waiting_seconds` | How long the removal waiting longest has been due |

Every process with `enable_metrics` reads them from the database every 15
seconds and reports the same numbers, API instances included, so they are there
with no worker running. Combine them with `max`, never `sum`. Files waiting out
a retry and removals held back after a failure are left out, since more workers
would not help. When a process cannot read the database for a minute, its series
disappear rather than show an old number. Each process decides which workers
are dead by its own `vector_store_ingestion_lease_sec`, so set it the same on
every instance.

A worker's `/metrics` follows the same `metrics_require_api_key` setting as the
API's, and is open by default: let only your scraper and your health checks reach
the worker's port.

Run as many workers as (waiting + running) divided by the files one worker takes
at once:

```promql
ceil(max(gateway_vector_store_ingestion_waiting + gateway_vector_store_ingestion_running) / 8)
```

Add the two within each process before taking the `max`. Processes read at
different moments, so one can still count as waiting the files another already
counts as running.

Counting the running files keeps workers that are still busy. Keep at least one
process ingesting, since removals need one too. On Kubernetes,
[KEDA](https://keda.sh) can apply the formula to a Deployment named
`otari-worker`:

```yaml
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: otari-worker
spec:
  scaleTargetRef:
    name: otari-worker
  minReplicaCount: 1
  maxReplicaCount: 10
  triggers:
    - type: prometheus
      metadata:
        serverAddress: http://prometheus.monitoring.svc:9090
        query: ceil(max(gateway_vector_store_ingestion_waiting + gateway_vector_store_ingestion_running) / 8)
        threshold: "1"
        ignoreNullValues: "false"
```

The threshold is 1 because the query already answers in workers.
`ignoreNullValues: "false"` leaves the number of workers alone when the series
are missing, where the default reads them as 0. If one Prometheus scrapes
several deployments, select yours by label in the query.

### Alert on ingestion

- **Files wait too long**: alert when
  `gateway_vector_store_ingestion_oldest_waiting_seconds` passes the longest
  wait you accept. It also climbs during a large upload with healthy workers, so
  a rising value alone is not a fault.
- **Files keep failing**: the oldest wait does not show this, since each retry
  starts it again. Watch
  `gateway_vector_store_ingestions_total{outcome="retried"}` and
  `{outcome="failed"}` instead. Each process that ingests counts its own, so
  here `sum` is right.

These numbers do nothing on their own: something has to scrape `/metrics` and act
on it. Whoever runs the deployment has to check that its platform does.

### Stop and probe a worker

On `SIGTERM` a worker puts the files it is on back in the queue, within about 7
seconds, without using up one of their tries. Another worker carries on after the
last batch written. Give it at least 30 seconds before it is killed. That is the
default on Kubernetes (`terminationGracePeriodSeconds`) and Amazon ECS
(`stopTimeout`); Docker's default is 10. A worker killed before it hands a file
back loses nothing, but the file waits for its lease to run out
(`vector_store_ingestion_lease_sec`, 5 minutes) and the try counts.

The same goes for a file the worker could not hand back because the database did
not answer in time. The worker then exits with code 1 instead of 0. A file it was
only just taking when the stop came can wait for its lease too, with exit code 0.

| Path | Answers 503 when |
| --- | --- |
| `/api/v1/health`, `/api/v1/health/liveness` | Ingestion has stopped for good in this process |
| `/api/v1/health/readiness` | The same, or the database cannot be reached |

If ingestion stops for good, the worker also exits with an error, so a restart
policy brings it back. A database outage alone does not fail liveness: the
worker carries on by itself when the database is back.

Large files can slow the answer to a probe past Kubernetes' default timeout of 1
second, so raise it:

```yaml
livenessProbe:
  httpGet:
    path: /api/v1/health/liveness
    port: 8000
  periodSeconds: 10
  timeoutSeconds: 5
readinessProbe:
  httpGet:
    path: /api/v1/health/readiness
    port: 8000
  periodSeconds: 10
  timeoutSeconds: 5
```

The image's own health check follows `OTARI_PORT`. It does not see a port set
with `--port`, so in a container change the port with the variable.

## Rolling back trace diagnostics

After migration `b3e1d9f4a6c2` or `e83ab24cd617`, an older gateway that
doesn't know the database revision cannot restart with automatic migrations
enabled. This applies even if no new traces have been written.

To return to the preceding schema, stop all gateway instances and workers
and back up the database. From the newer release's source directory, verify
that `OTARI_DATABASE_URL` points to the intended Otari database. Run
`uv run alembic current` and confirm the revision is one of the two above.
If the database has advanced further, review the intervening migrations first.

Run `uv run alembic downgrade c3f8a1e6d2b9` only if the previous release
recognizes that revision. This removes trace error codes, refusal reasons,
routing attributes and cancellation flags added by these migrations. Usage
logs keep their existing error codes but lose refusal reasons. Verify the
revision with `uv run alembic current` before restarting the older release.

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
  [Who reaches a store](https://docs.otari.ai/reference/gateway/vector-stores#who-reaches-a-store).

Files attached before the upgrade were never ingested, and Otari did not record
which API key to bill for them, so the upgrade marks them failed with a message
saying so: remove each from its store and attach it again. See
[Ingestion](https://docs.otari.ai/reference/gateway/vector-stores#ingestion) for how files are ingested from then on.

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
[Deleting](https://docs.otari.ai/reference/gateway/vector-stores#deleting)). Wait for the table to empty, with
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

### Upgrading to PostgreSQL vector databases

Rolling upgrades stay supported, and nothing changes for a Qdrant connection.
Do not turn on `vector_store_workspace_postgres_enabled`, and do not configure
PostgreSQL as the deployment's database, until every instance and worker runs the new version: an older one
cannot reach it, so a file it picks up fails, and a connection it deletes keeps
no CA certificate for the removals still waiting, which are then given up after
a day and listed with the forgotten stores.

The upgrade adds a nullable `ca_certificate` column to
`vector_database_connections` and `vector_store_removal_databases`. Downgrading
below its revision (`a9c1e3f5b7d2`) drops both, and the certificates in them.
Before going back to an older version:

1. Delete the stores on PostgreSQL and wait for their removals.
2. Delete the workspace connections to PostgreSQL.
3. If PostgreSQL is the deployment's vector database, unset
   `vector_store_database_provider`, `vector_store_database_url` and
   `vector_store_database_api_key` for every instance and worker, or set them to
   a Qdrant database. An older version refuses a `postgresql://` URL and does
   not start.
4. Save what the [forgotten stores](https://docs.otari.ai/reference/gateway/vector-stores#forgetting-a-store-whose-database-is-gone)
   list shows for the reason `database_not_allowed`, then run the schema
   downgrade, which records those as `unreachable`. An older version on the newer
   schema cannot list forgotten stores while one still has that reason.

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

Never let instances of the older and the new version ingest at the same time.
The API can stay up throughout: files attached and removals made while no
instance ingests wait in the gateway's database.

**To upgrade** without downtime:

1. Restart the older instances with `vector_store_ingestion_enabled: false`.
2. Once all of them run that way, roll out the new version as usual, with
   ingestion enabled.

Stopping every older instance before the first new one starts works too. Either
way nothing below applies, even if an instance was killed: a new one starts its
file over.

**To roll back** without downtime:

1. Stop attaching files, and leave the new version running until this returns
   0:

   ```sql
   SELECT count(*) FROM vector_store_files WHERE status = 'in_progress';
   ```

   This does not count failed files kept for resuming. One attached again after
   the rollback carries the same one-batch risk as a file still waiting,
   described below, and the query there lists it.

2. Restart the new instances with `vector_store_ingestion_enabled: false`.
3. Once all of them run that way, start the older version with ingestion
   enabled. Files can be attached again.

Do not skip the wait, even if you stop every new instance first: a file put
back at shutdown can still have a write on its way.

If older and new instances both ran ingestion at once, or you rolled back with
files still waiting, an older instance may have picked up a file that a new one
put back. For at most one batch of such a file
(`vector_store_ingestion_embedding_batch`, 64 chunks by default):

- a completed file can have passages twice, if the embedding model now splits a
  chunk it took whole before, or the other way round;
- a failed file can leave chunks in the vector database that no search returns
  and Otari no longer has on record.

This lists the files it can have happened to, with the collection each store's
chunks are in. The time is in UTC, with a space rather than a `T` before the
hour, since SQLite compares it as text. Run it once no job is `queued` or
`running`:

```sql
SELECT j.status, j.vector_store_id, j.file_id, s.collection_name
FROM vector_store_jobs j JOIN vector_stores s ON s.id = j.vector_store_id
WHERE j.status IN ('succeeded', 'failed') AND j.attempts > 1
  AND j.updated_at >= '2026-01-31 09:00:00+00'; -- when both first ingested, or the rollback began
```

Save the list, since removing a file takes it off, with each file's
`attributes` and `chunking_strategy` from `vector_store_files`, which go with
it. Keep callers from attaching a listed file until you are done with it. Then,
for each file, in this order:

1. Remove it from its store with
   `DELETE /api/v1/vector_stores/{id}/files/{file_id}`, using a key that
   reaches the store: for a private store, one of its creator's.
2. Wait until its removal is over. It deletes twice, the second time after
   `vector_store_ingestion_job_timeout_sec` plus about a minute, for writes
   that land late. It is over, finished or given up, once this returns 0:

   ```sql
   SELECT count(*) FROM vector_store_leftovers
   WHERE vector_store_id = '<store id>' AND file_id = '<file id>';
   ```

3. Check that the file is not attached to the store again, since the next step
   deletes all of its chunks there. This must return 0:

   ```sql
   SELECT count(*) FROM vector_store_files
   WHERE vector_store_id = '<store id>' AND file_id = '<file id>';
   ```

4. In the vector database, delete every point of that `collection_name` whose
   `metadata.file_id` is the file's id.
5. Attach the file again if you still need it, with the attributes and chunking
   you saved. This embeds, and bills, the whole file once more.

With Qdrant, PostgreSQL or Pinecone, step 4 finds something only for a failed file, or for a removal
given up after a day of failures. A database that could delete only by recorded
id would need it for completed files too; Otari supports none today.

## Upgrading to vector store files recorded per index

Rolling upgrades stay supported, and nothing needs stopping. The new version adds
a table, `vector_store_file_publications`, and fills it from the files that are
already searchable. The columns an older instance reads and writes stay as they
are, and a new one keeps writing them and reads them first, so files ingested by
either version are searchable through both while the two run together.

Older instances keep working while they stay up, but once the migration has run
they cannot be restarted: an older `otari worker`, and an older gateway with
automatic migrations, refuse a database revision they do not know. So upgrade in
this order: run the migration, with `otari migrate` or by starting an API instance
of the new version with automatic migrations; start the new workers, which never
migrate by themselves; then stop the old instances.

While the table is being filled, PostgreSQL holds back writes to
`vector_store_files`: attaching or removing a file waits, and so does a worker
finishing one. Searches do not wait. With a million files that took about ten
seconds on a laptop, and under one second with a hundred thousand.

Downgrading drops the table and loses nothing: every file's own row still says
what is searchable. Stop every instance of the new version first, since it reads
and writes that table.

## Upgrading to Pinecone as a vector database

Rolling upgrades stay supported, and nothing changes for a Qdrant connection.
Do not connect Pinecone, for a workspace or as the deployment's database, until
every instance and worker runs the new version. An older one cannot reach it: a
file it picks up fails, and it cannot delete what a removed store left.

The upgrade adds nullable columns to `vector_database_connections`,
`vector_stores` and `vector_store_leftovers`. Downgrading below its revision
(`c7e2a9d4f1b6`) drops them, and with them where each store's data is made and
which removals still need care. Before going back to an older version:

1. Delete the stores on Pinecone, of workspaces and of the deployment, and wait
   for their removals. They are over, finished or given up, once this returns 0:

   ```sql
   SELECT count(*) FROM vector_store_leftovers WHERE provider = 'pinecone';
   ```

2. Delete the workspace connections to Pinecone.
3. If Pinecone is the deployment's vector database, unset
   `vector_store_database_provider`, `vector_store_database_api_key`,
   `vector_store_database_name` and `vector_store_database_region` for every
   instance and worker, or set them for a Qdrant database. An older version
   refuses the provider and does not start.
4. Stop the new version, run the schema downgrade with it
   (`uv run alembic downgrade a8c3e5f7b1d4`), then start the older one. This
   goes below the [PostgreSQL revision](#upgrading-to-postgresql-vector-databases)
   too, so do its steps first if you use PostgreSQL.

Otari never deletes a Pinecone index. Delete the empty ones, named `otari-...`,
in Pinecone's console. If an older version already ran with Pinecone stores, go
back to the new one: it carries on with the removals not yet given up.

## Upgrading to vector store re-indexes

Rolling upgrades stay supported, and nothing needs stopping. The new version
adds a table, `vector_store_reindexes`, and columns an older instance does not
read. No store is re-indexed by the upgrade itself.

As with the version before, older instances cannot be restarted once the
migration has run: migrate, start the new workers, then stop the old instances.

Start no re-index, and roll none back, until every instance and worker runs the new version. An older
worker does not know a store can change its index: a file it is ingesting when
the store moves ends in the old index and is not searchable until a new worker
brings it over, which is about a minute later. An older instance also does not
delete an old index that is being kept when it deletes the store.

Downgrading below `ea33948b600a` is refused while a re-index is running or paused,
or while an old index is still kept, since the earlier version would neither
finish the one nor delete the other. First
[cancel what runs and delete the kept indexes](https://docs.otari.ai/reference/gateway/vector-stores#re-indexing-to-another-model),
or let those expire (`vector_store_reindex_kept_index_days`).

The same holds below `b6e1d4f8a2c7` for a store that is
[going back](https://docs.otari.ai/reference/gateway/vector-stores#re-indexing-to-another-model) to an earlier index,
or that still keeps the one it went back from.

A downgrade also forgets how much text a store's new model takes at once
(`vector_stores.embedding_text_limit`). A model that ignores the end of a long
text without saying so then gets whole passages from the earlier version, and
the end of each is not searchable. Upgrading again does not bring the limit back,
so this holds for later uploads too. Before you downgrade, note the stores where
that column is set. Upload to them with a smaller `max_chunk_size_tokens` from
then on, and remove and attach again the files that were attached without it. Or,
once you have upgraded again, re-index them to another model: that measures its
limit.

## The country file

A provider that serves only some countries needs each request's country
([Supported countries](configuration.md#supported-countries)). Where no proxy
sets a country header, Otari looks up the client address in a MaxMind DB
country file, such as GeoLite2 Country or DB-IP Lite Country. Otari ships the
reader but not the file.

The simplest way to provide it: upload the file in the **Country file** card on
the dashboard's **Gateway** page (account menu,
then **Settings**, then **Deployment** → **Gateway**). Otari stores it in the database, so every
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
