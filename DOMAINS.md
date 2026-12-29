# Backend domains

The gateway's backend is a modular monolith: one process and one deploy, with
the code cut by domain. This page gives the target shape of a domain and what
each domain owns.

A module in its domain's target location belongs to that domain by its path. A
module still in the old shape moves to its target location when its domain does.

## The target shape

The layers stay the top-level folders. Services and repositories are one
package per domain inside their layer. Routes, schemas, exceptions and models
are one module per domain. A domain's package and module names are its name
with underscores (`api_keys`).

| Layer | Path | Does | Must not |
| --- | --- | --- | --- |
| Routes | `api/routes/<domain>.py` | Parse the request, call one service, return a schema | Run a query, hold business rules, define schemas inline |
| Services | `services/<domain>/`, whose `__init__.py` exports the one service and the types its public methods use | Use cases: business rules and orchestration | Run a query, hold the session, read a request or write a response, import another domain's repositories |
| Repositories | `repositories/<domain>/`, with modules that end in `_repository.py`, and the bundle a service receives in `<domain>_repositories.py` | Every query, over `BaseRepository`; flush, never commit | Hold business rules, commit |
| Schemas | `schemas/<domain>.py` | Pydantic request and response models, and their mapping from ORM rows | Anything else |
| Exceptions | `exceptions/<domain>_exceptions.py` | The domain's error classes, each with its HTTP status | Handle errors |
| Models | `models/<domain>.py` | ORM tables, and the closed vocabulary of each string column that has one | Hold logic |
| Core | `core/<subject>.py` | What a deployment is, and the vocabulary its own wiring is written in | Hold a domain's business rules, run a query |

How a domain fits together:

- **One service per domain, with a small public API.** Each public method is
  one use case. The implementation sits in the package's private modules, whose
  names start with `_`.
- **Constructor injection.** The service receives its own domain's
  repositories, the Unit of Work, config, ports, and the services of other
  domains it needs. It never receives the session or another domain's
  repository, so it cannot run a query.
- **One Unit of Work per request or worker job.** Only a service opens a
  block; repositories flush and never commit.
- **Savepoints.** A repository may open a savepoint only to diagnose a refusal of its own write, never so a step can continue.
- **Builders** live in `api/deps/`. A worker job calls the same builder with a
  Unit of Work over its own session. Nothing under `services/` may import
  `api/`, so the code that starts a worker passes the builder in.
- **Imports** follow the
  [layer and import rules](ARCHITECTURE.md#the-modular-monolith).
- **HTTP vocabulary.** A service names the status and the headers one of its
  own errors means, as an exceptions module does. It never reads a request or
  writes a response.
- **Reacting to another domain.** Dependencies between domains run one way.
  When a domain must react to a change in a domain that does not depend on it,
  the domain where the change happens defines a listener interface and receives
  an implementation by constructor injection (Observer, and the Dependency
  Inversion Principle). The listener runs inside the caller's transaction and
  never commits. A listener told of something no transaction records, such as a
  request that failed, is run in a background task by the domain that tells it,
  and does its work on a Unit of Work of its own. The parameter that receives
  it has no default, so a caller cannot skip the listener by leaving it out. A
  listener interface's name ends in `Listener`. A package
  root may export a listener it offers another domain.
- **Divider comments** that cut a module into sections mean the module splits
  along them.
- **The domain test.** A domain that cannot offer a small public API is more
  than one domain.

Most modules are not in this shape yet. New and moved code follows the target,
not the module beside it.

## The domains

Each domain has a section below. The shared set follows them. A route module
whose name starts with an underscore is a shared helper, which the target shape
moves out of the routes layer.

The boundary check reads each `###` heading below as a domain name, so a
heading is the domain's name in lower case with hyphens. A section names a
module only when neither its path nor the section's prose shows its domain.

Two groups of modules fail the domain test and are split here. Tenancy holds
sign-in and organization management, which are separate sets of use cases, so
it is **identity** and **organizations**. Providers-and-models holds provider
credentials and the model catalog, so it is **providers** and **catalog**.

### identity

Owns authentication and account identity: passwords, passkeys, OAuth, dashboard sessions, personal access tokens, MCP client sign-in tokens, email verification and reset, profiles, and deployment-wide account administration.

### organizations

Owns organizations, workspaces, members, invitations, email-domain claims, first-boot provisioning, the setup guide, and gateway billing users. Defines `MembershipListener` for downstream domains to react to membership changes inside the caller's Unit of Work. A person removed from a workspace and added back gets the same membership ID (`departed_workspace_member`), so what another domain keys on it, such as a member's ceilings, is still theirs. Also owns `models/users.py`, `repositories/users_repository.py`, and `services/workspace_scope.py`.

### api-keys

Owns deployment and member API keys, key scopes (`types/key_scope.py`), and which models a key may reach. Also owns `services/model_access.py` and `services/bootstrap_service.py`.

### budgets

Owns spending ceilings, reservations, reset periods, and per-member budget policies, along with their status and scope vocabularies in `models/budgets.py`.

### pricing

Owns the deployment price list, organization rate overrides, upstream price snapshots, and usage pricing rules (`price_usage` in `services/pricing/`). Also owns `models/pricing_schemas.py` and `UNIT_METERS` in `models/pricing.py`.

### providers

Owns provider credentials: runtime instances, organization-scoped provider keys, workspace/user endpoints, hosted deployment providers and their health, and the otari.ai platform connection (`docs/platform-connect-protocol.md`). Also owns the provider country gate (`ports/account_country_port.py` and its adapter).

### catalog

Owns the models a caller may see and name: model catalog, discovery, capabilities, short spellings, and aliases. Also owns `services/tenancy/organization_model_access.py` and reads `types/models_dev.py`.

### routing

Owns routing policies, compiled plans, router backends, and subagent model recommendations (`ports/agent_model_recommender_port.py`, its adapter, `exceptions/routing_exceptions.py`, and `subagent_decisions`).

### files

Owns uploaded files (`file_objects`), provider file cache copies (`file_provider_copies`), and file lifecycle/retention via `FileService`, `ports/file_storage_port.py`, and `ports/provider_file_port.py`. Defines `FileRemovalListener`, told inside the caller's Unit of Work of files deleted, expired or released with their owner's account.

### tools

Owns gateway-executed tools: the tool loop, MCP server connections and per-user/shared tokens, web search and code execution policies, organization web search keys, and `ports/code_execution_port.py`.

### guardrails

Owns Inference Guardrails: pre-provider request checks and organization guardrail configurations (distinct from `agent-guardrails`).

### agent-guardrails

Owns the Hook Server that evaluates Agent Guardrails policies against caller-submitted evidence using `otari_agent.domain` in `cli/` (`otari-cli`), with no database repository.

### usage-and-telemetry

Owns usage rows, the usage log writer, OTLP ingest, and coding-agent telemetry.

It also keeps where each coding-agent session was working (a repository and a
branch, as the session's hook reported them), so usage can be added up by branch.
A context is keyed by the session's trace id and joined to usage rows when read;
it is never written onto one.
A branch can also carry a budget its user set: advice an agent reads to plan its
work, which no request is checked against.

The rows of calls to a memory provider Otari does not run (`memory_provider_calls`)
are usage too: memory names what it needs as `ProviderCallMeter`, and this domain
implements it with a writer that inserts them in batches off the request path,
charging each priced call to its caller's budgets in the same transaction through
the budgets domain's `UnreservedSpend`, and reads them back for the dashboard and
for memory's savings experiment.

### traces

Owns agent session traces, turns, and spans (`types/traces.py` and `TraceService`) as best-effort post-accounting projections, storing only structural metadata unless opt-in content capture (`SpanContent`) is enabled to store encrypted span content.

### memory

Agent memory: what agents of a workspace may recall across models and sessions.
Agents propose, a consolidator decides what is kept, and each entry is a version
with its provenance and a trust level. A member's own entries are theirs alone;
the workspace's are shared by every member's agents. `MemoryService` is its one
service. An agent's calls reach memory through `MemoryAccess`, which applies
what Otari decides itself (the caller, the switches, the write checks) and hands
each call to the `MemoryBackend` that `MemoryBackendResolver` answers for the
workspace; Otari's own memory is the core one, an adapter over `MemoryService`.

Every entry, proposal and embedding is sealed under a data key of its workspace,
which `ContentKeyPort` makes and opens, so nothing an agent wrote is readable at
rest. On PostgreSQL its tables are under forced row-level security keyed on the
workspace, beside each repository's own filter. It depends on no other domain.

Which memory provider keeps a workspace's memory is memory's too, with
`MemoryProviderService` as the service for it: the providers an operator
connects (the `memory_providers` table, its keys encrypted under
`OTARI_SECRET_KEY`), each organization's and workspace's choice among them (on
their settings rows), and the one resolution of those choices
(`services/memory/_provider_resolution.py`, pure). It selects a workspace's
provider for the request path, which builds the provider's
`ports/memory_backend_port.py` backend through `MemoryBackendFactory`, from the
provider types the composition root registers
(in `adapters/memory_provider_types_adapter.py`), behind the core
`MemoryBackendResolver`. Otari's own memory is no row and needs no type.

### inference

Owns the request path (completion dialects, pass-through endpoints, batches, video jobs, and the Playground) and request IP country lookup.

### platform

Owns deployment settings, health, maintenance mode, mail, `surface.py`, and `feature.py`.

### rate-limits

Owns stored `rate_limits` rules synchronized into `config.rate_limits` while leaving runtime counting in `gateway/rate_limit.py`.

### health-checks

Owns scheduled health probes against hosted provider models, storing 48-hour probe history and 90-day outage records with conditional replica locking.

### update-check

Owns daily opt-in release and security-fix checks against otari.ai and their persisted state.

### mcp-catalog

Owns the synced remote MCP Registry catalog, the Popular list, and cached server logos (`mcp_logos`), with workspace access checks passed in from tenancy.

### alerts

Owns alert destinations, rules, and send-once delivery without importing other domains (reserved in target shape).

### overview

Owns the dashboard overview read model across `api-keys`, `organizations`, and `budgets` without owning tables or writes.

### feedback

Owns signed-in dashboard user feedback messages sent from Contact via `FeedbackDeliveryPort` (switched by `feedback_enabled`).

### vector-stores

Vector stores in OpenAI's shapes, whose chunk text and vectors live in a
database the tenant runs, reached through `any-vector`. This domain keeps the
bookkeeping only: each workspace's database connection (its key encrypted as a
provider key is), the stores, the files attached to them, the chunk ids written
for each file and index version, and the ingestion jobs a worker claims. It
never stores document text or a vector.

A connection's `api_base` is a tenant's, so it is held to public addresses and
dialed through the providers domain's pinned transport (a subclass of it that
also admits PUT, which vector databases write with); the database an operator
configures may be private. Attaching a file asks the files domain, through
`FileService`, whether the caller may read it. Removing a file from a store, or
deleting the store, drops the rows at once and leaves a record in
`vector_store_leftovers`, with no foreign keys, of the generations, chunk ids or
collections to delete; the ingestion workers delete them from the tenant's
database, twice to catch a write that lands late, retry with backoff, and after
a day list the removal with the forgotten stores. The files domain tells this
one of files it stops serving through `FileRemovalListener`, inside its own Unit
of Work, and each attachment of them is removed the same way. Deleting or
re-pointing a connection, or deleting its workspace (seen through the
organizations domain's `MembershipListener`), copies its address and encrypted
key to `vector_store_removal_databases`, also without foreign keys, for the
removals still waiting on it; only the workers read it, and the last of those
removals erases it. A workspace manager may instead forget a store whose
database is gone, which removes its rows without reaching the database and keeps
a record, with no foreign keys, of the collections it leaves behind. A store is
private to the user who created it unless that user shares it with the
workspace. The workspace's managers can list and delete any store, private ones
included, through routes that show none of a private one's files. Account deletion, in the identity domain, clears the creator through
an interface it defines (`CreatedRecords`) and leaves the store private.

Search embeds the query through an interface the caller supplies
(`QueryEmbedder`), so the route, or a model's tool, decides how it is billed. It
asks the files domain, through `LiveFiles`, which of the store's files are still
served, reads under the same rule on who reaches a store, and locks nothing.

Built in the target shape from the start.

### audit

Owns the admin audit log: who changed an audited setting, when, and from what to what. A model in
any domain opts in with `__audited__`, `__audited_secrets__` and `__audit_scope__`, and
`core/change_audit.py` writes the `audit_events` row in the change's own transaction, so a change
that rolls back leaves no event. This domain reads, exports and expires those rows; it never writes
one. The actor's email is read through the identity domain's users when listed, never copied.

Built in the target shape from the start.

### Shared

Cross-cutting modules imported by several domains that stay in place:

- Services: `url_safety.py`, `secret_box.py`, `file_extractors.py`
- Repositories: `base_repository.py`
- Exceptions: `_base.py`, `shared_exceptions.py`
- Models: `base.py`, `money.py`, `secret_fields.py`

## Order of work

One domain at a time, in this order:

1. budgets, the pilot for the steps below.
2. providers and catalog, the largest.
3. files, which tools depends on.
4. tools, together with the built-in tool interface.
5. usage-and-telemetry.
6. pricing.
7. routing.
8. identity and organizations: splitting `organization_service.py` and
   `errors.py`.
9. api-keys, guardrails, agent-guardrails and platform, which are small.
10. inference last, after the tool loop is split by dialect.

## What one domain change does

The same six steps for every domain, as separate commits, or separate pull
requests for a large domain:

1. Move the schemas out of the route modules into `schemas/<domain>.py`.
2. Move the queries out of the routes and services into
   `repositories/<domain>/`, over `BaseRepository`.
3. Build the service package `services/<domain>/`: one service with a small
   public API, built with its repositories and the Unit of Work. Helper modules
   become its private modules, split along any divider comments.
4. Move the commits into Unit of Work blocks.
5. Move the errors into `exceptions/<domain>_exceptions.py`, keeping each
   class's status.
6. Remove the domain's modules from every baseline in the boundary check.

Code moves and behavior changes stay in separate commits.

## Sources

- Simon Brown, "Package by component and architecturally-aligned testing"
  (2016), republished as "The Missing Chapter" in Robert C. Martin, *Clean
  Architecture* (2017): https://simonbrown.je/modular-monolith/
- Erich Gamma, Richard Helm, Ralph Johnson and John Vlissides, *Design
  Patterns: Elements of Reusable Object-Oriented Software* (1994): Observer
- Robert C. Martin, *Agile Software Development, Principles, Patterns, and
  Practices* (2002): the Dependency Inversion Principle
- Martin Fowler, *Patterns of Enterprise Application Architecture* (2002):
  Service Layer, Repository and Unit of Work,
  https://martinfowler.com/eaaCatalog/
- Martin Fowler, "Inversion of Control Containers and the Dependency Injection
  pattern" (2004): https://martinfowler.com/articles/injection.html
- John Ousterhout, *A Philosophy of Software Design* (2018), chapter 4,
  "Modules Should Be Deep"
- Harry Percival and Bob Gregory, *Architecture Patterns with Python* (2020),
  chapters 2, 4 and 6: https://www.cosmicpython.com/book/
