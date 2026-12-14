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
  block.
  [Who commits](.github/skills/backend-standards/SKILL.md#who-commits) gives
  the rules.
- **Savepoints.** A repository may open a savepoint for one purpose: to
  diagnose a refusal of its own write, by asking the database why the flush
  failed. It never opens one so that a step can continue.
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
  listener interface's name ends in `Listener`, and the architecture check
  finds such a parameter by a type name that contains `Listener`. A package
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

Who a person is and how they sign in: passwords, passkeys, OAuth, dashboard
sessions, personal access tokens, email verification and reset, the profile,
and deployment-wide account administration.

A personal access token authenticates a read of the management API as its
owner, in the organization it was made for, as a session would; an MCP client's
sign-in is one too, renewed by a rotating refresh token and good only through `/mcp`. The MCP server at `/mcp` (`api/mcp_server.py`)
reads with one: each of its tools is one such read through the app, so it is
an adapter in the API layer and decides nothing about who sees what.

Its tables sit in `models/tenancy.py` today, which organizations holds, except
`oauth_identity_link` and `oidc_connection` in `models/identity.py`. The
connection table is an organization's own way of signing in rather than a
property of the organization, which is why it sits here and not with
organizations.

### organizations

Organizations, workspaces, members, invitations, email-domain claims, first-boot
provisioning, the setup guide, and the gateway's billing users.

It defines `MembershipListener`, the interface budgets implements to react to a
membership change without organizations importing budgets. The listener writes
through the caller's Unit of Work, so a service that changes membership is built
with one and makes the change inside its block.

It also owns `models/users.py`, `repositories/users_repository.py` and
`services/workspace_scope.py`.

### api-keys

The deployment's and the members' API keys, and which models a key may reach.

A key's scopes say which endpoint groups it may call. They are a closed
vocabulary several layers read, so the enum and its rules live in
`types/key_scope.py` and the model imports them, as pricing does with
`types/price_unit.py`.

It also owns `services/model_access.py` and `services/bootstrap_service.py`.

### budgets

Ceilings, reservations, reset periods and per-member policies.

`models/budgets.py` holds the scope, reset-alignment and reservation-status
vocabularies, with the columns they name, and the schemas and services import
them from there.

### pricing

The deployment price list, organization rate overrides and upstream price
snapshots, and the rule that says what a rate bills: its unit chooses the meter
it prices (`price_usage` in `services/pricing/`).

`services/pricing/` also holds the deployment price list's service, which is how
another domain reads a current rate or stores one. It also owns
`models/pricing_schemas.py`, and `UNIT_METERS` in `models/pricing.py`, the
meters a count is reported under.

### providers

Provider credentials: instances configured at runtime, organization-scoped
provider keys, endpoints a workspace or a user owns, the hosted providers the
deployment serves on its own credentials with the models it offers on them,
their health, and what a dispatch needs to reach a provider. It also owns the
connection to otari.ai, which stores a hosted provider from a key otari.ai
issues ([docs/platform-connect-protocol.md](docs/platform-connect-protocol.md)).
It owns the provider country gate, with `ports/account_country_port.py`, the
countries an account is in as the build that bills it knows, and its adapter in
`adapters/`.

`tenancy/org_provider_key_service.py` has three divider sections (organization
keys, workspace overrides, model restrictions) and splits along them.
`models/providers.py` also holds the model alias table, which moves to catalog.

### catalog

The models a caller may see and name: the catalog, discovery, capabilities,
short spellings and aliases.

It also owns `services/tenancy/organization_model_access.py`.

The models.dev document is typed in `types/models_dev.py`: catalog reads its
facts and pricing reads its rates, so it sits below both and neither imports the
other.

### routing

Routing policies, their compiled plans and the router backends, and which
model a coding agent's subagent should start on.

It owns `ports/agent_model_recommender_port.py` and its adapter in
`adapters/`, and `exceptions/routing_exceptions.py`. The port names who
answers a subagent model recommendation and at what price. The core asks the
subagent router switched on in the dashboard (the `agent_recommenders` table,
administered through `/api/v1/routing/recommenders` and held in memory per
worker for the quote), at the token rates stored with it; with none switched
on, nothing answers. An overlay may bind a recommender of its own, or
wrap the core one, so the composition root binds the implementation and no
caller chooses between them. The adapter quotes the price where it owns one;
the decisions scaffold meters the call. Each answered recommendation is
kept in the `subagent_decisions` table, with the model the subagent would have
started on, never the task.

### files

Uploaded files: the Files API, the `file_objects` table, and a file's
lifecycle, including its expiry and the sweep that gives its storage back.
The bytes sit in a pluggable blob backend. The row holds the metadata and
the reference to them. The domain owns `ports/file_storage_port.py`,
`ports/provider_file_port.py` and their adapters.

`file_provider_copies` is the second table. A provider-native feature reads an
attached file only under an ID that provider issued, so a copy is put there with
an expiry and the row says which account holds it. Otari's store stays the
source of truth and the copy is a cache.

The model never calls files, so it is not a tool. Inference normalizes an
uploaded file into a request. Tools hands one to a sandbox and returns one
from a tool call. The sandbox bridge and retention worker use `FileService`
for output registration and retention sweeping; neither receives a
Files repository. The service accepts produced-file metadata as `NewOutput`
and maps it to the repository's row type internally. It owns short database
transactions, with output compensation and cleanup storage calls outside them.

### tools

The tools the gateway runs itself: the tool loop, MCP, web search, web
retrieval and code execution.

It owns the code execution port in `ports/` and its adapters in `adapters/`.

A workspace's MCP servers, web search policy and code execution policy are
read from this deployment's own rows, by `WorkspaceMcpServers`,
`WorkspaceWebSearchPolicies` and `WorkspaceCodeExecutionPolicies`, with no port
between them and their callers. A resolved MCP server is connected to directly,
and nothing proxies MCP traffic. A stored server sends one workspace credential
(a token, or the account a manager signed in to for everyone) or, in per-user
mode, each user's own: `McpConnectionService` runs a sign-in to such a server
and ends a connection, and `McpUserTokens` reads the token a request carries
(`mcp_user_connections`, `mcp_shared_connections`, `mcp_oauth_flows`,
`mcp_sign_in_link_uses`). The web search policy says who may search and
how far, and carries the workspace's own search key where its organization
brought one; a tools service applies it to a request with one rule everywhere.
The code execution policy says who may run code and within which limits, and
the request path and the Playground read it through the same service.

It also owns an organization's web search keys and each workspace's choice
among them (`org_web_search_keys`, `workspace_web_search_key_overrides`).
An organization's own MCP servers share `workspace_mcp_servers` with the
workspaces' servers, with no workspace, so every sign-in and grant names one
kind of server id. Each workspace's settings on one
(`workspace_mcp_server_overrides`) belong here, and so do the old ids of the
workspace copies folded into one (`mcp_server_aliases`).
So does a member's request for a catalog server and a manager's answer to it
(`mcp_server_requests`): `McpServerRequestService` asks mcp-catalog for the
entry a request names and the tenancy checks for who manages the workspace,
both through interfaces it is handed.
A stored server's display belongs here too: an admin's uploaded logo and tile
choice (`workspace_mcp_server_logos`), kept apart from the catalog's fetched
logos, which it asks mcp-catalog for through an interface it is handed.

**The tool test.** A tool is something the model calls during a request. The
domain holds the registry, the loop and each tool's settings. A capability the
model does not call is not a tool, even when a tool uses it. A large tool
splits inside tools, behind the registry interface, not into a new domain.

### guardrails

Inference Guardrails: checks that run on a request before the provider is
called, and an organization's guardrail configuration. Distinct from
`agent-guardrails` below, which checks what a coding agent did to a
repository; the two share no route, table or identifier.

### agent-guardrails

The Hook Server that evaluates an Agent Guardrails policy against caller-submitted
evidence. The evaluator is pure policy code with no database, so the domain has
a service package and no repository.

Its evaluator is `otari_agent.domain`, in the `otari-cli` workspace member
(`cli/`), so `otari hook` can run without the gateway, which is what it does:
the hook evaluates in process and never calls this route.

### usage-and-telemetry

Usage rows, the usage log writer, OTLP ingest and coding-agent telemetry.

### traces

Agent traces: one agent session, its turns, and the spans inside them (each
request, LLM round, routing attempt, guardrail check, MCP connection and tool
call), as the gateway observed them or an instrumented agent sent them. Its
records live in `types/traces.py`, and `TraceService` is its one service.

A trace is a projection, written best-effort after accounting, and never a
billing source: usage-and-telemetry keeps the usage rows and their cost.
Inference, tools and usage-and-telemetry depend on traces; traces depends on
none of them.

An LLM span also keeps the size of each part of its request (system prompt,
tool definitions, messages, tool results, files) as integers, and a read adds
the model's context window from the pricing domain's catalog lookup. Neither
keeps text.

### inference

The request path (the completion dialects, the pass-through endpoints, batches,
video jobs and the Playground), and the country file a request's address is looked up in.

### platform

Deployment settings, health, maintenance mode and mail.

`surface.py` names the dashboard pages a deployment publishes and `feature.py`
shapes an optional feature, so the two together are how a build describes
itself.

### rate-limits

The `rate_limits` rules an operator adds, changes and removes from the
dashboard, stored beside the ones config.yml declares. The service keeps the
stored rules in `config.rate_limits`, and the request path reads that list on
every request, so this domain holds no enforcement. Counting stays in
`gateway/rate_limit.py`, over the rate-limit store port. A config.yml rule is
listed and never edited here.

### health-checks

The scheduled checks an operator turns on from the Health page: every model the
deployment's hosted providers serve is sent one small completion, and what
each answered is kept for 48 hours and folded into one line per provider. A
probe is a side call on the hosted provider's own credential, so it writes no
usage row and holds no budget. The models come from the providers domain's
serveable roster, never from the price list, and switching failing models off
goes through the providers domain too. An outage that ends is kept for 90 days. Every replica
polls, and the conditional update on the settings row decides which one runs.

### update-check

Whether a deployment checks otari.ai for new releases and the security fixes in
them, and what the last check heard. Nothing is sent until an operator answers
in the dashboard or `update_check` answers in config. A check sends the version
and a random install id, once a day at a time of day picked by a seed that is
never sent. Every replica polls, and the conditional update on the state row
decides which one sends.

### mcp-catalog

The catalog of remote MCP servers a workspace can add: a copy of the official
MCP Registry, kept only where Otari can connect, the sync that fills it, the
hand-maintained Popular list matched against it, and server logos: the
gateway finds one per catalog server, or per host for a server added by URL,
fetches it once through the pinned retrieval client and serves it itself
(`mcp_logos`).
Who may ask for a sync is answered through the tenancy domain's workspace
checks, passed in rather than imported.

The catalog permits nothing and the model never calls it, so it is not part of
tools. Being in the catalog gives a workspace no access: a catalog server is
one the workspace stores only through the tools domain's own create. Whether a
request may name a server inline instead is that domain's separate policy. Every replica polls, and the
conditional update on the sync state row decides which one syncs.

Built in the target shape from the start.

### alerts

Alert destinations, rules, send-once delivery and the test send. It knows
nothing about what triggers an alert and imports no other domain. Each trigger
lives in the domain it watches and calls the alerts service.

Nothing is built yet. Its code goes in the target shape when it is built.

### overview

The dashboard overview's summary: the counts and the budget health that the
page shows, in one answer. It is a read model across api-keys, organizations
and budgets, so it has no tables of its own and writes nothing.

`overview/overview_repository.py` reads the tables of those three domains
directly, and it takes the session instead of extending `BaseRepository`. The
target shape has the overview service ask each domain's service for its data.

The overview has no slot of its own in the order of work. Its queries move with
each domain it reads, and budgets is the first.

### feedback

This domain holds the messages a signed-in dashboard user sends to the Otari
team from Contact. The gateway checks the address a reply may go to, limits how
often one caller may send, and hands each message to `FeedbackDeliveryPort`,
whose core adapter forwards it to otari.ai without the caller's credentials. It
is a core feature, switched by `feedback_enabled`, which is off by default.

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
`FileService`, whether the caller may read it. Deleting a file or a store deletes
its chunks in the tenant's database before the rows that name them, and keeps
the rows when that fails. A workspace manager may instead forget a store whose
database is gone, which removes its rows without reaching the database and keeps
a record, with no foreign keys, of the collections it leaves behind.

Built in the target shape from the start.

### Shared

Cross-cutting modules that several domains import. They stay where they are.

- Services: `url_safety.py`, `secret_box.py`, `file_extractors.py`
- Repositories: `base_repository.py`
- Exceptions: `_base.py`, `shared_exceptions.py`
- Models: `base.py`, `money.py`, `secret_fields.py`

`file_extractors.py` turns bytes into text and holds no state. Inference
imports it from `content_normalizer.py`, and tools from `web_extraction.py`.
The files code does not import it.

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
