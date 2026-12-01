---
applyTo: "src/gateway/api/**/*.py,src/gateway/auth/**/*.py,src/gateway/services/**/*.py,src/gateway/core/config.py,src/gateway/core/settings/**/*.py,src/gateway/models/**/*.py,src/gateway/streaming.py,alembic/versions/**/*.py"
---

# Security review instructions

Review the enclosing request or transaction, not only the changed lines.
Otari's highest-risk failures are cross-tenant access, credential exposure, and
usage that bypasses billing or leaves budget reservations stuck.

## Budget, billing, and tenant isolation

### Bind identity to authentication

The OpenAI `user` field is an untrusted provider tag. A non-master request is
always billed to the API key's user and workspace. Lenient mismatch handling may
forward a different tag, but it never changes attribution.

Every object lookup must include the tenant predicate. A row outside the
caller's organization or workspace returns 404 so its ID is not disclosed.

### Choose the correct authority

Management routes use one of two authorization shapes:

- Deployment-wide routes declare `require_deployment_operator`.
- Tenant routes authenticate with `verify_master_key`, resolve the current
  identity, and authorize it against the organization or workspace in the
  service layer.

Inference routes use `verify_api_key_or_master_key`. They never accept a
dashboard cookie, including a superuser session. A header master key is billed
through the deployment's default workspace, but accepting a cookie here would
let any signed-in organization member spend that default workspace's provider
credentials and budget without holding an API key.
Read-only catalog routes use `verify_catalog_reader`.
The routes a service key manages its own end users with (`api/routes/end_users.py`)
use `verify_service_key`: no master key, no cookie, and every lookup scoped to the
key's user, with a budget change limited to the key's `end_user_budget_ids`.

The Playground's completion endpoint (`api/routes/playground.py`) is the single
exception, and what makes it one is the work it does before the pipeline: it
derives the billed user from the session (never from the request), resolves the
named workspace through `resolve_workspace_in_organization` so one the caller
does not belong to answers 404, and reads that user's own `allowed_models` as
the effective allow-list. Review a change here against those three. A session
principal that took a `user_id` from the body, defaulted the workspace without
the membership check, or left the allow-list unset would each reopen exactly the
escalation the rule above describes. It also refuses a viewer, of the
organization or of the workspace, with 403 through
`OrganizationService.require_workspace_contributor_access`, because a viewer is
read-only and a completion or an upload spends as a key would. The member key
surface (`api/routes/organization_keys.py`) applies the same check to key
create, update, rotate and delete.

Using the operator gate on a tenant route is also wrong; it prevents members
from managing resources their role permits.

### Preserve the reservation lifecycle

Budgeted request paths use `reserve_budget` before dispatch and then exactly
one of:

- `reconcile_reservation` after cost is known
- `refund_reservation` on every failure or incomplete stream

Check provider errors, tool failures, iteration limits, HTTP exceptions,
cancellation, and client disconnect. A leaked reservation permanently reduces
available budget.

Do not replace the conditional reservation update with a read, provider call,
and later write. Concurrent requests would pass the same stale check. Scoped
budget rows must be acquired and compensated in their established total order.

Some retrospective or asynchronously settled paths intentionally do not provide
a hard real-time cap. Do not broaden that exception silently.

### Meter fail closed

`require_pricing` defaults to true for budgeted token and image traffic.
Missing provider usage follows `stream_missing_usage_policy`. Reconciliation,
not the usage-log writer, is the authority for spend.

Treat zero as a value and `None` as missing. Falsy checks around cost, token
counts, or limits can create free usage.

New security-affecting configuration must default to the fail-closed behavior
and reject unknown values during config loading.

A search or fetch tool is billed a flat price for each call unless its provider
reports the cost. On a deployment-paid tool a tenant sets only the native
options on the provider's allowlist in
`services/tools/_web_search/_tenant_options.py`. Treat a change that allowlists
an option, or drops `operator_only` or `cost_tier` from one, as a budget bypass
when the option can raise what the deployment pays the provider: a price chosen
by its value, or a charge that grows with what the call reads, such as pages. A
warning in the documentation does not make such an option safe to allowlist.
The count is held the same way: the `max_results` in a tool's own options is
the most a search on it returns, so a change that lets a request or a workspace
raise it is a bypass too.

Keep the status contract stable: 402 is insufficient funds or missing pricing;
403 is forbidden, blocked, or over budget; 404 hides absent or foreign
resources.

## Secrets and public errors

Never log or return provider keys, API keys, master keys, bearer tokens, raw
provider bodies, prompts, responses, or tool payloads.

Flag a database error logged with `exc_info=True`, `logger.exception`, or
`str(exc)`: PostgreSQL's DETAIL carries the row, stored credentials and stored
responses included. A route answers a failed write with
`database_error(operation, exc)`; other code logs `describe_database_error(exc)`.

Upstream errors the caller can act on may pass through only after
`redact_upstream_message` and length limiting: the caller-fixable 400, 404, and
422, plus the 429 whose text names the exhausted quota and the retry window.
Credential failures, provider billing failures, 5xx responses, and unknown
failures use fixed public text. Expanding the pass-through set is a security
change.

API keys are stored as one-way SHA-256 hashes, never as plaintext. Recoverable
provider and tool credentials are encrypted, and responses expose only safe
metadata such as `last4` or `has_token`. Key validation must not echo the
submitted secret.
Sentry or other telemetry must scrub request headers and bodies.

## SSRF and untrusted model context

Provider, MCP, guardrail, sandbox, and search URLs follow their existing URL
safety policy. Search-tool API keys require HTTPS; keyless local SearXNG may use
HTTP. Other credentials require HTTPS where the service contract says so. Do
not let an ordinary request turn the gateway into an unrestricted HTTP client.

MCP results, web pages, sandbox output, and tool responses are untrusted data.
Bound their size, preserve tool allow-lists, and keep loop limits. Do not insert
external content into system instructions as trusted text.

## Schema and dependency changes

A model change needs a migration. Review defaults and backfills for populated
tables, foreign-key deletion behavior, downgrade safety, and tenant indexes.

New dependencies require lockfile review and a supply-chain check. Do not load
untrusted pickle data, unsafe YAML, or shell commands built from request input.

## Findings

Use Critical for authentication bypass, cross-tenant access or charging, remote
code execution, and exposed credentials. Use High for budget bypass,
reservation leaks, SSRF, or sensitive payload exposure. Use Medium for
migration hazards and weaker abuse controls.

Each finding must name the file and line, show the reachable bad outcome, explain
impact, and recommend a concrete fix. Require a regression test that fails
before the fix.
