# NorthRouter billing overlay

The overlay keeps a prepaid USD balance per Otari organization and gates
deployment-paid requests on it. Payment intake (cards, e-transfers, invoices)
lives in the NorthRouter web service, which credits or reverses funds and
suspends or reactivates organizations through the machine API below.

Install the package into the Otari environment:

```bash
python -m pip install -e overlays/
```

## Configuration

Configure the overlay in the server environment, not `config.yml`:

```bash
OTARI_BOOTSTRAP=northrouter_billing.overlay:register
OTARI_DEPLOYMENT_PAID_JOBS=false
NORTHROUTER_BILLING_SERVICE_TOKEN=...            # required, at least 32 characters
NORTHROUTER_BILLING_SERVICE_TOKEN_PREVIOUS=...   # optional, during a rotation
NORTHROUTER_BILLING_OAUTH_CLIENT_ID=northrouter-billing
NORTHROUTER_ORG_CONCURRENCY_LIMIT=8
NORTHROUTER_MIN_AVAILABLE_USD=1.00
NORTHROUTER_MAX_GRANT_USD=10000
NORTHROUTER_FREE_CREDIT_DEFAULT_EXPIRY_DAYS=365
```

| Variable | Meaning |
| --- | --- |
| `NORTHROUTER_BILLING_SERVICE_TOKEN` | Bearer token the web service authenticates with. Required at startup and at least 32 characters; generate it with `openssl rand -base64 48`. It can credit any amount up to the grant cap, so keep it in a secret store and never log it. |
| `NORTHROUTER_BILLING_SERVICE_TOKEN_PREVIOUS` | A second accepted token, so the service token can rotate without downtime. See [Rotating the service token](#rotating-the-service-token). |
| `NORTHROUTER_BILLING_OAUTH_CLIENT_ID` | The `oauth_apps` client whose keys may read billing for their organization. Unset, only the service token and the master key read. |
| `NORTHROUTER_ORG_CONCURRENCY_LIMIT` | Deployment-paid model calls one organization may have in flight at once. Defaults to 8. |
| `NORTHROUTER_MIN_AVAILABLE_USD` | Balance below which deployment-paid requests are refused with `402 insufficient_funds`. Defaults to 1.00. |
| `NORTHROUTER_MAX_GRANT_USD` | Largest single grant or reversal accepted. Defaults to 10000. |
| `NORTHROUTER_FREE_CREDIT_DEFAULT_EXPIRY_DAYS` | How long a free-credit grant lasts when it names no `expires_at`. Between 1 and 365; defaults to 365. See [Free credit](#free-credit). |

`OTARI_DEPLOYMENT_PAID_JOBS=false` is a core setting, not the overlay's. Leave
it out and the overlay logs a warning at startup: a batch or video job on a
hosted provider is charged only when its results are accounted, so the balance
check cannot bound what one job costs.

### How far a balance can go negative

Requests are admitted on the balance alone and charged when they settle, so
concurrent requests can take an organization below zero. The exposure is about
`NORTHROUTER_ORG_CONCURRENCY_LIMIT` times the most expensive single request,
from a balance at the floor. Direct gateway tool calls (web search, code
execution) take no concurrency slot. Raise the floor or lower the limit if the
models you host cost more per request.

The model's share of a request on a free-tier model never takes the balance
below zero: what free credit and the balance cannot cover is absorbed (see
[Free credit](#free-credit)), so that exposure is a cost to the deployment
rather than a debt.

### Rotating the service token

1. Set `NORTHROUTER_BILLING_SERVICE_TOKEN_PREVIOUS` to the current token and
   `NORTHROUTER_BILLING_SERVICE_TOKEN` to the new one; restart Otari.
2. Switch the web service to the new token.
3. Unset `NORTHROUTER_BILLING_SERVICE_TOKEN_PREVIOUS`; restart Otari.

Grants and status events record which token authorized them (`service`,
`service_previous` or `master`).

## Billing website sign-in

Register the billing website under `oauth_apps` in Otari's `config.yml` with
the client ID matching `NORTHROUTER_BILLING_OAUTH_CLIENT_ID`. The website signs
users in through Otari's PKCE OAuth app flow (`docs/oauth-apps.md`) and
receives a revocable self-service API key. Otari records the issuing app on the
key in a column only the app flow writes; a key a member mints for themselves
is refused even if its `metadata` names the app. Keys issued before that column
existed are refused until the user signs in to the website again.

## Database

Run the overlay's migration chain against the same database Otari uses:

```bash
NORTHROUTER_DATABASE_URL=sqlite+aiosqlite:///./otari.db \
  python -m alembic -c overlays/northrouter_billing/alembic.ini upgrade head
```

For PostgreSQL, set `NORTHROUTER_DATABASE_URL` to Otari's database URL. The
overlay uses its own `nr_alembic_version` table, and autogenerate only ever
compares `nr_*` tables, so it never proposes changes to Otari's schema.

The chain was reset to a single `nr_0001_initial` revision before the overlay
was first deployed. A development database migrated with an earlier revision
needs its `nr_*` tables and `nr_alembic_version` dropped once before
`upgrade head`; `overlays/scripts/reset_dev_db.py` does exactly that (dry run
by default, `--yes` to apply, `nr_*` tables only, never Otari's).

## Route surface

All routes mount under `/api/v1/nr/billing`, gated on the `northrouter_billing`
capability:

| Route | Auth |
| --- | --- |
| `POST /orgs/{organization_id}/grants` | Service token or master key |
| `POST /orgs/{organization_id}/status` | Service token or master key |
| `POST /orgs/{organization_id}/lots/{lot_id}/expire` | Service token or master key |
| `GET /free-tier/models` | Service token or master key |
| `PUT /free-tier/models` | Service token or master key |
| `DELETE /free-tier/models?provider=&model=` | Service token or master key |
| `POST /holds/sweep` | Service token or master key |
| `GET /orgs/{organization_id}/account` | Service token, master key, or the billing app's key of an organization owner/admin |
| `GET /orgs/{organization_id}/ledger?limit=&cursor=` | Service token, master key, or the billing app's key of an organization owner/admin |
| `GET /context` | The billing app's key (any active organization member) or master key |
| `GET /me/account` | Dashboard session of an owner/admin of the active organization |

The master key is accepted only in a header. A dashboard session reaches only
`/me/account`.

### Grants

A grant has a signed decimal USD `amount`, a non-empty `idempotency_key`, a
`reason`, and an optional `source_ref` (the web service's own payment id).
Positive amounts append a `grant`; negative amounts append a `refund` and may
take the balance below zero. The key and ledger update commit together. A
replay returns the original amount, ledger entry and resulting balance without
crediting twice; reusing a key with a different payload is a `409`. Amounts
beyond `NORTHROUTER_MAX_GRANT_USD` either way are a `422`.

The `reason` is shown to the organization's owners and admins in their ledger,
so keep internal notes in `source_ref` or in the web service.

A grant with a `scope` other than `general` (for example `free_tier`) creates a
free-credit lot instead of adding to the balance. It must be positive, may set
an `expires_at` (timezone required; otherwise `NORTHROUTER_FREE_CREDIT_DEFAULT_EXPIRY_DAYS`
from now), and is still capped by `NORTHROUTER_MAX_GRANT_USD`. An `expires_at`
less than one hour or more than one year from now is a `422`, as is one on a
`general` grant; a retry of a grant already made replays even after its expiry
has passed. The lot is keyed on `source_ref`, or on the
idempotency key when there is none: a second grant naming the same `source_ref`
reuses the lot and credits nothing (`granted: false`), and one that disagrees
with it on scope, amount or an explicit expiry is a `409`. The response adds
`scope`, `lot_id` and `expires_at`.

### Status

A status request sets `status` to `active` or `suspended` with a `reason` and
the `effective_at` time the web service made the decision (timezone required,
at most five minutes ahead of Otari's clock). A decision older than the one in
force is recorded and ignored, so a delayed retry cannot undo a newer decision;
the response's `applied` says which happened. Every decision is kept in
`nr_status_events`. A suspended organization is refused by the billing gate.

### Reads

`/account` returns the status, balance, held, available and floor; the service
token and master key also see the suspension reason and when the status took
effect, plus `free_credit` (the unexpired lots with their `id`, `scope`,
`remaining`, `expires_at` and `source_ref`, and their total `balance`),
`ever_used_paid_model` and `categories_used`. `/me/account` adds a
`free_credit` total when the organization has any. Both summaries carry
`nearest_expiry`, the soonest date any lot expires, and `nearest_expiry_amount`,
what expires then; both are `null` when no lot expires. `balance` and
`available` never include free credit.

`/ledger` pages newest first, without hold and release rows: pass
`next_cursor` back as `cursor`. Every row carries its `scope`, `general` for
the balance or the lot scope for free credit. The service token and master key
also see each entry's `ref`.

### Free credit

Free credit is promotional money held apart from the balance, in lots that
each carry their own expiry. It pays only for the models a rule marks
free-tier, and a model no rule names is never free-tier.

`PUT /free-tier/models` takes a `provider`, the provider instance name as
`instance:model` selectors use it (`lan_sovereign`, not its API type), the
exact `model` id on that provider, a `category` (`text`, `vision`,
`embedding`, `audio` or `other`) and an optional `free_tier_scope`. There are
no wildcards, so adding a model never makes it free-tier. A rule for a hosted
provider also covers its regions (`lan_sovereign@ca`), unless a region has a
rule of its own. `GET /free-tier/models` lists every rule.

Signed-in users and API keys see which models are free-tier through Otari's
own model listing: `GET /api/v1/models?free_tier=true` lists the models free
credit can pay for on at least one provider that serves them.

A request on a free-tier model is admitted when the organization holds any
unexpired credit in that scope, or a balance at the floor. Its charge draws
the model's share from the lots soonest-expiring first, then from the balance,
and whatever neither covers is absorbed: it is recorded as a scoped `consume`
whose `ref` ends in `:absorbed` and leaves the balance untouched. Gateway-run
tools (web search, code execution) are paid usage even inside a free-tier
model's request: they need a funded balance to run and are always charged to
it. Lots never fund holds, since a held request's charge is never a free-tier
model's. An organization holding only free credit that calls anything else is
told that free credit only pays for free-tier models.

Lots stack, each with its own expiry, so milestone credit (signing up, a first
API key, a first vision call) and any future monthly allotment are all just
grants. A monthly allotment is a grant whose `source_ref` names the month
(`monthly:{organization_id}:YYYY-MM`) and whose `expires_at` is the month's
end, so a retried or duplicated push lands one lot. The overlay grants nothing
on its own.

To try it, mark a model free-tier, grant an organization some credit, and read
it back (with `NR` as `https://<otari>/api/v1/nr/billing` and `TOKEN` as the
service token):

```bash
curl -X PUT "$NR/free-tier/models" -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"provider": "lan_sovereign", "model": "google/gemma-4-12b", "category": "text", "free_tier_scope": "free_tier"}'

curl -X POST "$NR/orgs/$ORG_ID/grants" -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"amount": "5", "idempotency_key": "signup-'"$ORG_ID"'", "reason": "Welcome credit", "scope": "free_tier"}'

curl "$NR/orgs/$ORG_ID/account" -H "Authorization: Bearer $TOKEN"
```

The organization's members then see the model under
`GET /api/v1/models?free_tier=true`, and `/me/account` shows the credit.

`POST /orgs/{organization_id}/lots/{lot_id}/expire` with a `reason` writes off
what a lot has left, as a scoped `expire` entry whose metadata records the
reason and the principal. Calling it again on a written-off lot writes nothing.
Lots that expire on their own are not yet written off automatically, so
reconciling a scope (grants less `consume` entries carrying a `lot_id`, less
`expire` entries) leaves their remainder unaccounted until a sweep exists.

### Hold sweep

Holds expire after an hour. `POST /holds/sweep` releases up to 500 expired
holds per call and returns `more: true` while more remain; run it on a
schedule.
