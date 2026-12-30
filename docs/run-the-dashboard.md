# Run the dashboard

A self-hosted gateway serves its dashboard at the gateway root. This page covers
what the operator sets up there: the sign-in and encryption keys, the first run,
the Deployment pages, and deployment-wide settings.

Each dashboard page has its own path, such as
`http://localhost:8000/organization/provider-keys`, so a page can be reloaded,
bookmarked and shared. The gateway answers a browser opening any path that is not
one of its own routes with the dashboard, so a reverse proxy in front of it has
to forward every path, not only `/`. A link from an older release, written as
`http://localhost:8000/#/organization/provider-keys`, still works: the dashboard
moves it to the path it names.

## Find a setting

The settings rail has a search field above its groups. On any settings page, `/`
focuses it; with the rail collapsed, `/` first widens the rail and then focuses
the field. Typing replaces the groups with the pages and settings that match,
limited to what the signed-in user can open. Search looks for words written on
the page and a few synonyms, not setting values. Arrow keys move through the
results, Enter opens one, and Escape or the clear button empties the search.

Opening a result goes to its page, scrolls the setting into view, and outlines
it for a moment while the page loads. Leaving Settings clears the search.

The dashboard reads `GET /api/v1/bootstrap` before it renders anything. If the
gateway does not answer (it is down, restarting, or too slow to answer within 8
seconds), the dashboard does not guess what it is connected to. It says the
gateway is unreachable, keeps trying in the background with a growing wait of up
to 30 seconds, tries again at once when the browser comes back online or the tab
is shown again, and offers a **Retry now** button. It opens as soon as an
attempt answers, with no reload. A refusal such as a 404 is not retried on its
own; use **Retry** once the address is fixed. A 401, or a redirect to a
sign-in page from something in front of the gateway such as an access proxy,
asks for a **Reload**, which opens that sign-in; behind a redirect the
dashboard also keeps asking in the background and opens by itself if the
gateway answers. A 403 also offers **Reload**, to sign in again, or ask
whoever runs the gateway for access.

## Sign-in and secrets

| Credential | Purpose |
| --- | --- |
| Master key (`OTARI_MASTER_KEY`) | Authorizes deployment management and signs in the first operator |
| `OTARI_SECRET_KEY` | Encrypts provider and search-tool credentials stored in the database |

If `OTARI_MASTER_KEY` is unset on a new database, Otari generates a master key
and prints it once, inside a setup link:

```text
Otari 1.0.0 is running at http://localhost:8000

Open this link to choose your password and finish setup:

http://localhost:8000/setup#key=otari-mk-...

It is shown only once and carries your master key, so treat it like one.
```

That start prints nothing else unless something needs attention, and holds
its reminders about optional settings left unset until the next start. Later
starts print where Otari runs and where to sign in. `otari serve --log-level
debug` shows every startup line, and the access lines of successful health
probes, which are otherwise left out of the log. A deployment that generated its master key
creates no bootstrap API key (see
[Budgets and API keys in config](configuration.md#budgets-and-api-keys-in-config)); create the
first key in the dashboard.

The key is the part after `key=`. It sits in the link's fragment, which the
browser does not send to the server, and the setup page removes it from the
address bar as soon as it opens. The dashboard exchanges the key for an
HttpOnly session cookie and never stores it in the browser. Save the key if you
will call the management API with it, and treat the link as you would the key.

On SQLite, Otari generates the key that encrypts stored credentials and keeps
it in a file beside the database. On PostgreSQL, set `OTARI_SECRET_KEY` before
saving provider or search-tool credentials in the dashboard:

```bash
otari gen-secret-key
```

Losing the key makes stored credentials undecryptable. See
[Runtime provider management](configuration.md#runtime-provider-management)
for where the key lives and what it protects against. Providers configured in
`config.yml` do not need it.

Opening the setup link and choosing an email address and password claims a new
deployment. A deployment whose operator signed in with the master key instead
is claimed from **Account settings**. Once claimed, the sign-in page asks for
the password instead of the master key, and the setup link leads to the sign-in
page. The master key still works for the management API and can reset the
operator's password, but only the operator's. For a member who forgot theirs,
send a password link from **Accounts** (see
[Deployment-wide account administration](sign-in.md#deployment-wide-account-administration)).
To make another operator the one the master key acts as, see
[Hand over the bootstrap operator](#hand-over-the-bootstrap-operator).

Which sign-in forms the page offers is described in
[Dashboard sessions and identity](sign-in.md#dashboard-sessions-and-identity).

## First-run walkthrough

1. Start Otari. With Docker, keep its data in a named volume, since an
   anonymous volume does not reattach to a new container:

   ```bash
   docker run -v otari:/data -p 127.0.0.1:8000:8000 mzdotai/otari
   ```

2. Open the setup link from the log and choose an email address and password.
   If you set `OTARI_MASTER_KEY` yourself, no link is printed: open the gateway
   root, usually `http://localhost:8000/`, and sign in with that key.
3. On **Welcome to Otari**, enter the **Workspace name** your API keys and
   requests live in, then **Continue**.
4. Choose where models come from. On PostgreSQL the first run needs
   `OTARI_SECRET_KEY` set first: without it, a gateway with no provider opens
   on the dashboard instead.
   - **Connect otari.ai** shows a code to approve on otari.ai, then serves its
     hosted open-weight models. Where `platform_url` is empty it is not
     offered, and the page goes straight to the provider key.
   - **No, I'll bring my own keys** asks for a **Provider** and its **API key**,
     stored by **Add provider**, which turns default pricing on when the
     gateway requires prices.
     **I'll do this later**, on that screen, opens the dashboard with no
     provider. **Activity** shows how to add one; accept **Enable default
     pricing** when it is offered, so its models serve, and the page comes back
     at step 5.
5. On **What will you use Otari for?**, choose **Use Otari in my coding agent**
   or **Use Otari in my product**. The page issues an API key and a command to
   paste, or the settings for your coding tool.
6. Run it. The page says **It worked**, with the model, latency and cost, once
   the request lands, and the request is in **Traces**, in its **Requests**
   view.

A provider with no model-listing endpoint needs its model IDs declared on
**Hosted providers** before the page has a model to call. Later API keys come
from the **API keys** page. With `activation_guide: false` there is no
first-run page: add a provider on **Hosted providers** and create a key on
**API keys**.

The [Self-hosted quickstart](self-hosted-quickstart.md) has a complete request
example.

## Hand over the bootstrap operator

The bootstrap operator is the account the master key acts as (see
[The bootstrap operator](sign-in.md#the-bootstrap-operator)). To give the role to
someone else:

1. Make sure their account is active, has a password and an email address it
   verified by email (not one an organization supplied through a passed-on link), and is not
   blocked. A candidate with no password sets one in **Account settings** first,
   unless they sign in through Google, GitHub or an organization's own
   connection, which cannot be given a password; pick someone else in that case.
   An account that signs in through a provider and already holds a password can
   take the role.
2. On **Accounts**, choose **Make operator** from the menu on their row if they
   are not an operator yet.
3. Signed in as the bootstrap operator, click **Make bootstrap operator** on
   their row, enter your current password, and confirm.

   Or, wherever the master key is at hand, run:

   ```bash
   OTARI_URL=https://otari.example.com OTARI_MASTER_KEY=otari-mk-... \
     otari operator handover grace@example.com
   ```

   The command asks before it acts, and `--yes` skips the question. It refuses
   to send the master key over plain HTTP to any host but this machine.
4. If someone who should no longer reset the new bootstrap operator's password
   holds the master key, rotate it: from the **Gateway** page for a key Otari generated,
   or by changing `OTARI_MASTER_KEY` where you set it.

You stay an operator. The new bootstrap operator can remove that from
**Accounts**.

## The Deployment pages

Open the account menu, choose **Settings**, then expand **Deployment**. Its
pages hold what belongs to the gateway process rather than to an organization:

| Page | What it is | Details |
| --- | --- | --- |
| Gateway | The running configuration, and the Rate limit rules card | [Gateway](#gateway) |
| Accounts | Every account on the deployment | [Deployment-wide account administration](sign-in.md#deployment-wide-account-administration) |
| Hosted providers | The provider keys the deployment serves inference on | [The Hosted providers page](hosted-providers.md#the-hosted-providers-page) |
| Subagent router | The decision models that pick the model a coding agent's subagent runs on | [Subagent router](#subagent-router), [Subagent routers](routing.md#subagent-routers) |
| Deployment budgets | Every budget on the deployment, a tenant's included, and the gateway users assigned to each | [Budgets](budgets.md) |
| Web search | The search and fetch tools the deployment runs for every workspace, and their prices | [Web search and Code execution pricing](#web-search-and-code-execution-pricing) |
| Code execution pricing | The price per successful `otari:code_execution` call | [Web search and Code execution pricing](#web-search-and-code-execution-pricing) |

Only a deployment operator sees Accounts, Hosted providers, Deployment budgets,
Web search and Code execution pricing; anyone else who opens them is told they
are not available.
**Tools > Web search** links an operator to the Web search page.

### Gateway

Gateway shows the effective non-secret configuration and marks which values
change at runtime and which need a restart. The **Rate limit rules** card adds,
edits and removes limits on requests per minute, tokens per minute and requests
in flight. Rules from `config.yml` are listed read-only (see
[Rate limit rules](configuration.md#rate-limit-rules)).

### Subagent router

This page sets the decision models that pick a coding agent's subagent model
when the otari-router plugin for Claude Code, or pi-otari, calls
`POST /api/v1/routing/recommend`. It is the only place the router is set.

Each router has:

- a provider (TypeSafe, OpenRouter or a llama.cpp server), a model and an
  optional API base
- a key, stored encrypted and shown by its last four characters
- the price per million input and output tokens charged to the caller (both 0
  for a free router, such as a local model)

You can add several; one serves at a time. The first one added serves, and the
**Serving** switch moves it. With no router serving, no model is picked. See
[Subagent routers](routing.md#subagent-routers).

### Web search and code execution pricing

**Web search** lists the search tools and the fetch tools (`builtin_fetch`
first), each with its key's last four characters and its price per call. Each
table ends with the `otari:web_search` or `otari:web_fetch` rate, which prices
a call on an organization's own key; `otari:web_search` also prices a search on
the legacy settings. A tool uses its own rate, or one stored under its old
`<provider>:<name>` model key; with neither, it is unpriced.

Open a tool's row for its endpoint, enrichment and options. The menu at the
end of the row offers:

- **Make default**, which makes it the default the model uses.
- **Test**, which runs one search or fetch and reports how many hits or
  characters came back.
- **Edit** and **Remove**, which change a stored tool. A `config.yml` tool,
  `builtin_fetch` and the two `otari:` rates take only a price; a rate from
  `price_per_call` is changed in `config.yml`.

**Add search tool** and **Add fetch tool** ask for a provider, then its key, an
endpoint if it has none of its own, and a price. **More settings** holds the
endpoint, timeout, enrichment and the provider's options, typed from the
provider catalog or written as JSON.

Below the tables, **The model's web tools** turns the model's search off and
sets the calls per request, results per search, reading pages for hits without
text, and running a provider's own web search here. The legacy SearXNG URL and
engines show while they are set, marked deprecated, with how to move them to a
`searxng` search tool (see
[The legacy SearXNG settings](configuration.md#the-legacy-searxng-settings)).

**Code execution pricing** lists `otari:code_execution`.

On both pages, **Edit** sets a rate in dollars per call, in force once saved;
0 makes a tool free. With `require_pricing` on, the page warns while a tool has
no rate, because a request that would run it is refused. See
[Pricing a gateway-run tool](tools.md#pricing-a-gateway-run-tool).

## The first-request page

The dashboard opens on a full page, in place of Activity, until the
organization has served its first successful request. A request from code
counts; a Playground message does not. A workspace added to an organization
already in use opens on Activity instead. For a member the organization is the
workspaces they belong to, so someone added to a new workspace is still shown
the page there.

- **The deployment's operator** is asked to name the workspace and to say
  where models come from (connect otari.ai, or add a provider key). Once the
  gateway has a provider, the page goes on to the first request: a command to
  paste, or a coding agent to point at the gateway, and a receipt when it lands.
  A browser that has been through it, or where the operator chose **I'll do
  this later** on the provider key screen, does not open it on a gateway with no
  provider; adding one on Activity opens it at the first request.
- **An owner or admin of an organization who is not the operator** gets the
  first request on its own, in whichever workspace is selected.
- **A member who may make an API key** gets whose workspace it is, then their
  own API key and first request.
- **A viewer**, and anyone who cannot make an API key, is shown nothing.

The key belongs to whoever asked for it, as a key they made on the
**API keys** page does. Another owner or admin who asks gets a key of their
own, and the first one keeps working. Making someone a viewer, or deactivating
their account, switches their key off. A key that is switched off or has
expired stays that way: asked again, the page issues a new one. No key is
issued to someone whose user an operator deleted.

Where the deployment sets `max_api_key_lifetime_days` (see
[Configuration](configuration.md)), the key expires at that limit, the latest
date it allows, and the page says when. Asking again for a key that still works
gives it a new secret and keeps its expiry.

**I'll do this later** retires the page for that workspace (for a member, for
that member) and lands on the dashboard; it does not come back. Reloading in
the middle resumes where the server and the browser know the place: at the
fork once a provider exists, and at the request steps (the source chosen, the
key already issued). The welcome, provider key and approval screens start again
from the welcome, and a member who reloads at the command sees "You're joining"
once more. A window narrower than 768 pixels is
never shown a command: it offers to continue on a computer, or to chat with the
gateway's models in the Playground.

Set `activation_guide: false` to turn the page off for the deployment.

## Signup and terms

With `open_signup: true`, a new address can create an account with its own
organization, through the signup form or a Google or GitHub sign-in. Someone
signed in who belongs to no organization is offered to create one. Otherwise
the gateway refuses both. The signup form also needs [mail](configuration.md#mail)
to send a verification link; Google and GitHub sign-in do not. Setup for each
sign-in method is in [Sign-in and accounts](sign-in.md).

With `terms_url` set, the signup page, the sign-in page's provider buttons and
the invitation page carry a notice under the button that pressing it accepts
the terms, with a link to them. On the invitation page it belongs to the form
that sets a first password: an existing account accepting an invitation just
signs in, so that page shows none. With `privacy_url` set too, the notice links
the privacy policy beside the terms. A provider sign-in that would create an
account without them stops on the return page, which shows the notice beside a
button that starts the sign-in again.

Mail is optional: when an invitation email does not go out, the inviter gets
the accept link to share. See [Mail](configuration.md#mail).

## Metrics

With `enable_metrics` on, Prometheus metrics are served at `/metrics`. This
needs the `metrics` extra (`pip install gateway[metrics]`). The Docker image
has it; a source install without it refuses to start.

The metrics count every organization's requests, tokens and cost, so a
deployment reachable from outside should set `metrics_require_api_key`. Then
`/metrics` answers only the master key or an API key holding the `metrics:read`
scope. A key holding that scope alone reaches no endpoint that spends, writes or
reads an organization's data; like every key, it can still read the model,
pricing and tool catalogs. Only an operator may grant the scope, and a key's
owner keeps it once granted (including through any federation rule they attach
to the key). Create one with `POST /api/v1/keys` and the master key, or from the
dashboard's API keys page:

```json
{"key_name": "prometheus", "scopes": ["metrics:read"]}
```

and give it to the scraper as a bearer token:

```yaml
scrape_configs:
  - job_name: otari
    authorization:
      credentials: <the key>
    static_configs:
      - targets: ["otari.example.com:8000"]
```

What to watch is under [Watch the connection pool](deployment.md#watch-the-connection-pool),
[Watch providers and refusals](deployment.md#watch-providers-and-refusals) and
[Alert on ingestion](deployment.md#alert-on-ingestion).

## Custom documentation

The dashboard's Docs link opens docs.otari.ai unless `docs_url` names
another site; see [Documentation links](configuration.md#documentation-links).

## Legal pages

`terms_url` and `privacy_url` give the addresses of this deployment's terms of
service and privacy notice. The account menu links each one set; see
[Legal pages](configuration.md#legal-pages).

## Development

The dashboard source is under `web/`, and the Docker image includes the
bundle. From a source checkout, run `make dashboard` for the gateway to serve
it, or `pnpm --dir web dev` for frontend development. See
[web/README.md](../web/README.md).
