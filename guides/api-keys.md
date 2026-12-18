# API keys

An API key is the credential an application sends to Otari. Each key belongs to
one workspace and one user, and that decides where its usage and spend land.
Its [scopes](#scopes) decide which endpoints it may call.

Applications send the key as a bearer token. The base URL to use and the other
accepted headers are in [Base URL](https://docs.otari.ai/reference#base-url) and
[Authentication](https://docs.otari.ai/reference#authentication).

To read the dashboard's data from an agent or a script rather than call models,
use an access token instead: see [Read Otari from your agent](read-otari-from-your-agent.md).

## Create a key

1. Open the **API keys** page and click **Create API key**.
2. Enter a **Name** and, optionally, an expiry under **Expires**.
3. Optionally, click **More options** to narrow the models and tools the key can
   use. By default a key inherits your model access, and it can never exceed
   it. A deployment operator also picks the key's owner there; it is the
   operator unless they pick someone else.
4. Click **Create API key**, then copy the key. It is shown once, so store it
   before you close the dialog.

The key is made in the workspace selected in the top-left corner.

A self-hosted deployment can limit how long a key may live. Where the operator
sets `max_api_key_lifetime_days` (see [Configuration](https://docs.otari.ai/self-hosting/configuration)), a new
key needs an expiry no later than that many days after it is made, and the
**Expires** field says which date that is. An edit may move a key's expiry up to
the same date, measured from the key's creation, and cannot clear it. A key made
before the limit with a later expiry may only move it earlier. A key with no
expiry may keep none, or be given one no later than that many days from now, as
a new key may. Renaming a key, or any edit that leaves its expiry as it is,
works on every key. The API refuses any other expiry with 400, naming the
latest one allowed; it never picks a date itself.

**Access**, under **More options**, sets what the key may call: one checkbox
per scope, grouped by area. Models, Tools and MCP are shown; Files, Batches,
Coding agents, Usage, and End users on a service key are under **Advanced
scopes**, which opens by itself on a key that holds one of them. A group's own
box checks or clears the whole group. A new key starts with the Models, Tools
and MCP groups (`inference:run`, `web:search`, `web:fetch`, `code:execute`,
`mcp:read` and `mcp:execute`); the Claude Code plugin's hooks, routing and
telemetry need the **Coding agents** group too. See [Scopes](#scopes). Edit a
key to change its access later.

![The Create API key dialog, with a name filled in.](assets/screenshots/api-keys-create.png)

## Cap a key's spend

An organization owner or admin, or a deployment operator, can give a key a
budget of its own:

- When creating it, set a **Spend limit, in dollars** and how often it resets,
  or pick an existing budget under **Budget** in **More options**.
- On an existing key, choose **Edit…** from its row's menu and pick a budget
  under **Budget (optional)**, or **Custom amount…** with a **Limit (USD)** and
  how often it **Resets**.

The key's owner's budget still applies too. The page's **Budget** column shows
each key's own limit and how often it resets, and the key's row menu shows its
spend this period against it. See [Budgets](budgets.md).

## Keys made by `otari setup`

[`otari setup`](setup-coding-tools.md) asks for a key through the browser, as the
`otari-cli` app. The key appears on the **API keys** page like any app key, named
`Otari CLI (OAuth)` (see [Connect an app with OAuth](https://docs.otari.ai/self-hosting/oauth-apps)). Revoke it
there to disconnect the machine, or run `otari logout`.

- The key holds the limit and lifetime you approved. `otari setup` only suggests
  them, and the approval page lets you change both.
- A key can lower its own limit. `otari limit <usd>` does it straight away, with no
  browser when the key has the `usage:write` scope and the gateway supports it,
  and sets one where there was none. Otherwise it asks for approval in the browser. Raising a limit needs a new
  approval in the browser, and replaces the key.
- When the limit is a budget the key shares with other keys or members, only an
  admin can change it, on the [Budgets](budgets.md) page. Lowering it with
  `otari limit` is refused with exit code 8; raising it goes to browser approval.

## Mismatched `user` fields

A request can name a user (`user` on most routes, `metadata.user_id` on
Messages). By default, an API key only accepts its own user there and refuses
anything else with `403` (`user_mismatch`). A [service key](end-users.md) is not
governed by this check: anyone but its own user names one of its end users.

Some clients fill that field with a value of their own: Claude Code and Junie
do, and so do applications that pass their customers' ids. For those keys, set
**Mismatched `user` field** under **More options** in the key form, or on the edit
form:

| Choice | A request naming another user |
| --- | --- |
| **Use the deployment setting (default)** | Follows the deployment-wide setting, which rejects unless an operator changed it |
| **Always reject (403)** | Rejected, even where the deployment accepts |
| **Always accept** | Accepted, and billed to the key's own user |

On an ordinary key, spend always stays with the key's user, so accepting a
mismatch never lets a key charge someone else. A service key instead bills the
end user it names, on that end user's budget.

An application that passes its own customer ids has two options:

- **Always accept**: every request bills the key's user, under one budget.
- Make the key a [service key](end-users.md): each id becomes an end user with
  its own spend and budget.

Through the API, this is the key's `reject_user_mismatch` field (`null`,
`true` or `false`). Self-hosted deployments can also set it in config.yml; see
[Budgets and API keys in config](https://docs.otari.ai/self-hosting/configuration#budgets-and-api-keys-in-config).

## Regenerate, disable or delete a key

The **API keys** page lists the keys you can manage in the selected workspace,
with each key's state, when it was last used, when it expires, and what it spent
this month. Switch workspaces in the top-left corner to see another workspace's
keys. If no workspace is selected, the page lists all keys available to you.

The page opens on your own active keys. Above the list:

- **My keys** and **All keys** switch between your own keys and every key you
  can read. A deployment operator's **All keys** holds every key in the
  workspace, with an **Owner** column; an organization owner's or admin's adds
  the organization's service keys. A member sees only their own keys, so the
  switch is not shown to them.
- **Search API keys** narrows the list to the keys whose name holds what you
  type.
- The **State** filter shows disabled or expired keys, or every key.

Each key's row has an actions menu, the three dots at its end. The menu first
names the key: its whole fingerprint, where it was made, and the models it may
reach. Then it offers what you may do to it:

- **Edit…** changes its name, expiry, budget, model and tool access, scopes and
  MCP access.
- **Disable** switches the key off; callers get `401` until you **Enable** it
  again. A key an operator switched off can be switched back on only by an
  operator, and a revoked key never.
- **Regenerate…** issues a new secret and keeps the key. The old secret stops
  working immediately. The new one is shown once.
- **See its sessions** opens Sessions on the key's workspace, filtered to the
  key, from the start of this month.
- **Delete…** removes the key permanently, once it is disabled.

A service key's menu also has **End users…** (see [End users](end-users.md)).
Where the deployment lets organizations manage workload identity, an owner's,
an admin's and the operator's menus have **Workload identity…** (see
[Workload identity](https://docs.otari.ai/self-hosting/operations/workload-identity)).

A key declared in a self-hosted deployment's config.yml behaves differently;
see [What config.yml owns](https://docs.otari.ai/self-hosting/configuration#what-configyml-owns).

## How it works

### What a key carries

Besides its user and workspace, a key can have:

- an expiry, and an on/off state
- [scopes](#scopes), which say which endpoints it may call
- a list of allowed models and tools (see
  [Model and search tool access](#model-and-search-tool-access))
- a budget of its own, which applies alongside its owner's
- a budget exemption, set only by an operator
- a choice on [mismatched `user` fields](#mismatched-user-fields)
- whether content-free agent telemetry is captured
- whether it is a [service key](end-users.md), which can bill end users
- application metadata

A budget-exempt key is also exempt from `require_pricing`. Use such keys only
for usage import or other traffic you mean to observe without enforcing.

A backend on Google Cloud, or behind another OpenID Connect issuer, can
authenticate as a key with its platform identity token instead of the secret.
See [Workload identity](https://docs.otari.ai/self-hosting/operations/workload-identity).

### Who manages which keys

- **Owners, admins and members** create and manage their own keys on the
  **API keys** page. A key made there is always billed to whoever made it, and
  is never budget-exempt.
- **Owners and admins** also create the organization's own
  [service keys](end-users.md#2-create-the-service-key).
- **Viewers** can list their keys but cannot create, edit, regenerate or delete
  one. An operator can issue a key to a viewer.
- **Deployment operators** manage every key and choose each key's owner; see
  [Deployment-wide account administration](https://docs.otari.ai/self-hosting/sign-in#deployment-wide-account-administration).

Membership changes switch keys off:

- Removing someone from a workspace or the organization switches off every key
  billed to them there. Only an operator can switch those back on.
- An organization owner or admin is a member of every workspace. Making them a
  member or viewer of the organization switches off, in the same way, every key
  billed to them in the workspaces they were not added to by name.
- Making someone a viewer switches off the keys they made for themselves,
  including one the [setup guide](https://docs.otari.ai/self-hosting/run-the-dashboard#the-setup-guide) gave
  them, and leaves alone keys an operator issued them. Promoted again, they can
  switch their own keys back on.
- Keys made before Otari recorded who made them are left alone on a demotion.
  When you demote someone to viewer, check the keys billed to them.

Overlapping role updates apply these rules to the member's latest committed role.

The key routes are in the [OpenAPI specification](https://github.com/mozilla-ai/otari/blob/33139fa90d81a99459f055517b90cceaa5fa1d9e/docs/public/openapi.json).

### Model and search tool access

**Models.** A new key inherits its user's `allowed_models` unless it sets its
own list. No list allows any model, an empty list allows none, and entries may
use provider wildcards such as `openai:*`. A key can narrow its user's access,
never widen it. An organization's provider key with a custom base URL is named
by its slug rather than its provider (`openai-proxy:gpt-4o`, `openai-proxy:*`),
and an entry on a key in that organization names it the same way: `openai:*`
does not reach it.

An entry may also be a model's catalog id, as `GET /api/v1/models` lists it
(`mistralai/mistral-small-3`). Otari stores it as the `instance:model` selector
of each provider offering the model when the list is saved, and the key's
response shows those selectors. On a key whose user has a list of their own,
it stands for the offerings that list allows, so a user held to `groq:*` gets
the model's Groq offering. A provider that starts offering the model later
is not on the list until you save it again. An entry that is also the legacy
`provider/model` spelling of a model that provider serves (`openai/gpt-4o`)
still means that one offering.

**Search and fetch tools.** These have their own list, `allowed_tools`, which
governs `POST /api/v1/search` and `POST /api/v1/fetch`:

- Entries are search or fetch tool names as the dashboard shows them,
  `builtin_fetch` for Otari's own fetcher, or `*` for every tool.
- A key's list wins over its user's, and may narrow it but never widen it.
- An empty list allows no tool.
- A model wildcard never grants a tool. A search provider can share its name
  with a model provider (DeepSeek does), and `deepseek:*` covers only
  DeepSeek's models.
- The in-loop `otari_web_search` and `otari_web_fetch` tools do not read this
  list.

**Deprecated: tools through the model list.** With no `allowed_tools` on the
key or its user, search access follows the model list instead:

- A key with unrestricted models may run any search or fetch tool.
- A key with a model list may run only the search tools named there in full as
  `<provider>:<tool>` (such as `exa:exa-search`) that its user's list also
  grants. No model list grants a fetch tool.
- Wildcards no longer grant a search tool, and a model list rejects a wildcard
  or partial name under a search-only provider such as `exa:*`.

A later release removes this form, so give keys and users an `allowed_tools`
list. When a user first gets one, each of their keys that has its own model list
and no `allowed_tools` gets the tools it could already run that are also on the
user's new list, so the switch never widens a key. A list sent back unchanged is
not checked again, so a key naming a since-deleted tool can still save an
unrelated change. No search tool may be named `*`.

### Scopes

A key's scopes name the groups of endpoints it may call. A key holds the least
it needs, so a leaked key can do only what its scopes allow, whatever its
owner can do.

| Scope | Lets the key |
| --- | --- |
| `inference:run` | Call models: chat completions, messages, responses, embeddings, moderations, rerank, audio, images, video, and decisions |
| `files:read` | List and download files, attach a stored file to a model request by its `file_id`, stage one into a code run, and resume a held code-execution container, which still holds what earlier runs staged into it |
| `files:write` | Upload and delete files |
| `batches:read` | List batches and read their results |
| `batches:write` | Create and cancel batches |
| `vector-stores:read` | List and read the vector stores the key reaches (shared ones, and its user's private ones) and the files attached to them, and [search](https://docs.otari.ai/reference/gateway/vector-stores#search) them with `files:read` and `inference:run` as well |
| `vector-stores:write` | Create vector stores, change and delete the ones the key reaches, and attach and remove their files. Deleting deletes the chunks in the workspace's vector database |
| `web:search` | Search the web, directly or by declaring a search in a model call |
| `web:fetch` | Fetch a web page, directly or by declaring a fetch in a model call |
| `code:execute` | Run code, directly or by declaring a code run in a model call. Resuming a held container needs `files:read` as well |
| `mcp:read` | List MCP servers and their tools |
| `mcp:execute` | Call MCP tools, directly or during a model call |
| `telemetry:write` | Send OpenTelemetry traces, logs and metrics |
| `agents:write` | Coding-agent hooks and subagent model recommendations |
| `usage:read` | Read its own budget, usage and request records |
| `usage:write` | Report usage it observed elsewhere, and lower its own spending limit |
| `metrics:read` | Scrape `/metrics` where `metrics_require_api_key` is set. Only an operator may grant it, since the metrics cover every organization |
| `end-users:read` | List its end users and their budgets (service keys only) |
| `end-users:write` | Create, move and block its end users (service keys only) |
| `end-users:delete` | Delete its end users and erase their records (service keys only) |

Every key may read the model, tool, price and provider catalogs, whatever its
scopes. No scope lets a key create or manage keys: that takes a dashboard
session or the master key, so revoking a key always ends what it can do.

A key created through the API or the dashboard without naming any scopes gets
`inference:run`, `web:search`, `web:fetch`, `code:execute`, `mcp:read` and
`mcp:execute`: it can call models and tools, and nothing else. (A key declared in the config file has a
[different default](https://docs.otari.ai/self-hosting/configuration#budgets-and-api-keys-in-config).) Name
them in `scopes` when you create the key, through `POST /api/v1/keys` or
`POST /api/v1/organizations/me/keys`:

```json
{"key_name": "pipeline", "scopes": ["inference:run", "files:write", "batches:write", "batches:read"]}
```

`PATCH /api/v1/keys/{key_id}` or `PATCH /api/v1/organizations/me/keys/{key_id}`
replaces a key's scopes. The change applies from the
key's next request, so narrowing a key you suspect has leaked takes effect
without rotating its secret. A key needs at least one scope, and only a service
key may hold the `end-users` scopes.

A request whose key lacks the scope an endpoint needs is refused with `403`,
and the message names the scope, except on the MCP routes, which answer every
refusal with the same fixed `forbidden` error and no challenge. Every other
refusal for a missing scope carries
`WWW-Authenticate: Bearer error="insufficient_scope", scope="<scope>"`
([RFC 6750](https://datatracker.ietf.org/doc/html/rfc6750#section-3.1)), so a
client reads the scope it lacks without parsing the message. A model call that declares a web,
code execution or MCP tool needs that tool's scope too, whoever ends up running
it: naming a provider's own search or code keyword needs the scope as much as
asking Otari to run one, because which of them runs it is the deployment's
answer rather than the caller's. A call that attaches a stored file by its
`file_id` needs `files:read`, and so does resuming a held code-execution
container, because the container still holds what earlier runs staged into it.
A key without `files:read` can still open a fresh container; only resuming an
existing one is refused. The master key holds
every scope. Each operation in the [OpenAPI specification](https://github.com/mozilla-ai/otari/blob/33139fa90d81a99459f055517b90cceaa5fa1d9e/docs/public/openapi.json)
lists the scope it asks of every caller in `x-otari-key-scopes`, empty where
every key may call it. A scope a request needs only for something it asked for,
such as `files:read` for a `file_id` or a container, is named in this page
rather than there, because the extension carries one answer for the whole
operation.

Keys that existed before scopes hold every scope that existed then, so they
keep working; a scope added later is never granted to a key that did not ask
for it.
