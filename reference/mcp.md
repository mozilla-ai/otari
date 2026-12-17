# MCP

Otari lets `/api/v1/chat/completions`, `/api/v1/messages`, and `/api/v1/responses` use
tools exposed by MCP servers.

Add MCP as a top-level request field, not a `tools` entry.

Use either or both of:

- `mcp_servers`: inline MCP server configs the gateway should connect to directly
- `mcp_server_ids`: ids of MCP servers your workspace has configured, or your organization added for every workspace

Otari resolves `mcp_server_ids` first and appends the resulting server configs
to any inline `mcp_servers`, reading the servers the workspace configured on
this gateway.

When the model emits an MCP tool call, Otari:

- executes it
- appends the tool result to the conversation
- calls the model again

The loop stops when the model returns a normal assistant response. Its last
allowed round (the one `max_tool_iterations` names, or an earlier one the
request's budget cannot hold; see [Budget enforcement](budget-enforcement.md#holds-and-settlement))
offers the model none of Otari's tools and tells it to answer from the results
it already has. Your own tools stay on offer in that round. If the model calls
only Otari's tools anyway (on Bedrock, which has to be told of every tool the
conversation already called, it can), Otari does not run them: the round ends as
the answer, with whatever text the model wrote and the calls left out. A round
that also calls one of your tools ends as any round does: Otari runs its own
calls and hands you yours.

That loop is managed MCP. To run the tool loop in your own application instead,
see [Caller-orchestrated MCP](#caller-orchestrated-mcp).

## Inline MCP servers

```json
{
  "model": "anthropic:claude-sonnet-4-6",
  "messages": [{"role": "user", "content": "List open issues in mozilla-ai/otari"}],
  "mcp_servers": [
    {
      "name": "github",
      "url": "https://mcp.example.com/github",
      "authorization_token": "ghp_...",
      "purpose_hint": "Use for repository and issue lookups",
      "allowed_tools": ["list_issues", "get_issue"]
    }
  ]
}
```

- `name`: label for the server
- `url`: streamable HTTP MCP endpoint, reachable from the gateway
- `authorization_token`: optional bearer token; when set, the `url` must use `https://`
- `purpose_hint`: optional hint Otari prepends to the system message to help the model choose the tool
- `allowed_tools`: optional allow-list with three states: omit it or send `null` to expose every listed tool, send `[]` to expose none, or send a non-empty list to expose only those named tools. A name the server does not offer refuses the request with a `400` naming each such name, the server, and the tools the server does offer, even when other names match. A catalog longer than 20 names is counted past the first 20, so the detail stays readable. Otari follows a server's `tools/list` pages, up to 20; a server whose list runs past that or repeats a page cursor is not checked.

## Workspace-scoped servers

Reference servers your workspace has configured by id, instead of inlining
their configs:

```json
{
  "model": "anthropic:claude-sonnet-4-6",
  "messages": [{"role": "user", "content": "Summarize the open PRs"}],
  "mcp_server_ids": ["11111111-1111-1111-1111-111111111111"]
}
```

The workspace is the one your API key belongs to; it is never read from a
header. An id that names no server in that workspace returns `404`, and a
server that is configured but disabled is skipped rather than refusing the
request.

Which stored servers a key reaches, and which of their tools, is each server's
[access list](#server-access). A server that denies the key answers `404` exactly
as an unknown id does, and the tools it may not run are never offered to the
model.

A stored server sends either one token for the whole workspace or each user's
own, as its [credential mode](#credential-mode) says. A request that reaches a
server its user has not signed in to is not refused: the model is given a
[sign-in link](#signing-in-from-the-conversation) to show instead.

A server can also be [attached to every request](#attached-to-every-request), so
a client that never sends `mcp_server_ids`, such as a coding agent, gets it too.

[Caller-orchestrated MCP](#caller-orchestrated-mcp) refers to the same stored
servers by id. It treats a disabled server differently: its endpoints answer
`404` for it, where the managed loop skips it.

### Configuring them

The dashboard manages them under **MCP servers**, which acts on the
workspace the switcher has selected. Everything below is the same thing over the
API.

Manage a workspace's servers with the master key, under
`/api/v1/workspaces/{workspace_id}/mcp-servers`:

```bash
curl -X POST http://localhost:8000/api/v1/workspaces/$WORKSPACE_ID/mcp-servers \
  -H "Otari-Key: $OTARI_MASTER_KEY" \
  -H "Content-Type: application/json" \
  -d '{
        "name": "github",
        "url": "https://mcp.example.com/github",
        "authorization_token": "ghp_...",
        "purpose_hint": "Use for repository and issue lookups",
        "allowed_tools": ["list_issues", "get_issue"]
      }'
```

`GET` lists them, `PATCH /{server_id}` updates one, and `DELETE /{server_id}`
removes it. The list is readable by any member who can see the workspace;
creating, updating, or deleting a server needs an organization owner/admin or
an owner/admin of that workspace.

- The `authorization_token` is encrypted at rest with `OTARI_SECRET_KEY` and is
  never returned. Responses carry `has_token` instead. On a `PATCH`, omit the
  field to leave the stored token alone, send `""` to clear it, or send a value
  to rotate it. A stored token stays with its URL: a `PATCH` that changes
  `url` must send `authorization_token` too, a value or `""`, or switch the
  server to `per_user`, which clears it; otherwise it is refused with `400`
  and nothing is sent to the new address. A new path on the same
  host counts, since a host that routes paths to different tenants would
  otherwise hand the token to another tenant.
- `name` is unique within a workspace; a duplicate is refused with `409`.
- `enabled: false` keeps the row and its token but takes the server out of
  every request that names it.
- The URL is checked for SSRF safety when it is stored and again when a
  request uses it, and must be `https://` when a token is set. A stored URL
  that fails the second check (because the host it resolves to moved) refuses
  the request with a `500`, with the reason in the log only. A URL sent in the
  request body fails with a `400` naming what was wrong with it.
- A workspace may configure up to 50 servers.
- `everyone_tools` (default `["*"]`) is the server's default policy, and
  `read_tools` the tools labeled read. On create, leaving it out (or sending
  `null`) takes the tools the server marks read-only in its first listing. On
  `PATCH`, leaving it out keeps the labels as they are, and only an explicit
  `null` goes back to the server's first-listing hints; see
  [Read tools](#read-tools).
- `GET /{server_id}` reads one server, for any member who can see the workspace.
- `credential_mode` (default `shared`) says whose credential a call carries;
  see [Credential mode](#credential-mode). On a shared server, `shared_account`
  is the account a manager signed in to for everyone, and `needs_setup` is true
  while the server has no credential and asked for one when last reached. On a
  per-user server, `connected_users` is how many users have connected their own
  account; it is null on a shared server and for a caller who may not manage
  the workspace.
- Members who cannot add servers ask for one from the catalog through
  `/api/v1/workspaces/{workspace_id}/mcp-server-requests`: `POST` asks, `GET
  /mine` lists the caller's own waiting requests and the answers they have not
  acknowledged, `POST /{request_id}/acknowledge` records that the caller has
  seen an answer, `DELETE /{request_id}` withdraws one, and for a manager `GET`
  lists everyone waiting, `GET /requesters` lists everyone waiting for one
  server, and `POST /decline` declines. Creating a server at a requested URL
  approves the requests for it; editing an existing server to that URL does
  not, and those requests stay pending. Every list takes `skip` and `limit`: `GET
  /mine` pages the caller's requests (50 by default, at most 100); `GET` pages
  the servers asked for (100 by default and at most), naming the first five
  requesters of each with `requester_count` for how many asked, `count` for
  how many wait in all and `server_count` for how many servers they ask for; and `GET /requesters?catalog_name=...` pages one
  server's requesters (100 by default and at most). See
  [Answer members' requests](https://docs.otari.ai/guides/build/mcp-servers#answer-members-requests).
- `attach_by_default` (default `false`) adds the server to every model request
  from the workspace's keys; see [Attached to every request](#attached-to-every-request).

#### Attached to every request

Claude Code, Pi and most other clients never send `mcp_server_ids`. Set
`attach_by_default: true` on a server and Otari adds it to every chat
completions, Messages and Responses request made with one of the workspace's API
keys, as if the request had named it, and runs its tools in its own loop.

```bash
curl -X PATCH http://localhost:8000/api/v1/workspaces/$WORKSPACE_ID/mcp-servers/$SERVER_ID \
  -H "Otari-Key: $OTARI_MASTER_KEY" \
  -H "Content-Type: application/json" \
  -d '{"attach_by_default": true}'
```

In the dashboard it is the **Every request** choice of **Availability**, on the
server's page and in the form that adds one; the server's row under
**MCP servers** shows it.

- **Other replicas pick it up on their next refresh.** Attaching a server
  applies at once on the replica that served the change; the others refresh
  every 30 seconds. Detaching, switching off or deleting a server takes effect
  everywhere at once.
- **The key needs the `mcp:execute` scope.** A key without it gets no attached
  server and is served as if none were attached. A new key holds it unless its
  creator names scopes without it; see [Scopes](https://docs.otari.ai/guides/control/api-keys#scopes).
- **The access list still decides.** An attached server joins only the requests
  whose key it grants something, with the tools that key holds and under the
  server's `allowed_tools`. A key it denies is left without it, silently. To keep
  one key off an attached server, give that key a rule with no tools.
- **A key with no user gets no per-user server.** An attached per-user server is
  left out for a key that belongs to nobody, rather than offering a sign-in no
  one can complete.
- **It adds to what the request names.** The servers in `mcp_server_ids` come
  first, then the attached ones it did not name. A named server keeps its strict
  answers (`404` for one the key cannot reach); an attached one never refuses a
  request.
- **The client's own tools stay the client's.** A request that declares its own
  tools, as a coding agent does with dozens, keeps them all. A call to one of
  them goes back to the client as before, and where a server's tool has the same
  name as one of the client's, the client's wins and the server's is not offered.
- **A server that is down is left out.** An attached server that cannot be
  reached, does not answer within 10 seconds, whose URL fails its safety check or
  whose stored credential will not decrypt is dropped from that request, with the
  reason in the log, and the request goes on without it. A request's attached
  servers share one budget of 15 seconds for everything they do before the model
  is called: renewing a token, checking the URL and connecting all draw on it. So
  however many hang, and in whichever step, they cost a request 15 seconds at
  most. A server the request named still fails it.
- **A server that keeps failing is skipped for a while.** An attached server
  that times out on its own 10 seconds is recorded as failing in its
  [`health`](#connection-checks), like one that cannot be reached at all. For a
  minute after that, every request on every gateway process leaves it out
  without trying it, so it costs them nothing. The first request after the minute
  tries it again: a failure starts another minute, and an answer brings it back
  at once. A request that names the server still tries it, and so does
  **Check**.
- **Streaming works the same way.** The loop runs gateway tool calls between
  rounds and streams only what the model writes for the user.
- **Loop limits and the bill.** The loop stops after `max_tool_iterations` rounds
  (10 unless the request sets it, at most 25), the same as for a named server.
  Each extra round is an ordinary model call billed to the key and held against
  its budget, so a request that uses an attached server costs what it would have
  cost had the client named it.
- **What it costs on every request.** The server's tool definitions are sent with
  every request from the workspace, so they cost input tokens even when the model
  uses none of them, and Otari connects to the server to list its tools each
  time. The list is not cached, because each request needs its own live session
  to call a tool and a per-user server's list is per user. The definitions go out
  in the order the server lists them, so while that order holds, a provider that
  caches prompts may absorb part of the token cost; how much depends on the
  provider and the rest of the request. Use `allowed_tools` to send only the tools
  people need.
- **Only API keys.** The Playground names the servers it uses, and the master key
  belongs to no workspace, so neither gets attached servers.

#### Credential mode

A server in `shared` mode sends one credential for every caller, so everyone
acts as the account it belongs to. The credential is its `authorization_token`,
or its shared account: a workspace owner or admin starts a sign-in with
`POST /{server_id}/shared-account`, and finishing it stores the account they
signed in to as the server's one credential, renewed as a user's own is and
removed with `DELETE /{server_id}/shared-account`. The account outlives the
manager who signed in: it keeps serving the workspace after they leave, and once
their user is deleted `shared_account.signed_in_by` is `null`. A server holds one of the
two: the sign-in removes a stored token, and setting a token ends the account.
A shared server with neither, whose server answered `401` when last reached,
has `needs_setup: true` and is skipped at resolve as a disabled server is,
rather than failing the requests that name it; a server that answers without a
credential is never skipped. A server in `per_user` mode
holds no shared credential. Each user signs in to it with their own account, and a
request carries the token of the user its API key belongs to.

```bash
curl -X POST http://localhost:8000/api/v1/workspaces/$WORKSPACE_ID/mcp-servers \
  -H "Otari-Key: $OTARI_MASTER_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "drive", "url": "https://mcp.example.com/drive", "credential_mode": "per_user"}'
```

- **Who the user is.** The user an API key belongs to (its `user_id`). In the
  Playground it is the signed-in person, who is the same user their own keys
  belong to. A sign-in made in the dashboard connects the signed-in person's
  own user, so a key can use it only when its `user_id` is that person's:
  create the key through the dashboard's key page for that person, not under
  another user id. A key created without a user belongs to the shared
  `default` user, which is nobody's account: it cannot use a per-user server.
  Listing leaves the server out for it, a model request that names the server
  gets a stand-in saying the key belongs to nobody, and an attached one is left
  out of its requests.
- **How a user signs in.** Through the
  [MCP authorization flow](https://modelcontextprotocol.io/specification/2025-06-18/basic/authorization):
  Otari reads the server's protected-resource metadata and its authorization
  server's metadata, registers itself as a client, and runs the authorization
  code flow with S256 PKCE. Where the authorization server does not register
  clients, or refuses to, and says it reads client ID metadata documents
  (`client_id_metadata_document_supported`), Otari presents its own document,
  served at `<public_base_url>/api/v1/mcp-connections/client-metadata`, as the
  client ID. That needs a public `https://` `public_base_url`. Otherwise set
  `oauth_client_id` (and `oauth_client_secret` if it
  has one) on the server, with
  `<public_base_url>/api/v1/mcp-connections/callback` as the client's redirect
  URI. [Connect your account to an MCP server](https://docs.otari.ai/guides/build/connect-your-account-to-an-mcp-server)
  walks through it in the dashboard. A client secret goes to the token
  endpoint as a form field when the authorization server's metadata lists
  `client_secret_post`, and with HTTP Basic when it lists only
  `client_secret_basic` or lists no method at all.
- **What it needs.** `public_base_url`, because the redirect URI is derived
  from it, `OTARI_SECRET_KEY`, because the tokens are encrypted with it, and an
  `https://` server URL. The authorization server must say it supports S256
  PKCE (`code_challenge_methods_supported`), as the MCP specification requires;
  one that does not is refused. Every URL the server and its authorization
  server publish passes the same SSRF check the server's own URL does.
- **A connection belongs to one user on one server.** A server is a workspace's,
  so the same person signs in once per workspace, and one user's connection is
  never used for another's request.
- **Tokens are renewed for you.** An access token close to its expiry is
  refreshed before the request uses it. When the authorization server ends the
  grant, the connection is removed and the user is asked to sign in again. A
  token the MCP server refuses with a 401, such as one revoked at the provider
  early or one that states no expiry, is renewed once and the call retried
  once; with no refresh token, or a grant the provider ended, the connection is
  removed. A caller-run route then answers `mcp_sign_in_required`, and in a
  completion the model is handed a
  [sign-in link](#signing-in-from-the-conversation) instead.
- **What ends a connection.** The user disconnecting, a manager removing it,
  deleting the server, deleting the user, the user leaving the workspace, and a
  change to the server's URL, its OAuth client ID or its credential mode. A
  new secret for the same client ID is the same client: it ends no connection
  and revokes no token. A sign-in still under way when the URL, the client ID
  or the mode changes is not finished: each one records the URL it was started
  for and is refused when the server's no longer matches. For
  each of these, Otari also asks the authorization server to revoke the
  tokens, best effort and only after the removal has committed; a removal
  that rolls back revokes nothing. One removal asks for at most 500
  connections to be revoked: past that, the rest are removed here without
  being revoked, so a server with more connected users than that needs its
  tokens ended at the provider. The request goes only to the revocation
  endpoint recorded at sign-in: where that is no longer the approved one,
  nothing is sent and the connection is still removed.
- **A new URL drops the server's OAuth client.** A client ID and secret a
  manager entered were entered for the old URL, so any change of `url`, a new
  path on the same host included, clears them, unless the same change enters
  the client again, by its ID or by its secret. Sending the same client ID
  again without the secret keeps the ID but not the secret: the next sign-in
  follows the new URL's metadata, which on a shared host can name another
  tenant's authorization server.
- **A saved OAuth client stays with its sign-in server.** The first sign-in
  through a client a manager saved records the authorization server the MCP
  server named: its issuer, and its token and revocation endpoints, where the
  client's secret is sent. If the MCP server later names another issuer, or the
  same issuer with another of those endpoints, sign-in is refused with
  `mcp_oauth_issuer_changed` (`400`) before the client's secret is sent
  anywhere, until a manager saves the client again: a `PATCH` that sends
  `oauth_client_id` or `oauth_client_secret` clears the record, and the next
  sign-in records the new server. A sign-in already under way when the client
  is saved again is not finished. Until that next sign-in there is no recorded
  server, so a client with a secret renews nothing: existing connections are
  kept, and a member whose token expires in that window is asked to sign in
  again. One sign-in by anyone records the server and renewals resume. A
  client Otari registered itself is registered again with the new server
  instead.
- **A token goes only to the URL it was signed in for.** Each connection, and
  a shared server's account, records the server URL its sign-in was made for.
  A request that resolved the server before a URL edit, and reads a token a
  sign-in made after it, does not send that token to the old URL: it is
  answered as a token that could not be renewed (`503
  mcp_credentials_unavailable` on discovery and execution), and can try again.
- **The access list still comes first.** A key the ACL denies is told the
  server does not exist, whether or not its user has signed in.

A per-user server's connection check never uses a stored connection, the
manager's own included. Checking it starts a sign-in made for that check alone:
its token is used once, for the check, and kept nowhere. Until a manager has
checked it that way, saving the server checks its sign-in setup instead: `health` reports `sign_in_unsupported` for an
authorization server without S256 PKCE and `sign_in_unavailable` for metadata
that could not be read, and stays `null` when the setup is usable.

The routes, under `/api/v1/workspaces/{workspace_id}`, take a dashboard session
or the master key:

| Route | Does | Who |
|---|---|---|
| `POST /mcp-connections/{server_id}` | Starts your sign-in and returns `authorization_url`. Takes an optional `return_to`, a dashboard path to land on afterwards | Any member who can see the workspace |
| `GET /mcp-connections` | Lists your own connections in the workspace | Any member who can see the workspace |
| `DELETE /mcp-connections/{server_id}` | Ends your connection, and asks the authorization server to revoke its tokens | Any member who can see the workspace |
| `GET /mcp-servers/{server_id}/connections` | Lists who is connected, a page at a time (`skip`, `limit`), with the total in `count`: the caller's own connection first, then the rest oldest first | Workspace or organization owners and admins |
| `DELETE /mcp-servers/{server_id}/connections/{user_id}` | Ends one user's connection | Workspace or organization owners and admins |

A sign-in started here is single-use, expires after 30 minutes, and finishes
only for the person who started it. The authorization server redirects the
browser to `<public_base_url>/api/v1/mcp-connections/callback`, which passes
`state` and `code` on to the dashboard and spends nothing. A client other than
the dashboard finishes the sign-in by posting both, as JSON, to
`POST /api/v1/mcp-connections/complete` as the same person, with the
redirect's `iss` when it had one. Since one redirect URI serves every server,
the `iss` (RFC 9207) is what tells their answers apart: one naming another
authorization server is refused, and so is a missing one from a server that
says it always sends it. The comparison is exact, so an `iss` that differs from
the issuer in the server's metadata by a trailing slash is refused too. No route returns a token.

#### Signing in from the conversation

A request whose tool loop reaches a per-user server its user has not signed in
to is not refused. The model gets one stand-in tool for that server,
`sign_in_to_<name>`, whose description says the server exists and needs the
user's own sign-in. When the user asks for something that server does, the model
calls it, and the result carries a link to show:
`<public_base_url>/api/v1/mcp-connections/sign-in#ticket=...`. The ticket sits
after the `#`, which a browser never sends, so the address an access log or a
proxy records is not a working link; the page posts the ticket back itself, and
needs JavaScript for that. The person opens it and gets a plain Otari page that names the server and the Otari user the
account will be attached to, and asks them to continue only if that user is
them. They continue, sign in with their own account, and land on a plain Otari
page that tells them to go back to the conversation. The next request uses the
new connection.

- **The link is minted for the key's own user, and only when the model reaches
  for the server.** Making one stores nothing: it carries the server and the user
  sealed with `OTARI_SECRET_KEY` and works once, for 30 minutes.
- **Opening the link starts nothing.** The page it shows starts the sign-in only
  when the person clicks **This is me, continue**, and only that page can ask:
  a request from another site gets the page again. So a link previewer, a mail
  scanner or another site cannot start a sign-in for someone.
- **Continuing spends the link.** It starts one sign-in, and from then on the
  link opens a page saying it was already used, whether that sign-in finishes,
  fails or is abandoned. Two tabs that continue on one link at the same moment
  start one sign-in between them. A sign-in that could not start at all (the
  server could not be reached, say) leaves the link unspent. For a failed or
  abandoned sign-in the person asks again and the model gets a new link; one
  continued with no dashboard session replaces the sign-in an earlier link
  started and nobody finished. Otari records a hash of each spent link, never the
  link, and deletes the record once the link would have expired anyway.
- **The sign-in finishes only in the browser that continued.** Continuing gives
  that browser a cookie for this one sign-in, and the server's redirect back to
  Otari finishes it only when the same browser brings the cookie back. So the
  server's sign-in address, copied out of one browser and opened in another,
  connects nothing: someone who sends their own link's sign-in page to another
  person cannot get that person's account attached to their own user.
- **A dashboard account needs its own session.** When the link's user is a
  dashboard account, the link continues only in a browser signed in to the
  dashboard as that account, and finishes in the dashboard. Without a session
  the page says to sign in first and open the link again. A session that belongs
  to a different user than the link's is refused. A link for a user with no
  dashboard login (a user that exists only for API keys) needs no session.
- **Treat a link like a short-lived invitation.** For a user with no dashboard
  login, whoever is first to open it and continue connects the account they sign
  in with to that user, so nobody should open a sign-in link someone else sent
  them. It never carries a
  token or the sign-in's state, and the log masks it.
- **Only Otari makes the link.** It always starts with the deployment's own
  `public_base_url`, and the stand-in tool tells the model to show no sign-in
  link that came from anywhere else. A server's name reaches the model with
  anything but letters, digits, spaces, `.`, `_` and `-` replaced by spaces, and
  cut to 64 characters.
- **A key with no user gets no link.** A server it names explicitly gets the
  stand-in, which tells the model the key belongs to nobody and to use a personal
  key. An attached one is simply left out.
- **A token that cannot be renewed right now** gets the same stand-in, telling
  the user to try again shortly and offering a fresh sign-in if it keeps failing.
- **Needs** `public_base_url` and `OTARI_SECRET_KEY`, as any per-user server does.
  Without them the stand-in says the deployment cannot make sign-in links.

A stand-in tool is used rather than a note in the system message because a tool
reaches the model the same way in all three API shapes, sits beside the many
tools a coding agent already sends without rewriting its system prompt, and lets
the link be made only when it is wanted.

#### Connection checks

Creating a server connects to it once, lists its tools, and returns the outcome
as `health`. So does a `PATCH` that changes the URL, the token, the
`credential_mode` or `allowed_tools`, or that ends a shared account (a new
OAuth client ID, for one); other edits leave `health` as it was.
`POST /{server_id}/check` runs the check again on demand, with the same
permissions as an update. A per-user server answers it with `409`: its check
starts with `POST /{server_id}/check/sign-in`, which returns the
`authorization_url` to sign in at.

Real requests keep `health` current after that. Whenever the gateway talks to a
stored server for a request, to list its tools or to call one, it records the
outcome as `health` the way a check does: `checked_at`, `status`, and the tool
list when the request read the server's whole catalog (a server with an
allow-list is listed only as far as the allow-list needs, so its tool list
comes from a check). A sign-in finished through the dashboard or
`POST /api/v1/mcp-connections/complete`, a user's own or a manager's for
everyone, lists the server once and records it the same way; one finished from
a conversation's link with no dashboard session does not. This covers a
shared token, a shared account and any user's own connection,
stores nothing about who asked, and never delays or fails the request. One
server's answers are written at most once every 15 minutes, and the same failure
at most once a minute, unless its status changes; each gateway process runs at most 64 such writes at once: a contact past that
is not recorded. A
user who has not signed in to a per-user server, or whose own token the server
refuses, is not a server failure and records nothing, and neither does a
request turned away because the gateway had no free slot to reach the server
with. A request whose own deadline ends before the server answers records
`timeout`. So `health.checked_at` is
the last contact, and the manual check is for a server no request uses yet.

An organization's per-user server is the exception, because every workspace of
the organization reads its `health`. A member's own sign-in to it lists nothing
and records nothing, so `health` can stay unset after a sign-in that worked. A
later request through that member's connection records whether the server
answered, never the tools it listed: the tool list comes from the organization's
own check. A contact made before the server switched between personal and shared
accounts is not recorded at all.

`health.last_failure` is the most recent contact that got no answer, with
`failed_at`, `error` and `http_status`, and stays on record after the server
answers again. A server that answers within an hour of its last failure reports
`health.status` `degraded` rather than `healthy`, so one that fails on and off
does not read healthy because the latest request happened to get through.

A server that fails its check is still stored. `health.status` is `failing` and
`health.error` names the cause: `unreachable`, `tls_failed`, `timeout`,
`redirected`, `unauthorized` (401), `forbidden` (403), `not_found` (404 or
405), `server_error` (5xx), `http_error` (another status), `not_mcp` (the URL
answered, but not as a streamable HTTP MCP server), `limits_exceeded`,
`unsafe_url`, `credentials_unavailable` (the stored token will not decrypt), or
`connection_failed`. `health.http_status` carries the status where the server
refused with one. A passing check reports `tools`, every tool name the server
offers whatever the allow-list says (up to 200), `tool_count`, the number of
those the allow-list admits, and `missing_allowed_tools`, the allow-listed names
the server does not offer. An `allowed_tools` edit on a server whose `tools`
reached 200 names clears `tool_count`, `tools`, `tool_descriptions` and
`missing_allowed_tools` until the server is listed again.

`POST /check` (on the collection, with no server id) checks connection details
without storing anything, which is what the dashboard's **Test connection**
button calls before a save. It takes `url`, `authorization_token` and
`allowed_tools`, and answers with what `health` would say. Pass `server_id` and
omit `authorization_token` to test with that server's stored token or shared
account; `""` tests with none. A per-user server's `server_id` is refused
with a `400`, since it holds no token to test with. A stored credential is only sent to that
server's own `url`: any other, a new path on the same host included, is refused
with a `400`, so a test cannot carry the credential to another address. An unsafe URL
is refused with the same `400` a create gets.

`health` is `null` until a check has run or a request has reached the server.
`tool_count` is `null` on a healthy server whose only contact was a request that
did not list its tools. After a connection change other than an
`allowed_tools` edit, when every check slot on the gateway was busy, the whole `health` stays `null` until a later check or
request; `POST /{server_id}/check` answers `429` in that case and records
nothing. The value describes the server
as of `health.checked_at`; a request still checks the URL again, and nothing is
skipped because a check once passed.

### Server access

Each stored server has an access list (ACL) that decides which keys reach it and
which of its tools they may run. The dashboard steps are in
[Control who can use it](https://docs.otari.ai/guides/build/mcp-servers#control-who-can-use-it).

An ACL has two parts:

- **Rules**, each for one key or one user. A user's rule covers every key that
  user owns, including keys created later. A rule's `tools` are the tool patterns
  it allows; `[]` denies. The API calls a rule a grant.
- **The default policy**, the server's `everyone_tools`, for every key no rule
  names. `["*"]`, the default, allows every tool; `[]` denies.

A key's rule wins, then its user's rule, then the default policy. There is no
order to manage: "deny by default, allow these keys" and "allow by default,
except this key" are each a policy plus rules.

A tool pattern is one of:

| Pattern | Matches |
|---|---|
| `create_issue` | that tool |
| `*` | every tool |
| `get_*` | every tool whose name starts with `get_` |
| `@read` | the server's read tools |

A `*` anywhere but at the end, or a pattern starting with `@` other than
`@read`, is refused.

The master key is not bound by any ACL. A dashboard session, which is what the
Playground runs as, has no key, so it is bound as its user: the user's rule, else
the default policy. The Playground offers only the servers that user reaches.

#### Read tools

`read_tools` on a server lists the tools labeled read, as exact names. `@read`
stands for exactly that list, so a rule of `["@read"]` keeps meaning "read only"
as the labels change. A tool that is not on it counts as write.

Until a manager edits them, the labels are the server's own, from its first
tool listing: `read_tools` is the tools the server marked with MCP's
`readOnlyHint` the first time its tools were listed, and
`read_tools_from_server` is `true`. They stay as they were then. A tool the
server adds later, or relabels as read-only later, is not read until a manager
labels it, so a server cannot widen `@read` on its own.
`health.read_only_hinted_tools` shows what the latest listing says, for a
manager to compare. Changing the server's `url` clears the kept hints, and the
next listing of the new address sets them. A server whose tools are not known
yet has none, so `@read` allows nothing until a manager's check, or a request
from a caller whose grant reaches the server, lists them. A caller whose only grant is
`@read` cannot list them with its own request: resolution leaves the server
out, or refuses it, before connecting.

On upgrade, a server stored with no labels starts following the server too,
unless its default policy or one of its grants already used `@read`. That one
keeps its empty list, so `@read` there still allows nothing until a manager
edits the labels, and nobody's access grows on upgrade.

A `PATCH` that sets `read_tools`, an empty list included, makes the labels the
manager's: `read_tools_from_server` turns `false` and no later check changes
them. Sending `"read_tools": null` goes back to the hints of the server's first
listing.

A server can mark any tool read-only in that first listing, and until a manager
edits the labels its word decides what `@read` allows. Set the labels yourself
for a server you do not trust to describe its own tools.

#### What a caller sees

- **A denied key cannot tell the server exists.** Every route answers it as it
  would an unknown id: `GET /api/v1/mcp/servers` leaves the server out, a
  completion naming it in `mcp_server_ids` gets a `404`, and discovery and
  execution answer `404 mcp_server_not_found`. To see why a key was turned
  away, use `GET .../access/check` (below).
- **A key the ACL admits, on a per-user server its user has not signed in to,
  is told so, with a link to sign in.** `GET /api/v1/mcp/servers` lists the
  server with `sign_in_required: true` and a `sign_in_url`, a completion that
  reaches it hands the model that link through a stand-in tool, and discovery
  and execution answer `403 mcp_sign_in_required` with the same `sign_in_url`.
  The same holds for a sign-in that ended while a call was renewing its
  token. The link is left out only when Otari cannot make one, with no
  `public_base_url` or `OTARI_SECRET_KEY`; a caller that gets no link tells
  the user to connect the server from the dashboard, then tries again.
  See [Signing in from the conversation](#signing-in-from-the-conversation).
- **A key with no user cannot use a per-user server.** Nobody can sign in for
  it, so no link is made: `GET /api/v1/mcp/servers` lists the server under
  `left_out` with the reason `key_has_no_user` rather than under `servers`, and
  discovery and execution answer `404 mcp_server_not_found`. Connecting the
  server from the dashboard does not change this; use a key that belongs to a
  user.
- **A tool outside the key's rule is never offered to the model.** On
  `POST /api/v1/mcp/execute` it is refused with `403 mcp_tool_not_allowed`.
- **In a completion, the model is told what it may not use.** The server's line in
  the system message names the tools the caller holds and the ones it does not,
  so the model can say the caller lacks access instead of trying. A name that is
  not plain letters, digits, `_`, `.` and `-` is left out, since the server wrote
  it. If the model calls a withheld tool anyway, the call never reaches the server
  or the client: the model gets `[tool error] mcp_tool_not_allowed: ...` and the
  trace records the call as blocked, with the rule that refused it. A tool the
  request declares itself under the same name stays the client's.
- **The server's `allowed_tools` comes first.** A tool it leaves out is
  unreachable whatever a rule says, and a disabled server is unreachable to
  everyone.

Rules name the server by id, so renaming a server keeps them. Deleting the
server, the key or the user deletes them.

#### Servers named in a request

`mcp_servers` in a completion request names a server by URL, which no ACL covers.
A workspace refuses such a request with a `400` (`request_mcp_servers_disallowed`)
unless `request_mcp_servers_allowed` is on, so its ACLs cannot be stepped around.
A new workspace starts with it off; one that existed before ACLs, including the
default workspace an install migrates into, keeps it on. Change it with the
**Allow servers outside this list** switch on the workspace's **MCP servers**
card, or with `PATCH /api/v1/workspaces/{workspace_id}`.

When a server named in `mcp_servers` lists a tool in `allowed_tools` that it does
not offer, the request is refused with a `400`, naming each such name, the
server, and the tools the server does offer (the first 20, then a count), which
is what lets the caller correct a typo. Without it a typo would turn the server
into a silent no-op. The same
list on a stored server is not refused for the caller, since it is workspace
configuration they cannot fix: the server's health reports those names as
`missing_allowed_tools` instead.

The switch also covers asking a provider to dial a server itself: a Responses tool
of `type: "mcp"`, or a Gemini tool with a non-empty `mcp_servers`
(`mcpServers`). The master key may always name servers; a key or a dashboard
session follows the workspace's switch.

#### Managing the ACL

These routes live under `/api/v1/workspaces/{workspace_id}/mcp-servers/{server_id}`
and need an owner or admin of the organization or the workspace:

| Route | Does |
|---|---|
| `PATCH /` with `everyone_tools` | Change the default policy. |
| `GET /access` | List the default policy and every rule, each naming its key (with name, owner and whether it is active) or user. |
| `POST /access/grants` | Give one rule to several `api_key_ids` and `user_ids`. A key or user that has a rule gets this one instead. |
| `PATCH /access/grants/{grant_id}` | Change one rule's `tools`. |
| `DELETE /access/grants/{grant_id}` | Delete one rule; its key or user falls back to the next match. |
| `GET /access/check?api_key_id=&tool=` | Say whether a key may call a tool, and what decided: `key`, `user`, `everyone` (the default policy), `server` (disabled, or the tool is not exposed) or `organization` (the organization's limit for the workspace). |

`GET /api/v1/workspaces/{workspace_id}/mcp-servers/keys/{api_key_id}/access`
answers the other way round: what one key reaches on each of the workspace's
servers, and which rule matched.

A rule's key must belong to the workspace. A rule's user must own a key in it, or
be someone the Playground admits (an active member of the workspace, or an owner
or admin of its organization), so a manager can restrict a member's Playground
before they hold a key; such a user is named by their identity id in lowercase. A
deleted user is refused. A user's rules on a workspace's servers are deleted when
they leave the workspace or its organization, so inviting them again restores
none. A server holds at most 1000 rules, so write a rule for a user rather than
one per key.

#### A workspace's settings on an organization's server

An organization's server is read-only from a workspace, apart from the
workspace's own settings on it. These routes live under the same path and need
an owner or admin of the organization or the workspace:

| Route | Does |
|---|---|
| `PATCH /override` | Change only the fields sent; one left out keeps what is stored. `enabled` is the workspace's switch, `true` or `false`, never `null`. `everyone_tools` and `attach_by_default` take `null` to follow the server's own again. |
| `DELETE /override` | Take all of the workspace's own settings away, so it follows the server's again. |

Both answer the server as the workspace reads it, with its settings under
`in_workspace`, and keep the organization's limit for the workspace. Both are a
`404` for the workspace's own server, which is changed with `PATCH /` instead.
Sending only what changed is what keeps two admins from undoing each other: an
admin who turns the server off and another who changes the default policy both
keep their change.

## Limits and safety

- `mcp_servers` and `mcp_server_ids` may be combined with Otari's built-in tools in one request. [Combining tools](tools.md#combining-tools) describes how, including when a server tool named like a built-in is refused
- `max_tool_iterations` optionally caps the loop; default is `10`, max is `25`. The last round answers rather than calling Otari's tools (see above)
- The model reads at most 100,000 characters of each tool result. A longer result is cut there and ends with a note giving the full length, so the model knows it saw only part. The Messages `mcp_tool_result` activity block carries the same cut text. A text resource the tool embeds counts toward the limit as text; a binary one reaches the model only as its URI, type and size
- `mcp_server_ids` accepts at most 50 ids, which is also the most servers a workspace can have; a repeated id resolves once
- Server names must be unique across everything one request uses, because Otari routes each tool call to its server by name:
  - two `mcp_servers` entries sharing a name: `400` naming it;
  - an `mcp_servers` name colliding with a stored server named in `mcp_server_ids`: `400` with a fixed detail that names neither server (rename or remove the inline entry). A server the workspace attaches to every request under that name is left out of the request instead;
  - two stored servers sharing a name: `500`, with the names in the log
- A URL whose host Otari cannot read is refused as invalid with a `400` before any address check, so an IPv6 host needs brackets (`http://[2400:8901::1]:8787/mcp`) and a port has to be a number
- An MCP server must be on a public address. Loopback (`127.0.0.1`, `localhost`), private, link-local, reserved and other non-public addresses (such as the `100.64.0.0/10` shared range) are refused, and so is a host that does not resolve. A workspace or a caller chooses the URL, not the operator, so the one exception is a host the operator lists exactly in `mcp_private_hosts` on a single-tenant or trusted deployment; link-local and metadata addresses stay refused even then (see [route 2](https://docs.otari.ai/guides/build/connect-a-private-mcp-server#route-2-list-the-host-on-your-own-gateway)). `http://` is also rejected when `authorization_token` is present. To reach a server on a private network, see [Connect an MCP server on a private network](https://docs.otari.ai/guides/build/connect-a-private-mcp-server)
- The address is checked when a server is saved or sent, and again on every connection: Otari resolves the host itself, refuses it unless every address is public, and connects to the address it checked. A name that is re-pointed to an internal address after it was saved reaches nothing. The same holds for a sign-in's discovery and token addresses
- The managed MCP loop follows redirects only when the scheme, host, and port stay the same, or when a default-port `http://` URL upgrades to `https://` on the same host, and each hop is checked again. Caller-orchestrated discovery and execution, connection checks and sign-ins do not follow redirects. Configure the final URL when a managed-loop redirect changes host or port
- MCP connections, and a guardrail entry's own `url`, do not go through `HTTP_PROXY` or `HTTPS_PROXY`, since a proxy would resolve the name again after Otari checked it. A deployment that reaches the internet only through a proxy cannot reach MCP servers

## Messages streaming activity

For streaming `/api/v1/messages` requests with the standard Anthropic header
`anthropic-beta: mcp-client-2025-11-20`, Otari emits server-owned activity
around each gateway-run MCP call. The body form
`betas: ["mcp-client-2025-11-20"]` is also accepted. An `mcp_tool_use` block
starts immediately before execution with an opaque call id, tool and server
names, and parsed input. A matching
`mcp_tool_result` block follows with the result content and `is_error` value.
Each block uses a `content_block_start` / `content_block_stop` pair. Without an
MCP client beta, Otari still runs the call but omits these activity blocks.

The blocks report execution only: Otari runs the call, feeds the result back to
the model, and returns one logical Messages stream. It strips the blocks from
history echoed on later turns and adds no server URL, authorization token, or
headers to them, though a result carries whatever the tool returned. Chat Completions and Responses streams do not carry this
activity.

## Caller-orchestrated MCP

Otari has two alternative MCP integration modes:

- **Managed MCP** is the loop the sections above describe: you send
  `mcp_servers` or `mcp_server_ids` with a completion, and Otari owns the
  model/tool loop.
- **Caller-orchestrated MCP** hands the loop back to your application. Otari
  provides two stored-server endpoints, and your application decides whether a
  proposed call may run:

1. `GET /api/v1/mcp/servers/{mcp_server_id}/tools` returns the tool definitions a
   stored MCP server exposes to the authenticated workspace.
2. Your application exposes those tools to its model or workflow, and applies
   its own authorization policy to whatever gets proposed. That may be a user
   approval prompt, an administrator rule, or trusted read-only
   auto-authorization.
3. `POST /api/v1/mcp/execute` runs one exact authorized call and returns the remote
   server's native MCP result.

**Otari executes a caller-authorized call. It does not verify a user approval
and does not claim to.** The calling application is the authorization boundary
and owns any human approval, argument editing, cancellation, and action history.
What Otari enforces independently is authentication, that the stored server is
one the authenticated workspace may reach, the key's
[access rule](#server-access), the stored tool allowlist, URL safety, and its
own execution bounds.

Between the two requests Otari holds nothing open (no model stream, MCP
session, database session or worker-local state), so your application can pause
for a person for as long as it needs to.

Both endpoints refer to a server by the id it was registered under; there is no
inline server field. Local `stdio` servers are not supported, since a remote
Otari deployment cannot reach a machine-local process.

### Listing the servers a key can reach

```http
GET /api/v1/mcp/servers
Authorization: Bearer <token>
```

```json
{
  "servers": [
    {
      "id": "2c948a61-dc96-4cd8-96bb-8e1434bf424e",
      "name": "github",
      "purpose_hint": "Use for repository and issue lookups",
      "sign_in_required": false
    }
  ],
  "left_out": []
}
```

The enabled stored servers of the key's workspace whose
[access list](#server-access) grants it something, which is what to send in
`mcp_server_ids`. A shared server that `needs_setup` is left out.
`sign_in_required` is true for a
[per-user server](#credential-mode) the key's user has not signed in to yet, and
`sign_in_url` is then a link to the page that starts their sign-in, good once, for 30 minutes.
Making the link stores nothing, so listing costs nothing. A key with no user
cannot sign in, so such a server is not in `servers` for it; `left_out` names it
instead, with `reason` `key_has_no_user` and a sentence in `detail`, so a person
testing with that key sees why. `left_out` is empty for a key that belongs to a
user. The URL and the token are
never returned. A master key has no
workspace and is refused with `404`, as on the other routes of this section; the
route is rate limited and refuses a blocked user as they are.

### Discovery

```http
GET /api/v1/mcp/servers/2c948a61-dc96-4cd8-96bb-8e1434bf424e/tools
Authorization: Bearer <token>
```

```json
{
  "server_id": "2c948a61-dc96-4cd8-96bb-8e1434bf424e",
  "server_revision": "9f2c41ae7b0d4e5c8a13d6f0b27e5c91",
  "tools": [
    {
      "name": "create_issue",
      "description": "Create an issue",
      "input_schema": {"type": "object", "properties": {"title": {"type": "string"}}},
      "annotations": {"readOnlyHint": false}
    }
  ],
  "warnings": []
}
```

Call it when you prepare a run, and reuse the answer for every tool from that
server for the length of the run. Otari keeps each server's own tool listing for
up to five minutes and answers from it, so discovering at the start of every run
opens no connection to the server while the listing is kept:

- The `Age` response header is how many seconds ago Otari last asked the server.
- Send `Cache-Control: no-cache` to have Otari ask the server again, for example
  right after you changed the server's tools yourself. Each Otari replica keeps
  its own listing, so the fresh answer replaces only the copy on the replica
  that served your request; another replica may answer from its own copy for
  up to five minutes.
- An edit to the stored server (its URL, credential or allowlist, everything
  `server_revision` covers) is never answered from a listing kept before it.
- A per-user server's listing is kept per user, read with that user's own token.
- The key's [access rule](#server-access) and the screening below apply on every
  call, not to the kept listing, so two keys sharing a server each see only
  their own tools.

A tool the server itself adds or removes, with no edit in Otari, can therefore
take up to five minutes to appear, or be proposed from the listing after it is
gone; execution then returns the server's own typed error.

Where the stored server has an allowlist, `tools` is its intersection with the
live catalog, so a tool the server added later is not exposed just because it
was listed. Either way, `tools` holds only the tools the key's
[access rule](#server-access) allows. Where it has none, the whole live catalog is returned, the same
meaning the column already carries in the managed loop. An explicit empty
allowlist is a deny-all: `tools` is empty and Otari opens no connection.

The response never contains the server URL, its credential, or an allowlist entry
the live catalog did not return.

`annotations` is the server's own metadata, passed through as untrusted data.
Otari never infers safety from a tool's name or description, and reads
`readOnlyHint` in one place only: from a server's first listing, as the default
for its [read tools](#read-tools) until a manager sets them. Your risk policy is yours.

`tools` is either the complete authorized catalog or absent: a pagination
failure or a discovery ceiling returns `502 mcp_discovery_limit_exceeded` with no
tools at all, never a partial list. The one exception is `warnings`, which names a tool
whose descriptor Otari could not carry, for example a schema that is too large or
one with a `$ref` pointing outside itself:

```json
{"tool_name": "create_issue", "code": "mcp_tool_schema_unsupported"}
```

A tool name outside the 1–256-character execution limit is omitted with
`mcp_tool_name_unsupported`, so every tool returned by discovery can be sent
back to the execution endpoint. The same code omits a name that contains `*`,
`,`, whitespace or a control character, or starts with `@`: an access rule would
read it as a pattern, and the dashboard's allow-list field would split it. A
connection check leaves such a tool out of the tools it lists too.

Otari does not validate an `inputSchema` against a JSON Schema dialect, and never
truncates, rewrites, or drops a keyword. It bounds the size, depth and property
count it will carry, and it refuses a schema that would have to be fetched over
the network to be understood at all. An unknown dialect or vendor keyword survives
the round trip unchanged.

### Execution

```http
POST /api/v1/mcp/execute
Authorization: Bearer <token>
Content-Type: application/json
```

```json
{
  "mcp_server_id": "2c948a61-dc96-4cd8-96bb-8e1434bf424e",
  "tool_name": "create_issue",
  "arguments": {"title": "Approved title", "body": "Approved body"},
  "server_revision": "9f2c41ae7b0d4e5c8a13d6f0b27e5c91",
  "client_execution_id": "6e51b3bc-6f48-4c68-a61e-0786bc80cd67"
}
```

Otari resolves the stored server, applies its allowlist and the key's access
rule to `tool_name`, compares `server_revision`, validates the resolved URL, and then calls that one tool
directly. It never calls `tools/list` here: MCP permits calling a known tool, and
what authorizes the call is the stored allowlist and the authenticated workspace,
not a live catalog.

The successful body is the native MCP result:

```json
{
  "content": [{"type": "text", "text": "Created issue #42"}],
  "structuredContent": {"issue_number": 42},
  "isError": false,
  "resultType": "complete"
}
```

`isError: true` is still an HTTP 200: the server handled the call and
classified the outcome itself. It is a definitive result, not a retry signal.

`server_revision` is the value discovery returned. Persist it with the proposed
call and send it back. It is an opaque revision of the stored server's URL,
credential, enabled state and allowlist, so a configuration change between your
authorization decision and this request is refused with
`409 mcp_server_changed`. It is not an approval credential.

A per-user server's revision does not change when a user signs in again or a
token is renewed, and a shared account's changes only with a new sign-in, not a
renewal. The access list, `everyone_tools` and `read_tools` are not part of it
either: they are checked on every execution, so a rule revoked since discovery
gets the `403` or `404` it would get anyway, not `409 mcp_server_changed`.

It detects Otari-side configuration changes only. A remote server that changes
its own catalog, or a tool's behavior, behind an unchanged URL does not change
it. The calling application is responsible for binding the server id, revision,
remote tool name, and final arguments to its authorization or approval record.

`client_execution_id` is a canonical UUID you generate, for correlation across
your service and Otari. It is not proof of approval and **not an idempotency
key.**

While `trace_capture_enabled` is on, each execution is recorded in the workspace's [sessions](https://docs.otari.ai/guides/observe/sessions) as a
step with one tool span: the tool, its server, whether it ran, and which rule
decided the call (the key's rule, its user's rule, the server's default policy,
or the server's own tool list). A call the rules refuse is recorded too, as a
blocked span, so a manager can see who tried a tool they may not use; that
includes a call to a server the key cannot reach at all, which the caller is
still told does not exist. The
arguments and the result are never recorded here. Send the run's
`Otari-Conversation-Id` header on each call to file it under the agent's
session rather than as a session of its own. Discovery is not recorded.

### Never retry an execution automatically

Repeating a request with the same `client_execution_id` may execute the tool
again. Otari implements no deduplication.

Send exactly one HTTP attempt for `POST /api/v1/mcp/execute`, and make sure nothing
on the path adds attempts of its own: your SDK, your own retry policy, and the
reverse proxies, service meshes and ingress controllers in front of Otari, on
connection resets and 5xx responses alike.

`execution_state` on every error tells you what a retry would mean:

- `not_started`: Otari knows the call was not dispatched. Retrying is as safe as
  your own execution claim allows.
- `outcome_unknown`: dispatch began and no definitive result came back, so the
  tool may have mutated external state. Surface this as indeterminate. Do not
  turn it into an ordinary failure, and do not fall back to executing the call
  yourself.

The boundary is deliberately conservative. Once the transport has begun writing
the `tools/call` request, every timeout, cancellation, protocol error, parse
error, size-limit breach and dropped connection is `outcome_unknown`, even where
the client cannot prove the server received the whole request.

A caller-side network failure that produces no typed Otari response at all is
always indeterminate.

### Errors

Both endpoints share one error body:

```json
{
  "detail": "MCP execution outcome is unknown",
  "code": "mcp_outcome_unknown",
  "execution_state": "outcome_unknown",
  "request_id": "req_..."
}
```

`detail` is a fixed safe message per category; `code` and `execution_state` are
stable enums. `request_id` is an opaque Otari request id, present in every error
body; the `Otari-Request-ID` header carries it on success and failure alike. No error carries a server URL,
a credential, a header, your arguments, a result, or raw
exception text.

| Condition | Status | Code | Execution state |
|---|---:|---|---|
| Invalid request body | 422 | `invalid_request` | `not_started` |
| Authentication failure | 401 | `authentication_failed` | `not_started` |
| API key belongs to another regional deployment | 421 | `misdirected_request` | `not_started` |
| Payment required or insufficient funds | 402 | `payment_required` | `not_started` |
| Authorization refused | 403 | `forbidden` | `not_started` |
| Authenticated request rate exceeded | 429 | `rate_limit_exceeded` | `not_started` |
| Server inaccessible to caller (including one whose ACL denies the key), or disabled | 404 | `mcp_server_not_found` | `not_started` |
| Per-user server the key's user has not signed in to (the body adds `sign_in_url`) | 403 | `mcp_sign_in_required` | `not_started` |
| A per-user or shared-account token has expired and cannot be renewed right now, or was signed in for another server URL than the one stored now | 503 | `mcp_credentials_unavailable` | `not_started` |
| Stored server revision changed | 409 | `mcp_server_changed` | `not_started` |
| Tool absent from stored allowlist, or outside the server's ACL for the key | 403 | `mcp_tool_not_allowed` | `not_started` |
| Unsafe resolved URL | 400 | `unsafe_mcp_url` | `not_started` |
| Authentication refused for any other reason | 502 | `mcp_resolution_failed` | `not_started` |
| Stored credential unavailable | 500 | `mcp_credentials_unavailable` | `not_started` |
| Discovery bound or pagination failure | 502 | `mcp_discovery_limit_exceeded` | `not_started` |
| Discovery admission deadline exceeded | 503 | `mcp_discovery_capacity_unavailable` | `not_started` |
| Execution admission deadline exceeded | 503 | `mcp_capacity_unavailable` | `not_started` |
| Local service temporarily unavailable | 503 | `service_unavailable` | `not_started` |
| Connection or initialization failure | 502 | `mcp_connection_failed` | `not_started` |
| Tool-call deadline exceeded after dispatch | 504 | `mcp_outcome_unknown` | `outcome_unknown` |
| Transport, cancellation, protocol or parse failure after dispatch | 502 | `mcp_outcome_unknown` | `outcome_unknown` |
| Result exceeds the response bound | 502 | `mcp_result_too_large` | `outcome_unknown` |

Only the two capacity codes and `rate_limit_exceeded` carry `Retry-After`. No
other failure advertises an automatic retry.

### Limits

Gateway-owned ceilings, not caller-controlled request fields:

| Scope | Limit | Value |
|---|---|---|
| Request | `tool_name` length | 1 to 256 characters |
| Request | `arguments` encoded size, nesting depth | 256 KiB, depth 32 |
| Discovery | `tools/list` pages followed | 20 |
| Discovery | live descriptors examined | 1,000 |
| Discovery | returned tools, counted after the caller's access list | 200 |
| Discovery | per description / schema / annotations | 4 KiB / 64 KiB at depth 32 / 16 KiB |
| Discovery | properties per schema | 1,000 |
| Discovery | serialized response | 1 MiB |
| Discovery | total request, concurrency, admission wait | 15 s, 4 per process, 5 s |
| Both | connection plus initialization | 5 s |
| Execution | tool call, from dispatch | 30 s |
| Execution | serialized result | 1 MiB |
| Execution | concurrency, admission wait, total request | 8 per process, 5 s, 45 s |

Discovery and execution hold separate concurrency ceilings, so slow or hostile
discovery cannot starve calls an application has already authorized.

The 1 MiB transport ceiling is enforced while each response stream is read, so
chunked JSON and SSE responses cannot bypass it by omitting `Content-Length`.
Otari requests identity encoding and refuses compressed responses before
reading their bodies, preventing a small encoded response from expanding past
the ceiling during decompression. The decoded MCP result is measured again
before it is returned.

Redirects are disabled and never forwarded to the caller. A redirect during
connection or initialization becomes `502 mcp_connection_failed`; after tool
dispatch it becomes `502 mcp_outcome_unknown`. No credential or call data is
sent to the redirect destination.

### Availability

Both endpoints resolve stored servers from the authenticated API key's
workspace; a master-key request holds no workspace of its own and reaches no
stored server, so it gets the `404`.
