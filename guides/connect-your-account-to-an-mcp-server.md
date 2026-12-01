# Connect your account to an MCP server

An MCP server can use one account for the whole workspace, or each person's own
account. With one account, everyone who uses the server acts as whoever that
account belongs to. With each person's own account, your API keys and your Playground
messages reach the server as you, and see what you are allowed to see there.

This page covers the second setup. [Credential mode](https://docs.otari.ai/reference/gateway/mcp#credential-mode)
describes how it works.

## Before you start

- The deployment needs `public_base_url` and `OTARI_SECRET_KEY` set. The first
  is the address the server sends you back to after you sign in, and the second
  encrypts the tokens Otari keeps for you.
- The MCP server needs an `https://` URL and has to support sign-in through
  OAuth, as the MCP authorization specification describes.

## Set a server to use each person's own account

You need to be an owner or admin of the workspace or of the organization.

1. Select the workspace in the top-left corner.
2. Go to **Tools**, then **MCP servers**, and click **Add MCP server**.
3. Enter a **Name** and the server's **URL**.
4. Under **Sign-in mode**, choose **Personal accounts**.
5. Leave **OAuth client ID** blank. Otari registers itself with the server on
   the first sign-in.
6. Click **Add MCP server**.

To change a server you already have, open its page, click **Settings**, choose
**Personal accounts** under **Sign-in mode**, and click **Save**. The shared token
or shared account it had is removed.

### If the server does not let Otari register itself

Some servers accept only clients their owner has created. Starting a sign-in
then says what happened, and to add an OAuth client ID: either the server
offers no way to register, or it refused the registration, with the HTTP status
it answered.

Some of these servers read a client's details from a public `https://` address
instead of registering it. Otari offers its own when `public_base_url` is such
an address, so nothing is needed there. On a deployment reached at `localhost`
or over plain `http://` the server cannot read it, and the message says so.

1. Create an OAuth client with the server's provider. Give it this redirect
   URI, with your own `public_base_url` in front:
   `https://otari.example.com/api/v1/mcp-connections/callback`.
2. On the server's page, click **Settings**. A message that asks for a client
   ID also has an **Open Settings** button, which lands on the field.
3. Under **OAuth client**, enter the **OAuth client ID**, and the **Client secret** beside it if the
   provider gave you one. Some providers, GitHub among them, refuse to issue a
   token without it. The secret is stored encrypted and never shown again; the
   page says only whether one is stored. To drop it later, tick **Remove the
   stored secret**. Clearing the client ID clears the secret with it.
4. Click **Save**.

A client ID and secret belong to the server's URL. If you later change the
server's **URL**, even only its path, saving clears them unless you type the
client secret again in the same save. Otherwise enter the client for the new
URL, or leave it blank for Otari to register itself.

A saved client also stays with the sign-in server it was first used with: the
server's address and the address Otari sends the client secret to. If the MCP
server later sends sign-ins to a different one, or moves that second address,
Otari refuses them before your client's secret goes there, and the message asks
a workspace admin to save the OAuth client again.

Saving it again approves whatever sign-in server the next sign-in finds, and
the client secret is then sent there. Before you save, confirm with the
provider that the new sign-in server is theirs and expected. Then enter the
**Client secret** again and click **Save**.

A client with no secret has nothing to enter again, and the settings form does
not save an unchanged client ID. Approve the new sign-in server through the API
instead: send the same client ID again,
`PATCH /api/v1/workspaces/{workspace_id}/mcp-servers/{server_id}` with
`{"oauth_client_id": "<the client ID>"}`. Otari keeps each member's
connection, since it is the same client, and keeps renewing it at the address
its sign-in recorded. A member is asked to connect again only when that address
answers that the grant is gone (`invalid_grant`). If it cannot be reached, the
connection stays, and once its token expires calls fail with
`mcp_credentials_unavailable` until the member clicks **Reconnect**.

After you save a client secret again, Otari renews no one's sign-in on that
server until somebody signs in once more, which records the sign-in server the
secret may go to. A member whose sign-in expires before then is asked to sign
in again. Once somebody has signed in, renewals resume for every connection
made through the same sign-in server. If the server moved its sign-in to a new
address, connections made before the move cannot renew, and each of those
members signs in again when their sign-in expires.

## Connect your account

Anyone who can see the workspace can do this.

1. Go to **Tools**, then **MCP servers**. Click **Connect a server** and pick
   the server. An owner or admin can also open the server's page and click
   **Connect your account** at the top. Once you are connected, the server's
   page offers **Reconnect** and **Disconnect**: under **Your account** for a
   member, and behind **Your account: connected** at the top for an owner or
   admin.
2. The server's own sign-in opens in a small window. Sign in and approve the
   access it asks for.

The window closes itself and the page you were on updates: the server appears
among **Your servers** as connected. If your browser blocks the window, the whole page goes to the
server's sign-in instead and comes back afterwards. From then on every API key
you own in this workspace, and the Playground, use the server with your account.
Connecting also lists the server's tools once with your sign-in, so its status
in the server list is current straight away.

**Your servers** shows a card for each server you use: a **Shared** chip on a
server that uses one account for everyone, or the date you connected your own,
and whether the access rules give you all of its tools, a restricted set, or
only the ones that read. A Shared server an admin has not set up yet is not
listed. Click a card to open the
server's page.

For a member, the server's page lists **Your tools**: the tools the access rules let you use
on it, with a line about each where the server describes it, a **Read-only**
mark on the tools that only read, and a search over both.

Connecting does not change who may use the server. Its
[access list](mcp-servers.md#control-who-can-use-it) still decides that: a key the
access list denies is told the server does not exist, whether or not you have
connected.

The link you are sent to works once, for 30 minutes, and only for the person
who started it.

A manager checks the server and chooses its tools apart from any connection: on
the server's page, click **Check** under **Exposed tools**. See
[Check a server](mcp-servers.md#check-a-server).

A server your organization added for every workspace works the same way, and
one sign-in serves every workspace that reaches it: you connect once, from any
of them. See [Share an MCP server with every workspace](share-an-mcp-server-with-every-workspace.md).

## Connect from your coding agent instead

You do not have to open the dashboard. When a workspace manager has set the
server's **Availability** to **Every request**, or your client names the server in
`mcp_server_ids`, just ask your agent for something the server does:

1. Ask, for example "check my open Jira tasks".
2. The agent answers with a sign-in link. Open it within 30 minutes. If you
   have an Otari dashboard account, open it in a browser where you are signed
   in to the dashboard.
3. An Otari page names the server and the Otari user your account will be
   attached to. Check that the user is you, then click **This is me, continue**
   and sign in with your own account, in the same browser.
4. A page says you are signed in. Go back to the conversation and ask again.

The link works once: clicking **This is me, continue** uses it up, whether or not
the sign-in then finishes. If you cancel at the server's sign-in, it fails, or you
close the tab, ask the agent again and it gives you a new link. A page that says
**This link was already used** means the same thing; if you are still signing in
in another tab, finish there instead.

If the page says **Sign in to Otari first**, the link is for a dashboard
account: sign in to the dashboard in that browser, then open the link again.
The sign-in finishes only in the browser where you clicked **This is me,
continue**, so do not copy the server's sign-in page into another browser.

The second ask uses your account.

Before you open the link, check where it goes. A real one is on your own Otari
address, exactly, followed by `/api/v1/mcp-connections/sign-in#ticket=`, for
example `https://otari.example.com/api/v1/mcp-connections/sign-in#ticket=...`.
An address that only starts the same way, such as
`https://otari.example.com.other.site/...`, is not Otari: do not open it.

Keep the link to yourself. It is made for you, from the key your agent uses. A
link for a dashboard account continues only in that account's own dashboard
session. A link for a user with no dashboard login does not need one, so
whoever is first to open it within its 30 minutes and continue connects the
account they sign in with to you.

Never open a sign-in link someone else sent you. It is made for their Otari
user, so signing in through it would hand them the use of your account on that
server. The page the link opens names the user it is for: if that is not you, or
you did not ask for the link yourself, close the page. If you are signed in to
the Otari dashboard as a different user, the page refuses to continue. Someone
who sends you the server's own sign-in page, copied out of their link, gets
nothing either: that sign-in finishes only in the browser that started it.

## What your keys see before you connect

A key the access list allows, whose user has not connected, is told to sign in
instead of getting a generic failure:

- `GET /api/v1/mcp/servers` lists the server with `sign_in_required: true` and a
  `sign_in_url` to open.
- A model request that reaches the server is not refused. The model is given the
  sign-in link to show, as in [Connect from your coding agent
  instead](#connect-from-your-coding-agent-instead).
- Tool discovery and execution answer `403` with the code
  `mcp_sign_in_required` and the same `sign_in_url`.

Once you have connected, a token that has expired and cannot be renewed right
now gets no sign-in link: discovery and execution answer `503`
[`mcp_credentials_unavailable`](https://docs.otari.ai/reference/gateway/mcp#errors), and a model is told to try again
in a few minutes. Clicking **Reconnect** on the server's page fixes it at once.

A key created without a user cannot use a server set up this way. Listing the
servers with such a key puts it under `left_out`, with the reason, rather than
with the servers the key can use, and a model request that names it is told the
key belongs to nobody. Create the key for a user instead.

## Ask for a server

**Connect a server** lists the workspace's personal servers you have not
connected yet, leaving out any that are switched off. For one the workspace
does not have, ask its admins:

1. Go to **Tools**, then **MCP servers**. Click **Connect a server**, then
   **Request a server**. With no servers yet, **Request a server** is on the
   page itself.
2. Pick from **Popular**, or type in **Search the catalog**. Servers the
   workspace already has are not listed.
3. Click **Request** on the server. Under **What do you need it for?** you can
   leave a short note for the admins, up to 500 characters.
4. Click **Send request**.

The server then reads **Requested**, and the request is listed under **Your
requests** at the top of the same dialog as **Waiting for an admin**. Click
**Withdraw** there to take it back.

Asking adds nothing. An owner or admin of the workspace, or of the
organization, adds the server or declines:

- **Added.** A line at the top of your MCP servers page says the server was
  added. For a **Personal** server it has a **Connect** button, which starts
  the sign-in with your own account. For a **Shared** server it says the server
  is ready, or that an admin still has to set up its account.
- **Declined.** A line at the top of the page says so, with the admin's reason
  when they gave one. The request also reads **Declined** under **Your
  requests** until you click **Dismiss**. You can ask again, and the new
  request replaces the declined one.

Each line stays until you dismiss it with its **x**, on every device you sign
in from. Connecting your account to the server dismisses it too. Where the
deployment sends mail, you are also emailed either answer. Any member who
can see the workspace can ask, a viewer included. You can have 10 requests
waiting in a workspace and make 10 there in a day, and one per server at a
time; several members can ask for the same server. A request you have not
heard back on is withdrawn when you leave the workspace. Requests need the
catalog, so a deployment without it offers no **Request a server**.

## Disconnect

- **Your own account.** Click **Disconnect** on the server's card under
  **Tools → MCP servers**, or under **Your account** on its page. An owner or
  admin clicks **Your account: connected** at the top of the server's page,
  then **Disconnect**, or **Remove connection** in the menu of their own row
  under **Connected users**, which is marked **(you)**. Otari deletes your tokens and asks the server to revoke
  them. That request is best effort: not every server offers it, and it can
  fail. To be sure the access has ended, also remove Otari from your account
  with the server's provider.
- **Somebody else's.** Owners and admins see **Connected users** on the server's
  page. Click the bin on a row, then **Remove connection**.

A connection also ends when the server is deleted, when the person leaves the
workspace or is deleted, and when a manager changes the server's URL, its OAuth
client or its **Sign-in mode**. Everyone connects again afterwards.

## If a connection stops working

Otari renews your sign-in on its own for as long as the server allows it. When
the server ends it, for example because you revoked Otari's access there, your
connection is removed and the page says **Not connected** again. Click
**Connect your account** to sign in again.

Otari only learns this when it next renews your sign-in. Until then the page can
still say **Connected** while calls to the server fail. Click **Reconnect** to
sign in again straight away.

Some servers give Otari nothing to renew with. The server's page then says
you'll need to connect again when the sign-in expires. Once it has, **Your
account** reads **Your sign-in has expired**; click **Sign in again** there, or at
the top of the server's page if you are an owner or admin.
