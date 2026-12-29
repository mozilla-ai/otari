# Review usage and requests

**Activity**, the page the dashboard opens on, shows what a time window cost and
where the spend went. The per-request log is the **Requests** view of
**Traces**, beside its list of agent sessions (see [Sessions](sessions.md)).

## Activity

Pick the window at the top: **Today**, **Yesterday**, **7D**, **30D**, **3M** or
**6M**; Activity opens on **30D**. Days are your browser's calendar days. **Today**
runs from midnight to now and **Yesterday** is the whole day before it, both
read by the hour; the others are whole days ending with today. On a phone the
same windows are in a select. What Activity shows depends on your role.

An organization owner or admin sees the whole organization, or one workspace
picked beside the window when there is more than one:

- What the window cost, against the same span before it (**Today** against
  yesterday up to the same time of day), with spend per hour or per day.
- **Failures**: the share of requests that failed. On otari.ai, your plan and
  prepaid balance can take its place.
- Billed tokens, and how much of the input was read from cache.
- **People active**: how many members spent anything in the window, and how
  many sessions ran. **See the sessions** opens them, on the workspace Activity
  shows or on all of them.

Owners and admins can [set or change a spending limit](set-a-budget-and-ceiling.md)
from the account menu, then **Settings**, then **Organization** → **Spend &
budgets**. If the organization has
a USD limit across all providers, expand the sidebar and select **Team budget**
to open the same page. Provider-specific limits alone don't show this shortcut.

**Where it went** then breaks the window's spend down by **People**,
**API keys**, **Models**, **Providers**, **Tasks** or **Workspaces** (offered when there is
more than one workspace). Each row shows what it spent, its tokens and its share
of the total; outside **Models**, it also shows its top model, and outside
**Models** and **Providers** the spend limit it works under. The five largest
rows show first, and **Show all** lists the rest. A row opens its sessions over
the same window, a provider's row its requests, and a workspace's row narrows
the table to that workspace's people. A row's menu sets or changes its spend
limit, and a key's row can be opened in **API keys**. **Tasks** lists what
each Git branch cost instead; see [See what each branch cost](receipts.md).

**Providers** names the provider each request went to, or the instance an
operator named, which is the figure to match against each provider's own bill
when your organization brings its own provider keys. Requests that recorded no
provider, such as imported usage that did not name one or requests refused
before a provider was picked, share one **Unknown provider** row, so the rows
still add up to the total.

Anyone else sees only their own requests in the selected workspace: what they
spent, their tokens and their sessions, and the spend limit on them there with
how much of it is left. Where several limits are on them, it is the one closest
to its cap.
**Where it went** breaks their spend down by **API keys**, **Models** or
**Providers**, and a row opens its sessions, or a provider's row its requests.
**Tasks** lists what each of their Git branches cost.
Someone with no active key and no session yet is offered
**Create API key**; someone who may not create keys is told whom to ask.

### Get started

On a gateway with nothing to route to and nothing served yet, Activity opens with
**Get started with Otari**. The operator is offered **Add your first provider**,
an organization owner or admin **Add a provider key**, and anyone else is told
to ask an owner or admin.

## Requests

Open **Traces** and pick **Requests** for the per-request log. Sessions and
Requests share one time range and the model, user, API key and status filters,
which stay in place when you switch between them and are kept in the URL.
**Status** narrows Requests, and Sessions for errors and successes. **Provider** narrows Requests
only, so it stays behind when you switch to Sessions. On Requests, dragging
across the chart narrows the range.

Both views and their filters follow your role in each workspace. As a member or
viewer, you see only your own requests and sessions. As a workspace owner or
admin, you see everyone's in that workspace. Organization owners and admins see
them across the organization. For example, if you manage Engineering and belong
to Design as a member, **All workspaces** shows everyone's requests in
Engineering and only yours in Design.

**People** lists the workspace roster. The same rules apply to spend, tokens,
models, sessions and refusals. **Private** means you cannot see that person's
usage in the selected workspace.

The views follow the workspace selected in the dashboard. A link from Activity opens
them on the workspace Activity showed instead, or on all workspaces, and a
**Workspace** control beside the title says which and changes it. Picking a
workspace in the dashboard's switcher goes back to following it.

Where the deployment offers agent memory, a **Memory providers** tab shows the
calls memory made to providers Otari does not run: how many, what came of them,
how long they took and, at a rate the operator set, what they cost. See
[What calls to a provider cost](memory.md#what-calls-to-a-provider-cost).

## Investigate a fallback or error

Open **Traces**, select a session, and look under **Where the gateway stepped in**. One request can include several attempts. A recovered failure means another provider attempt answered and Otari recorded the request as complete. A provider can answer before the Gateway fails. If the Gateway result is missing or your client did not receive a response, check the client and Gateway logs before retrying.

Select a request to compare the first choice with the provider that answered. A grouped price can show both the cost per request and the total. If any requests are unpriced, the known costs cover only part of the group.

Use **Copy for your agent** to copy the error and suggested next step. Review the text before sharing it. It can include the provider’s message and a link to the trace.

## Find one request

To find one request, open `/requests?request=<id>` with the `Otari-Request-ID`
its response carried. Routed requests share a request group, so the log shows
each model tried and the one that served the response. Imported usage is labeled
by its source and does not use a budget (see
[Import usage from outside Otari](external-usage.md)).

## Ask your agent instead

The same spend, requests and traces are readable from Claude Code, pi or any
other MCP client, so you can ask "what did we spend on each model last week?"
or "why did this request fail?" without leaving your editor. Connect it with an
access token: see [Read Otari from your agent](read-otari-from-your-agent.md).
