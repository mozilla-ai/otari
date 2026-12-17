# Sessions reference

How Otari builds, prices and protects the sessions [Sessions](https://docs.otari.ai/guides/observe/sessions) shows.
A session holds names, ids, timings, token counts, sizes, outcomes and costs. It
records no model or tool output, and no prompt, command or file path unless a
workspace chooses to keep them. Capture is best-effort: it can be turned off, and
spans are dropped when the writer is full (see [Settings](https://docs.otari.ai/self-hosting/operations/trace-storage#settings)).
The same reads are on the API: see [Agent traces](api-reference.md#agent-traces).

## What makes a session

Requests are grouped into one session only when the client names the session.
Otari never guesses from content.

| Signal | Example | Shown as |
| --- | --- | --- |
| The `Otari-Conversation-Id` header | `Otari-Conversation-Id: chat-42` | `client` |
| The `session_label` request field | `"session_label": "chat-42"` | `client` |
| A `session_id` request tag | `"metadata": {"session_id": "chat-42"}` | `client` |
| Claude Code's own session id | `x-claude-code-session-id`, sent on every request (oh-my-pi 18.1.6 and later send it too, on the Anthropic API; earlier versions only when signed in with Claude Code) | `harness` |
| opencode's own session id | `x-opencode-session-id`, sent on every request | `harness` |
| Amp's own thread id | `x-amp-thread-id`, sent on every request | `harness` |
| goose's own session id | `agent-session-id`, sent on every request | `harness` |
| DeepSeek Harness's own session id | `x-deepseek-harness-session-id`, sent on every request of its DeepSeek provider | `harness` |
| Codex's own session id | `thread-id`, or `session-id` without one, when `originator` or `User-Agent` starts with `codex` | `harness` |
| Kilo Code's own session id | `x-session-id`, when `User-Agent` starts with `Kilo-Code/` or `kilo/` | `harness` |
| Crush's own session id | `x-session-id`, when `User-Agent` starts with `Charm-Crush/` | `harness` |
| pi's own session id | `session-id`, else `session_id`, `x-session-affinity` or `x-session-id`, when `User-Agent` starts with `pi/` | `harness` |
| Roo Code's own task id | `session_id`, when `originator` is `roo-code` or `User-Agent` starts with `roo-code/` | `harness` |
| Mistral Vibe's root session id | `x-affinity`, when `User-Agent` starts with `Mistral-Vibe/` or `mistral-client-python/Mistral-Vibe/` | `harness` |
| OpenClaw's own session id | `session_id`, else `x-session-affinity`, when `originator` is `openclaw` or `User-Agent` starts with `openclaw/` | `harness` |
| oh-my-pi's own session id | `x-session-id`, sent from version 19.2.0 on the APIs other than Anthropic's, when `User-Agent` starts with `omp/` | `harness` |
| A LiteLLM session id, which OpenHands sends | `x-litellm-session-id` | `harness` |
| A Claude Code span's session | `session.id` on an exported span | `otlp` |
| An OTLP span's Claude session | `anthropic.session.id` on an exported span | `otlp` |
| An OTLP span's conversation | `gen_ai.conversation.id` on an exported span | `otlp` |
| An OTLP span's Otari label | `otari.user_session_label`, else `otari.session_label`, on an exported span | `otlp` |

- A request that names no session is a trace of its own.
- The harness a session shows comes from its `User-Agent` mark first, then from
  the harness that owns its session header, then from the `User-Agent`'s product
  name. So oh-my-pi (`omp/`) shows as itself while sending Claude Code's header,
  and a client that names only its product is shown by it: `HermesAgent/`,
  `kimi-code-cli/`, `QwenCode/`, `GitHubCopilotChat/`, `Zed/` and `curl/` show as
  `hermes-agent`, `kimi-code`, `qwen-code`, `github-copilot`, `zed` and `curl`.
- An SDK is shown by its own name, whichever of its clients sent the request:
  `AsyncOpenAI/Python` and `AzureOpenAI/Python` show as `openai`, and
  `AnthropicBedrock/Python` as `anthropic`. Otari's own clients (`otari-python`,
  `otari-ts`, `otari-go`, `otari-rust`, `otari-vscode`, `otari-cli` and the
  Playground) show the Otari logo beside their name in Traces. Any other client
  named `otari-…` does not.
- A session also records the client's language and version, from the request
  that opened it. The language comes from the SDK's own header
  (`x-stainless-lang`, `x-fern-language`), else from the `User-Agent`: a
  language it names (`OpenAI/Python`, `OpenAPI-Generator/1.0.0/python`,
  `node/24.11.0`) or an HTTP library that implies one (`python-httpx`,
  `python-requests`, `aiohttp`, `node`, `axios`, `Go-http-client`, `okhttp`).
  JavaScript covers TypeScript, which no header tells apart. A `User-Agent` that
  implies no language, such as `curl/8.7.1`, leaves it to the SDK header, and a
  request with neither has no language. The version is the one the `User-Agent`
  gives the client, kept only when the `User-Agent` is the harness's own: a
  proxy's version never lands on a harness its session header names, and an
  SDK's package-version header is not read.
- When a request carries more than one signal, the first row in the table wins.
- An exported span that names no session joins its nearest ancestor's session,
  then the session another span in its OTel trace names (within the same export),
  and otherwise is grouped by its OTel trace.
- Mistral Vibe gives a subagent its root session's id, so a subagent's task
  reads as a new turn of that session.
- A Claude Code session routed through Otari and the spans exported for it land
  on one trace, because they share an id. Its source is whichever reached Otari
  first, so filtering by `harness` or `otlp` alone can miss it.
- A session belongs to the user whose API key sent it. Two people using the same
  label get two sessions, and a session never crosses workspaces.
- An OTLP label, `otari.user_session_label` or `otari.session_label`, is kept only
  when it is identifier-shaped: letters, digits, and `. _ : / -`, up to 256
  characters. A label with a space or any other character is dropped, and the
  span's usage is still recorded.

Usage groups spend by the same sessions: a request's usage row records its
session's trace id as `source_label`, so a session in one view finds its match in
the other. A request with no session reads as "(no session)".

## Agents that send a session id when asked

Some harnesses keep their session id to themselves until it is turned on, and
send no `User-Agent` of their own to an endpoint they do not know. Set both on
the provider that points at Otari.

**Hermes Agent.** On the provider entry, `session_affinity_header` names the
header that carries the conversation id, and `extra_headers` sets the
`User-Agent`. A subagent shares its parent's id.

```yaml
providers:
  otari:
    api: https://api.otari.ai/api/v1
    key_env: OTARI_API_KEY
    session_affinity_header: x-litellm-session-id
    extra_headers:
      User-Agent: HermesAgent/1.0
```

**OpenClaw.** Turn on `compat.sendSessionAffinityHeaders` on the model, and set
`User-Agent: openclaw/1.0` in the provider's `headers`. OpenClaw then sends its
session id on the Chat Completions API, unless prompt caching is off for the
model. A subagent gets an id of its own.

Kimi Code, Qwen Code, Zed and GitHub Copilot Chat name themselves in
`User-Agent` but send no session header to Otari, so each of their requests is a
trace of its own unless the client adds `Otari-Conversation-Id`.

## Grouping your own agent's requests

The harnesses in the table above are recognized automatically. For your own agent:

1. **Send one `Otari-Conversation-Id` on every request of a run**, including the
   follow-ups that return tool results, and retries. A request without it starts
   a new trace. The header leaves `session_label` free for reporting spend.
2. **Give each run its own id.** A reused id starts a new trace anyway once the
   session reaches its maximum age (90 days by default, see
   [Settings](https://docs.otari.ai/self-hosting/operations/trace-storage#settings)).
3. **Give each subagent its own id.** Otherwise its task reads as a new turn of
   the parent's session.
4. **Name your agent in `User-Agent`.** The first product token is shown as the
   session's harness: `my-agent/1.4.0` shows `my-agent`. An SDK's default shows
   the SDK's name.

The id is any string up to 512 characters. When it looks like an identifier (up
to 128 letters, digits and `_ . : / @ + -`, and not like an email address, a file
path or a credential), it is also stored as the session's name and is
searchable. Any other value only feeds the trace id and is not stored.

Turns and client-run tools need nothing extra when the request carries the
conversation as usual: the user's message last when a turn starts, and tool
results last, with the call ids the model gave them. A Responses request that
continues with `previous_response_id` carries only new items, so its tools are
recorded without a name.

## Turns, steps and tools

- A **step** is one request to the gateway, named for its endpoint, such as
  `/v1/chat/completions`. Each retry is its own step, with its own cost.
- A **turn** starts at a step whose last input is the user's text, and includes
  the steps that hand tool results back. A turn is **failed** when its last step
  failed, **incomplete** when the response was cut off, **active** while the
  session was busy in the last ten minutes, and **completed** otherwise. A failed
  attempt that a fallback recovered does not fail the turn.
- **Tools the gateway runs** (web search, web fetch, code execution, MCP tools)
  are timed as they run. An MCP tool called through
  [caller-orchestrated MCP](mcp.md#execution) also names the access rule that
  allowed or refused it. A failed call records why as its error class (a
  failure tag or an exception class, never a message), with the upstream HTTP
  status and the provider it reached where known. A caller-orchestrated call
  that raises before the server answers the tool records no such type, status or
  provider, so its error class is the plain `tool_error` instead.
- **Tools the client runs** (a shell, a file read) are recorded from the request
  that carries their result: name, whether it returned an error, and when. Their
  duration is approximate.

### Provider-run web search

Anthropic's native web searches appear for requests made through the Messages
and Chat Completions endpoints, and for Responses requests to Anthropic, which
Otari serves as chat completions. These nodes appear only when Anthropic runs
the search. To request provider-run search on Chat Completions or Responses,
send Anthropic's dated `web_search_<date>` declaration with
`Otari-Web-Search: provider`. Interception must be off; `Otari-Web-Search: auto`
selects gateway-run search on these two paths when a gateway search backend is
configured. Without one, Otari forwards the declaration to Anthropic.

OpenAI searches appear on Responses requests and on Messages requests served
through the [Responses API bridge](https://docs.otari.ai/self-hosting/configuration#messages-through-the-responses-api).
Only identified calls in the provider's original response create nodes; tool
declarations, citations, and usage counters do not.

Each invocation is one `web_search` node, marked `provider-run`, under the model
attempt that made it. Its input, where the request keeps content, is a JSON
object naming the action and what it was given, the same for both providers:
`{"type": "search", "query": "..."}` for a search, and for OpenAI also
`{"type": "search", "queries": [...]}` or `{"type": "open_page", "url": "..."}`. Retries and fallback attempts keep their own searches.
Searches in later gateway-tool rounds stay under the same model request, in
first-observed order.

The provider does not report invocation timing. These nodes say `Timing
unavailable`, have no timeline bar, and add nothing to measured activity,
duration, or critical-path time. Their order does not imply execution order.
A recognized successful result, including an empty one, is successful; an
explicit search failure is an error; an unfinished or inconclusive call has an
unknown outcome. Search errors count as tool errors but do not alone fail a
turn or session.

These nodes count toward tool totals, not new charges. Provider search charges
stay with the model request's usage; budgets, token counts, and tool-cost
estimates are unchanged. A visible search count can differ from a provider's
billing counter. Calls without usable identity are not shown, and trace limits
drop native observations before measured spans.

Search queries and page-opening URLs follow the existing
[content controls](https://docs.otari.ai/guides/observe/sessions#keep-what-a-session-was-about). Source titles,
URLs, and page age also require keeping tool output. Content remains encrypted,
private, shareable, and erasable under the same access rules as other tool
content. Only bounded normalized fields are kept, never opaque provider search
payloads such as Anthropic's `encrypted_content`.

### Provider-run web fetch

Anthropic's native web fetches appear for requests made through the Messages
and Chat Completions endpoints, and for Responses requests to Anthropic, which
Otari serves as chat completions. These nodes appear only when Anthropic runs
the fetch: send Anthropic's dated `web_fetch_<date>` declaration with
`Otari-Web-Fetch: provider`. A fetch Otari runs is a timed tool span instead,
never also a `provider-run` node.

Each fetch is one `web_fetch` node, marked `provider-run`, under the model
attempt that made it, with the same timing, ordering, and outcome rules as a
[provider-run search](#provider-run-web-search). A fetch error reports
Anthropic's error code, such as `url_not_accessible`. Where the request keeps
content, its input is `{"type": "fetch", "url": "..."}`; keeping tool output
also adds the fetched page's URL, title, and retrieval time. The fetched page's
text is never kept.

Anthropic charges no fee for a fetch beyond tokens, so a `web_fetch` node shows
no charge and the model request's search charges are unchanged.

### Provider-run code execution

Code that Anthropic runs in its own sandbox appears for Anthropic's dated
`code_execution_<date>` declaration on Messages, Chat Completions, and
Responses. Code that OpenAI runs appears for `code_interpreter` on the
Responses endpoint. These nodes appear only when the provider runs the code:
the [code-execution executor](tools.md#code-execution-executor) decides who
does. Under `auto`, Otari forwards Anthropic's declaration on Messages. On
Chat Completions and Responses, it forwards the declaration only when no
sandbox is configured. To request forwarding on either endpoint, send
`Otari-Code-Execution: provider` if the workspace has not pinned an executor.
Code Otari runs in its own sandbox is a timed tool span instead, never also a
`provider-run` node.

Each call is one node marked `provider-run` under the model attempt that made
it, with the same timing, ordering, and outcome rules as a
[provider-run search](#provider-run-web-search). Anthropic names each call
`bash_code_execution` (a shell command) or `text_editor_code_execution` (a file
viewed, created, or edited), or `code_execution` (Python) for
`code_execution_20250522`; OpenAI's is a `code_interpreter` node. An
Anthropic error reports its error code, such as `unavailable` or
`file_not_found`; a failed OpenAI call is an error with no code.

Where the request keeps content, the input is the code or command:
`{"type": "bash", "command": "..."}`, `{"type": "text_editor", "command":
"create", "path": "...", "file_text": "..."}`, or `{"type": "python", "code":
"..."}`. Keeping tool output also adds the result: the return code, stderr, and
stdout of a command, what an editor command reported, or OpenAI's logs and
image URLs. Anthropic's encrypted stdout is never kept, and OpenAI includes
outputs only when the request asks for `code_interpreter_call.outputs`. Input
and output each stay within the trace content limit of 4,000 characters; a
longer stdout, file, or log is cut from its end, so the result keeps its
beginning. Produced file IDs and container IDs are never kept.

These nodes show no charge: the provider bills a container session, not a run.
The model request lists the session under **Tool charges**, labeled
`<provider>:code_execution` with its sessions marked as estimated, or as not
priced where no price applies
([Code a provider runs itself](tools.md#code-a-provider-runs-itself)).

### Search charge

A `web_search` node can show what Otari charged for that one search: `search
$0.01` on its row, and **Search charge** in its details. A search Otari ran and
a search the provider ran both can. The figure is the per-search rate of the
charge line on its model request's usage, not a share of a total. It is never
added to a span, turn, or session cost, and never to a tool-cost estimate,
because the model request's cost already includes it. The model request lists
its web search charges under **Tool charges**, with each line's searches and
cost, beside any container sessions its provider ran code in.

A node shows a figure only when all of these hold:

- The search succeeded. A failed or inconclusive search is not billed.
- Every search on its charge line was priced at one rate. A line that includes a
  cost the search provider reported, or backends at different rates under one
  label, shows its total on the model request and no figure on its nodes.
- The provider bills each search. Gemini 2.5 and earlier bill once per grounded
  request, however many searches ran, so the model request shows that one
  charge and no node shows a figure.
- The line charged something. An unpriced search shows nothing, never `$0.00`.

OpenAI nodes show no figure: OpenAI does not bill a call that only opens or
reads a page, and a node does not record which action it took. The model
request shows the line's searches and cost. A search Otari ran shows the rate of
the search backend it ran on; pages read to enrich its results are a separate
fetch charge, not part of the figure. Requests settled before this feature show
no figure.

## Sessions and failures

A session's error count includes every error a fallback did not recover: failed
requests and provider calls, guardrail failures, failed MCP connections, and tool
errors.

A session counts as **failed** only when one of those errors is not a tool's. A
tool error, such as a missing file or an empty search, goes back to the model,
which usually carries on. An MCP tool that answers with an error, or fails in
transport, counts as a tool error; a failed connection to the MCP server fails
the session. The error count and the error filter still include tool errors.

## At a glance

Before you pick a span, a session's panel opens on **At a glance**: how long the
session took and what it cost, each split into parts, then what filled the
model's context window, then the gates its hooks ran and what they decided.

- **Time** splits the session into model requests, hooks, running tools, waiting
  for you to approve a call, and idle time between turns. Long idle time is drawn
  shorter, marked `//`, with the true figure beside it.
- **Cost** splits the total by meter (fresh input, output, cache reads, cache
  writes) when requests were priced by the token, and shows what the cache saved.
  Requests priced whole, as a routed request is, have no split. A session with
  nothing priced says so rather than showing $0.00.
- **Cost by tool** estimates what each tool's calls cost, with a subagent's calls
  listed under the call that ran it. Use it before moving a tool's work, or a
  subagent, to a smaller model.

A tool call's cost is an estimate, marked `≈`, because providers bill requests,
not tool calls. It adds up the tool's share of the output that called it, how
much its result grew the next request's context, and the cost of re-reading that
result on later requests until the context is compacted. Calls made together
share the estimate equally. A subagent's own requests are counted exactly.

## The context map

The context map shows what fills the model's context window, as blocks sized by
tokens, with the unused part as **Free**. It reads the session's last model
request, and also names the fullest request when that was an earlier one. Hover,
focus or tap a block to see its tokens and share of the window. The window is
the one the model's vLLM or SGLang server reports, where it does, and
models.dev's otherwise (see [Models](models.md)).

- **Every request** is split into cache reads, cache writes and fresh input.
- **A request Otari served itself** is also split into system prompt, tool
  definitions, files, messages and tool results. That split is an estimate
  (Otari counts characters, then scales them to the exact token count), and the
  map says so. An image, audio clip or document counts as about 1,000 tokens.

When the model is not in the catalog, the window size is unknown and the map
shows no free space. To build the estimate a span stores eight numbers, never
text, as `otari.context.*` attributes (characters per part, tool count and
message count).

## Instrumented agents

An agent that exports OpenTelemetry spans to Otari (see
[Import usage from outside Otari](https://docs.otari.ai/guides/observe/external-usage#opentelemetry)) has its spans kept on
the trace of the exporting key's user, with the span tree it sent, within the
limits under [Settings](https://docs.otari.ai/self-hosting/operations/trace-storage#settings). Its sessions are grouped by
the OTLP attributes in [What makes a session](#what-makes-a-session). Span names
and attribute values are kept only when they look like identifiers.

Each model request a span reports is priced like imported usage and counted in
the session's cost. When two instrumentations report the same request (the same
`gen_ai.response.id`), both spans are kept but the cost counts once. Exported
spans keep their `otel_trace_id` and `otel_span_id`, so you can join them to the
same trace in another backend.

### Claude Code without routing

Claude Code can export its own spans, so a session is traced without routing
its model traffic through Otari. Set it up with
[Send Claude Code sessions to Otari](https://docs.otari.ai/guides/integrations/claude-code#send-claude-code-sessions-to-otari).

- Each prompt becomes a turn, with its model requests and tool calls.
- A tool call a Claude Code hook refused shows as `blocked`. Blocked calls and
  tool errors (a command exiting non-zero, a `grep` finding nothing) do not
  count as session errors.
- Cost comes from Claude Code's exported logs, priced at the deployment's API
  rates. Without exported logs a session has tokens but no cost. On a Claude
  subscription, this is what the requests are worth at API prices, not what was
  charged.

## What the client must send

The workspace setting is not enough on its own; the client has to send content
too:

- **Requests routed through Otari** send the header `Otari-Trace-Content: keep`.
  Otari then keeps the prompt that opened each turn, as the client sent it
  (including anything the harness added, such as Claude Code's
  `<system-reminder>` blocks), and the arguments of each tool call. It never
  keeps the replayed history, the system prompt or attachments. Any other header
  value is refused with a 400. The client answers for its users' consent.
- **Claude Code exporting spans** sends prompts with `OTEL_LOG_USER_PROMPTS=1`,
  and each tool's command or file path with `OTEL_LOG_TOOL_DETAILS=1`.

What a tool returned is kept only from routed requests: the results the client
hands back, and the output of tools Otari ran itself. Otari never keeps tool
output exported over OTLP, nor a model's own output.

A span shows what it was about as its input and what a tool returned as its
output. Content that no key the deployment holds can open reads back empty (see
[How content is sealed](https://docs.otari.ai/self-hosting/operations/trace-storage#how-content-is-sealed)).

## Who sees a session

A session's record (its tools, models, costs, outcomes and guardrail verdicts)
is listed for the people who manage its workspace, and for its own user.

| Reader | Sees in the session list |
| --- | --- |
| An organization owner or admin | Every session in every workspace of the organization. |
| A workspace owner or admin | Every session in that workspace. |
| A workspace member or viewer who is not an organization owner or admin | Their own sessions in that workspace, and nobody else's. |
| The deployment's operator | Every session in their active organization, on the operator's own pages. |

A session outside what you see reads as not found, whether you open it, look up
one of its requests, or filter the list by its user.

The **Tasks** tab of **Activity** does not follow this table. See
[Who sees a receipt](#who-sees-a-receipt).

## Receipts

A receipt adds up what a coding agent spent on one Git branch of one repository.
A session reports its repository and branch, and the **Tasks** tab of **Activity**
sums the session's usage per branch. To turn reports on and read the tab, see
[See what each branch cost](https://docs.otari.ai/guides/observe/receipts).

### What a receipt counts

- A session that changes branch is split at its next report: after the command
  that changed it, or at your next prompt. Requests between the change and that
  report count toward the branch before. The report carries the time of your
  machine's clock and usage carries the gateway's, so a clock that is off moves
  this boundary by the same amount.
- What a session spent before its first report goes to its first branch.
- A session keeps at most 200 reports. After that a further branch change is not
  stored, so later spend stays on the last stored branch.
- Subagents count: they run inside their parent's session.
- Work on `main` is one row named `main`. A detached `HEAD` reports nothing, so
  what a session spends while detached stays on the branch it reported last. A
  session that never reported a branch is in no receipt.
- The same holds after `otari receipts off`: a running session queues no further
  report, so what it spends later stays on the branch it reported last, also
  after you change branch. A report that was already waiting to be sent can
  still arrive. If you exported `OTARI_HOOK_REPORT_TASK=1` yourself, `off` does
  not remove it: unset the variable too, or the hook keeps reporting.
- A repository is known by a short name, and repositories with the same short
  name are one repository here: their branches of the same name are one
  receipt. The short name is the last two parts of the `origin` remote's path,
  without the host. So `acme/app` on two hosts is one name, and `group/sub/app`
  and `other/sub/app` are both `sub/app`. An `origin` that is a local path gives
  its last part only. A repository with no `origin` gives its directory name.
- Imported usage, requests outside a session, and sessions that reported no
  branch are in no receipt. So the receipts can add up to less than the spend on
  the usage pages.
- A session's reports are kept until `trace_session_max_age_days` (90 by
  default) after its first one. A later branch change does not extend this. Then
  that session's spend stays in usage and leaves Receipts. Reports of one
  session expire together, so a partly expired session never moves spend to a
  later branch. If the same session id reports
  again after that, its older usage still inside the window read goes to the new
  first branch. A session's trace can go sooner, after `trace_retention_days`
  (30 by default) with no activity, so a receipt can outlive the trace it links
  to. See [Trace storage](https://docs.otari.ai/self-hosting/operations/trace-storage).

### Who sees a receipt

The **Tasks** tab shows an owner or admin of the organization everyone's tasks.
Everyone else sees only their own tasks there, an owner or admin of a workspace
included. This is narrower than [who sees a session](#who-sees-a-session): a
workspace owner can open colleagues' sessions on the **Traces** page, but their
Tasks tab lists only their own branches.

The API behind the tab follows [session visibility](#who-sees-a-session).
`GET /api/v1/organizations/me/receipts` totals the cost of each branch using
only sessions you can see. For example, if two members worked on the same
branch, each sees their own share and a workspace admin sees both.
`GET /api/v1/organizations/me/receipts/detail` lists the same sessions with
their user, trace ID and cost.

## Task budgets

A task budget is what one user means to spend on one branch of one repository.
To set one and read it, see [Give a task a budget](https://docs.otari.ai/guides/observe/task-budgets).

- A budget belongs to one user in one workspace. Two people on the same branch
  each have their own. Nobody sets a budget for someone else.
- The budget in force is the one the user set. With none set, it is read from
  history: the cost that three of four of the user's other branches in the same
  repository stay under, rounded up to the cent. History needs five other
  branches with a cost. Below that, there is no budget.
- The spend counted is the user's own spend on the branch, in every session,
  as far back as reports are kept (`trace_session_max_age_days`, 90 by default).
  It is the spend [a receipt counts](#what-a-receipt-counts), so it has the
  same limits. The **Tasks** tab shows a row's cost in the period you picked,
  so the budget's spend can be more than that cost.
- No request is refused for a budget. An agent is told the budget by
  `otari hook`, and only after `otari receipts on`: on every prompt, and after
  a tool call the first time the spend passes 50%, 80% and 100%.
- When the budget runs out between two prompts, the hook denies the agent's
  next tool call once and tells it to ask. The call after that passes. A
  session is paused once for each budget amount, so a raised budget can pause
  it again.
- `otari hook` reads the budget from a file on the machine, never from the
  network. A background process rewrites the file at most once every 10
  seconds while the agent works. So the spend an agent reads can be that old.
- A budget set by hand is kept until `trace_session_max_age_days` after it was
  last set, and goes with its user's account.
- The key reads its user's budget with `GET /api/v1/agent-tasks/budget` and
  sets it with `PUT /api/v1/agent-tasks/budget`. Both take the `agents:write`
  scope, as the branch report does. A signed-in person sets their own with
  `PUT /api/v1/organizations/me/receipts/budget`. That call keeps the budget in
  the workspace where they last reported the branch.

## Who reads content

A session's content is private to the user it belongs to. Everyone else who sees
the session sees its record, but not what it was about, unless the user shared it
with them or it was opened by break-glass, as the table below lists.

| Reader | Reads a session's content |
| --- | --- |
| The session's own user | While they are a member of the workspace. |
| An organization owner or admin | When the user shared it with the organization's admins. |
| The deployment's operator | When the user shared it with the operator. |
| An organization owner, by break-glass | Any of the organization's sessions, recorded with a reason. |
| The deployment's operator, by break-glass | Any session, where the deployment enables it, recorded with a reason and a reference. |
| Anyone else | Never. |

**Sharing a session.** On a session you own, click **Share this session**,
choose who to share with (your organization's owners and admins, or the team
that runs the deployment), and add an optional note. A session has one running
share per audience: sharing again with the same audience replaces the note on
the running share. The share lasts until you end it, until you lose access to
the workspace, or until retention deletes the session. You see who read it and
when; reads are recorded at most once an hour per reader, and the record
outlives the share. A share with the operator of a deployment that serves
several organizations, such as otari.ai, needs the operator to act in your
organization.

**Break-glass.** For an investigation the owner cannot be asked to share for,
such as an HR or legal matter, an organization owner (not an admin) can click
**Open by break-glass** on the session and give a reason of at least ten
characters. Where the deployment enables it
([`trace_platform_break_glass_enabled`](https://docs.otari.ai/self-hosting/configuration#common-settings), off by
default), the operator can do the same with a reason and a reference. Each
opening:

- is recorded before any content opens, with who, which session, when and why;
- is listed under **Break-glass openings** on **Sessions** for the
  organization's owners (the operator's openings are listed only on the
  operator's side, since a legal request may forbid telling the organization);
- with AWS KMS, also shows in CloudTrail as a `Decrypt` naming the session;
- is not told to the session's owner.

These records are never deleted, even with the organization. Erasing a user
removes their id from the records of openings of their sessions.

**When access changes.**

- A member who leaves the workspace or organization ends their shares for good.
  What was stored stays until retention deletes it, and only break-glass opens it.
- Deactivating an account ends its shares, and reactivating it restores none.
  While deactivated, nothing new is kept for its sessions.
- The master key reads no session's content and cannot break glass, since it
  names no person to record. Sign in to read what your account may.

This is an access rule the gateway enforces, not end-to-end encryption. Whoever
runs the gateway holds the key, so a self-hosted operator could read content by
changing the code or the database. What it guarantees is that nobody reads
content through Otari without the owner's say or a recorded break-glass, and
that the database or a backup alone shows none.

The share, break-glass and audit routes are under
`/api/v1/organizations/me/traces/{trace_id}/shares`,
`/api/v1/organizations/me/traces/{trace_id}/break-glass` and
`/api/v1/organizations/me/traces/audit/break-glass`, with operator equivalents
under `/api/v1/traces`. `GET /api/v1/trace-content/policy` tells a signed-in
caller whether the deployment keeps content and tool output, and for how long.

Deleting a user erases their traces, as it erases their telemetry.
