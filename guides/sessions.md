# Sessions

A session is one run of an agent: its turns, the model requests and the tools it
ran, with how long each took and what it cost. Otari records one for the requests
it serves, so you can see what an agent did, not only what one call did.

## Look at a session

1. Open **Traces**.

   ![Traces, listing a support-agent session with its last activity, user and latency.](assets/screenshots/sessions-list.png)

2. Click a session to open it.

   ![A session open in its side panel, with the agent's turn and its search_docs tool call.](assets/screenshots/sessions-panel.png)

When a session uses multiple models, hover over or focus its model cell to see
the full list.

Where Otari has a logo for the agent that ran a session, it shows it beside the
session's name, in the list and at the top of its panel. A session sent by a
well-known SDK or runtime shows that one's logo instead (the OpenAI and Anthropic
SDKs, the Vercel AI SDK, LangChain.js, Pydantic AI, Node.js and Bun), and one sent
from a web page shows a globe. Any other SDK or plain HTTP library shows the logo of
the language it was written in (Python, JavaScript, Go, Java, Rust or Ruby), where
Otari can tell it, and its panel names the client with its version where the client
gives one, such as `openai 2.30.0`. A chat from the Playground keeps its own
`playground-` name and wears the Otari logo, with `otari-playground` as its client.

The **Sessions** and **Requests** views share one time range and the user, API
key, model and status filters. A session opens on **At a glance**, which splits
its time and cost, and shows what filled the model's context window. Pick a span
to see its details, or switch to the timeline or the flat log. From the
**Requests** view, **View trace** on a request opens its session on that call.

Select a `web_search` node marked `provider-run` beneath its model request to
inspect a search the provider ran. In the timeline, select its `Timing
unavailable` row, which has no timing bar.
[Which native searches appear](https://docs.otari.ai/reference/gateway/sessions-reference#provider-run-web-search)
describes the supported requests. A search node can also show what that one
search was charged; [Search charge](https://docs.otari.ai/reference/gateway/sessions-reference#search-charge) says
when.
A `web_fetch` node marked `provider-run` is a page Anthropic fetched itself;
[Provider-run web fetch](https://docs.otari.ai/reference/gateway/sessions-reference#provider-run-web-fetch) says what
it keeps.
Code the provider ran itself shows as `bash_code_execution`,
`text_editor_code_execution`, `code_execution`, or `code_interpreter` nodes
marked `provider-run`;
[Provider-run code execution](https://docs.otari.ai/reference/gateway/sessions-reference#provider-run-code-execution)
says what they keep.

## Collect sessions

Otari records sessions for the completions it serves, which is on by default. On
a deployment you run, [Store agent traces](https://docs.otari.ai/self-hosting/operations/trace-storage) says how to turn it
off or change how long sessions are kept.

- **Claude Code, Codex, opencode, Amp, goose, Kilo Code, Crush, pi, Roo Code,
  Mistral Vibe and OpenHands** are recognized automatically when they route
  through Otari, by the session id each one sends
  ([the full list](https://docs.otari.ai/reference/gateway/sessions-reference#what-makes-a-session)). oh-my-pi sends
  one on the Anthropic API from version 18.1.6, and on the others from 19.2.0.
  DeepSeek Harness sends one from its DeepSeek provider only; models it reaches
  through another provider send none. Hermes Agent and OpenClaw send one once it is
  turned on ([how](https://docs.otari.ai/reference/gateway/sessions-reference#agents-that-send-a-session-id-when-asked)).
  Claude Code can also send its sessions without routing its model
  traffic; see [Send Claude Code sessions to Otari](claude-code.md#send-claude-code-sessions-to-otari).
- **Your own agent** sends the same `Otari-Conversation-Id` header on every
  request of one run, tool-result follow-ups included. Give each run, and each
  subagent, its own id. A request without the header is a session of its own.

  ```bash
  curl https://api.otari.ai/api/v1/chat/completions \
    -H "Authorization: Bearer $OTARI_API_KEY" \
    -H "Otari-Conversation-Id: support-chat-1042" \
    -H "User-Agent: support-agent/1.0" \
    -H "Content-Type: application/json" \
    -d '{"model": "anthropic:claude-sonnet-4-6", "messages": [{"role": "user", "content": "Where is my order?"}]}'
  ```

  The first product token of `User-Agent` names the agent in the list.
- **An agent instrumented with OpenTelemetry** exports its spans to Otari; see
  [Import usage from outside Otari](external-usage.md#opentelemetry).

Every signal that groups requests into a session is in
[What makes a session](https://docs.otari.ai/reference/gateway/sessions-reference#what-makes-a-session).

## Keep what a session was about

By default a session keeps no prompt, command, file path, or search query. A workspace owner or
admin, or an organization owner or admin, can turn that on where the deployment
allows it:

1. Open the account menu and choose **Settings**, then **Workspace** →
   **General**, for the workspace selected in the switcher. For another
   workspace, select it in the switcher before opening **Settings**. An
   organization owner or admin can also choose **Organization** → **Workspaces**
   and click it.
2. Turn on **Keep what agent sessions were about**.

Where the deployment also keeps tool output, a second switch, **Keep what tools
returned**, is shown, on by default. The client has to send content too: a routed
request sends the header `Otari-Trace-Content: keep`, and Claude Code sends it
with `OTEL_LOG_USER_PROMPTS=1` and `OTEL_LOG_TOOL_DETAILS=1`. Content is stored
encrypted.

What is kept is private to the session's user. They can share a session with
their organization's admins from the session itself; who else can read it, and
when, is in [Who reads content](https://docs.otari.ai/reference/gateway/sessions-reference#who-reads-content).
