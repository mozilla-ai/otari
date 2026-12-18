# LangGraph

LangGraph calls models through LangChain's chat models, so `ChatOtari` from
`langchain-otari` ([the LangChain guide](langchain.md)) is all it takes.
Every model call in every node then gets Otari's budgets, usage tracking,
fallback routing and guardrails.

## Quick start

Install LangGraph and the package:

```bash
pip install langgraph "langchain-otari>=0.3.0"
```

Create a key on the **API keys** page of the [otari.ai](https://otari.ai)
dashboard and export it:

```bash
export OTARI_API_KEY="your-otari-key"
```

On otari.ai, the key is all you need, as long as your organization has credit or
its own provider keys (otherwise requests answer `402`). For EU accounts, export
the regional API root before starting Python.

```bash
export OTARI_BASE_URL=https://eu.api.otari.ai/api/v1
```

For a gateway you run, use a key it issued and export its API root.

```bash
export OTARI_BASE_URL=http://localhost:8000/api/v1   # your gateway's URL plus /api/v1
```

## A tool-calling graph

A model node and a tool node, looping until the model stops calling tools:

```python
from langchain_core.tools import tool
from langchain_otari import ChatOtari
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition


@tool
def get_weather(city: str) -> str:
    """Return the current weather for a city."""
    return f"Sunny and 21 C in {city}"


llm = ChatOtari(model="openai:gpt-4o").bind_tools([get_weather])


def call_model(state: MessagesState) -> dict:
    return {"messages": [llm.invoke(state["messages"])]}


graph = StateGraph(MessagesState)
graph.add_node("model", call_model)
graph.add_node("tools", ToolNode([get_weather]))
graph.add_edge(START, "model")
graph.add_conditional_edges("model", tools_condition)
graph.add_edge("tools", "model")
app = graph.compile()

result = app.invoke({"messages": [{"role": "user", "content": "What is the weather in Paris?"}]})
print(result["messages"][-1].content)
```

## Streaming tokens

`stream_mode="messages"` streams the model's tokens out of the graph as they
arrive:

```python
from langchain_otari import ChatOtari
from langgraph.graph import START, MessagesState, StateGraph

llm = ChatOtari(model="openai:gpt-4o")


def call_model(state: MessagesState) -> dict:
    return {"messages": [llm.invoke(state["messages"])]}


graph = StateGraph(MessagesState)
graph.add_node("model", call_model)
graph.add_edge(START, "model")
app = graph.compile()

for chunk, _metadata in app.stream(
    {"messages": [{"role": "user", "content": "Say hello in one sentence."}]},
    stream_mode="messages",
):
    print(chunk.content, end="", flush=True)
print()
```

## Different models per node

Each node can use its own model, such as a cheap one to route and a stronger
one to answer, and Otari tracks both under the same key. Give each node's
`ChatOtari(model=...)` its own model name (`provider:model`, or a routing policy
or alias name); see [Model format](https://docs.otari.ai/reference/gateway/models#model-format) and
[Routing-policy model names](https://docs.otari.ai/reference/gateway/models#routing-policy-model-names).

## Attribute spend and see which model answered

This graph drafts a support reply and checks it against the original
question. Both nodes use the same `conversation_id` so you can find the run
in [Sessions](sessions.md). Each node sets its own `otari_tags` so you can
compare the cost of drafting and reviewing.

Set a [budget on the key](api-keys.md#cap-a-keys-spend) to cap spend across
runs. If the budget runs out between steps, the graph reports the budget
scope instead of returning an unchecked draft. Tags only label usage.

```python
from uuid import uuid4

from langchain_core.messages import HumanMessage
from langchain_otari import ChatOtari
from langgraph.graph import END, START, MessagesState, StateGraph
from openai import PermissionDeniedError


class RunState(MessagesState):
    conversation_id: str


llm = ChatOtari(model="openai:gpt-4o")


def ask(state: RunState, node: str, instruction: str) -> dict:
    reply = llm.invoke(
        [*state["messages"], HumanMessage(content=instruction)],
        conversation_id=state["conversation_id"],
        otari_tags={"workflow": "support", "node": node},
    )
    route = reply.response_metadata.get("otari", {})
    print(node, "request", route.get("request_id"), "cost (USD)", route.get("cost_usd", "unknown"))
    print("Served by", route.get("provider"), route.get("model"), "after", route.get("attempt_count"), "attempt(s)")
    print("Used fallback", route.get("fallback"))
    return {"messages": [reply]}


def draft(state: RunState) -> dict:
    return ask(state, "draft", "Draft a short support reply to the question.")


def review(state: RunState) -> dict:
    return ask(state, "review", "Remove unsupported product details and return the revised reply.")


graph = StateGraph(RunState)
graph.add_node("draft", draft)
graph.add_node("review", review)
graph.add_edge(START, "draft")
graph.add_edge("draft", "review")
graph.add_edge("review", END)
app = graph.compile()
try:
    result = app.invoke({
        "conversation_id": str(uuid4()),
        "messages": [{"role": "user", "content": "How do I reset my password?"}],
    })
    print(result["messages"][-1].content)
except PermissionDeniedError as exc:
    if exc.response.headers.get("Otari-Error-Code") != "budget_exceeded":
        raise
    print("Budget reached for", exc.response.headers.get("Otari-Budget-Scope", "this key"))
```

A successful run prints two request IDs and one final reply. Look up each
ID in **Requests** to compare the attempts for that step. Use a unique
`conversation_id` for each run. It must contain 1 to 512 printable ASCII
characters and cannot start or end with a space.

To see a fallback, replace `openai:gpt-4o` with a [routing policy](https://docs.otari.ai/reference/gateway/routing)
that has a backup. A skipped candidate does not count as an attempt, so check
`fallback` directly.
For Chat Completions streams, routing arrives on the first chunk and the
[USD cost](https://docs.otari.ai/reference#request-id-and-inline-cost) on the final usage
chunk when priced. A missing cost is unknown. A free call reports `"0.000000"`.

Streams with `response_format` omit routing headers. The Responses API does
not expose normalized cost through this adapter. LangChain cache hits can
replay the original request's metadata. Use Otari's usage records for totals.

You can set both options on `ChatOtari` or pass them to individual calls.
Per-call tags replace the model's tags. Otari uses the raw `session_id` tag
as a fallback session key, so `otari_tags` rejects that name. Use
`conversation_id` for grouping and a label such as `workflow` for spend reports.

The gateway allows [16 distinct tag keys](https://docs.otari.ai/reference#request-tags)
across `otari_tags` and request-body `metadata`, including nested
`spend_logs_metadata`. A shared key counts once and the body value wins.
LangChain tracing tags and metadata are not forwarded to Otari. Use non-sensitive labels because Otari records
them on usage rows and tracers can capture invocation parameters.
Reusing a conversation ID also helps [automatic routing](https://docs.otari.ai/reference/gateway/models#automatic-provider-selection)
keep a model's prompt cache warm across turns.

## LangChain agents

For `create_agent`, install `pip install "langchain-otari[middleware]"`.
The optional middleware runs around each agent model step, including steps
after tools. It requires `ChatOtari`. It does not intercept arbitrary
LangGraph nodes, tool execution, or model calls inside tools.

Build an `OtariContext` in your application from authenticated identity and
server-side routing choices. Never let a prompt or client choose the billed
user. With a [service key](end-users.md), set `user` to your end-user ID.
With an ordinary key, omit it or supply the key's own user ID. A mismatch
can cause a 403.

```python
from uuid import uuid4

from langchain.agents import create_agent
from langchain_otari import ChatOtari
from langchain_otari.middleware import (
    OtariBudgetExceeded,
    OtariContext,
    OtariGuardrailViolation,
    OtariMiddleware,
)

agent = create_agent(
    ChatOtari(model="openai:gpt-4o"),
    context_schema=OtariContext,
    middleware=[OtariMiddleware()],
)
context = OtariContext(
    conversation_id=str(uuid4()),
    otari_tags={"workflow": "support"},
    region="eu",
)
try:
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "How do I reset my password?"}]},
        context=context,
    )
    print(result["messages"][-1].content)
except OtariBudgetExceeded as exc:
    print("Budget reached", exc.scope, "Retry-After", exc.retry_after)
except OtariGuardrailViolation:
    print("The gateway blocked this step.")
```

Use the same context with `await agent.ainvoke(..., context=context)`.
Pass `OtariContext()` even when using only model defaults. Supplied fields
replace the corresponding settings for this invocation. Tracing metadata,
tags and thread IDs are never used as identity. Avoid conflicting raw
headers or body overrides. The middleware rejects `extra_body.user` when
context sets `user`, body metadata that shadows context tags and matching
`default_headers` for context routing, conversation ID or tags, regardless of case.
`region` is a preference with cross-region fallback. Set `router="off"`
to disable automatic routing. Select an alias or policy on `ChatOtari`.

Otari alone enforces budgets. The middleware translates only HTTP 403
responses with `Otari-Error-Code` of `budget_exceeded` or
`guardrail_violation`. It preserves the SDK exception as the cause.
Other failures, including errors inside an already-open stream, propagate
unchanged. No local spend counter, retry or substitute answer is added.

### Check human messages before calling the model

**Chat input guardrails run too late to protect disclosure to a moderation
provider.** Enable this middleware only if your application can enforce the
applicable input policy before sending text to the moderation provider.
Approval covers the requested selector. Account for all providers it can
route to, including fallbacks. If a gateway chat guardrail must run before
any provider receives the text, leave this middleware disabled.

Supply a synchronous `authorize(model, texts, context)` function that checks
the moderation model, the full tuple of human messages and the trusted
`OtariContext` (or `None` when absent). Only an explicit `True` permits
dispatch. A denial raises `OtariModerationBlocked` before either request.
Policy exceptions also stop both calls.

Import `OtariModerationMiddleware` and `OtariModerationBlocked` from
`langchain_otari.middleware`. Add
`OtariModerationMiddleware(model="openai:omni-moderation-latest", authorize=authorize)` after
`OtariMiddleware()` in the list above. Verify that the agent's key and
organization allow the resolved moderation model. If the gateway denies
access, the agent stops before chat, even if a chat fallback is available.

Each step makes a separate, potentially billable
`POST /moderations` with the chat client's gateway and key before every
model step. It sends all human messages again, including earlier turns.
The entire batch must fit the moderation model's input limits. If it is
too large, shorten the history for both calls before retrying.

Allow at least two requests per model step, even when moderation is free.
The gateway admits the requests separately.

- If moderation takes the last slot in the service key owner's shared rate
  limit, chat can return HTTP 429. Wait for capacity before retrying.
- If moderation uses the end user's last request in a budget period, chat
  can raise `OtariBudgetExceeded`. Wait for the budget to reset or adjust
  the allowance. A cheaper model still requires a request.

Restarting the step runs moderation again.

Moderation uses the same billing user and `Otari-End-User-Budget` header
as chat. Even without `OtariMiddleware`, the moderation middleware applies
`OtariContext.user` to both requests. When absent, it uses the chat request's
user, including model defaults. Set the budget in one place, either the model's default
headers or its request headers. The first call can assign that budget even
if moderation blocks the chat. Conversation IDs, tags and routing preferences
from context apply only to chat.

A checkpointer can save a rejected message before the model runs. Remove it
or replace it before continuing on that thread. For example, assign an ID to
each human message and send corrected text with the rejected message's ID
on the same thread. Appending a new message leaves the rejected content in
the history and blocks the next call too.

A flagged message raises `OtariModerationBlocked`. Missing human messages,
blank text, content blocks, incomplete results and non-boolean flags stop
the call with `ValueError`. Gateway and transport failures also stop the
call. This check covers plain-text human messages only. Use
[gateway guardrails](configure-guardrails.md) for output and tool-call
policies.

## See also

- [LangChain](langchain.md): agents, structured output and streaming with `ChatOtari`.
- [Pydantic AI](pydantic-ai.md).
