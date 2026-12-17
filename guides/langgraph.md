# LangGraph

LangGraph calls models through LangChain's chat models, so `ChatOtari` from
`langchain-otari` ([the LangChain guide](langchain.md)) is all it takes.
Every model call in every node then gets Otari's budgets, usage tracking,
fallback routing and guardrails.

## Quick start

Install LangGraph and the package:

```bash
pip install langgraph langchain-otari
```

Create a key on the **API keys** page of the [otari.ai](https://otari.ai)
dashboard and export it:

```bash
export OTARI_API_KEY=<your-otari-key>
```

On otari.ai, the key is all you need, as long as your organization has credit or
its own provider keys (otherwise requests answer `402`). For a gateway you run,
use a key it issued and also export its API root:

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

Give each graph run a unique `conversation_id` of up to 512 printable ASCII characters
to group its calls in one
[session](sessions.md). Tag each node with `otari_tags` to break down spend by
workflow and node. Set a [budget on the key](api-keys.md#cap-a-keys-spend)
to cap spend across runs. Tags label usage and do not enforce a limit.

```python
from uuid import uuid4

from langchain_otari import ChatOtari
from langgraph.graph import START, MessagesState, StateGraph
from openai import PermissionDeniedError

class RunState(MessagesState):
    conversation_id: str


llm = ChatOtari(model="openai:gpt-4o")


def answer(state: RunState) -> dict:
    reply = llm.invoke(
        state["messages"],
        conversation_id=state["conversation_id"],
        otari_tags={"workflow": "support", "node": "answer"},
    )
    route = reply.response_metadata.get("otari", {})
    print("Request", route.get("request_id"), "cost (USD)", route.get("cost_usd", "unknown"))
    print("Served by", route.get("provider"), route.get("model"), "after", route.get("attempt_count"), "attempt(s)")
    print("Used fallback", route.get("fallback"))
    return {"messages": [reply]}


graph = StateGraph(RunState)
graph.add_node("answer", answer)
graph.add_edge(START, "answer")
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

To see a fallback, replace `openai:gpt-4o` with a [routing policy](https://docs.otari.ai/reference/gateway/routing)
that has a backup. A skipped candidate does not count as an attempt, so check
`fallback` directly. Look up the request ID in **Requests** to inspect the attempts.
For Chat Completions streams, routing arrives on the first chunk and the
[USD cost](https://docs.otari.ai/reference#request-id-and-inline-cost) on the final usage
chunk when priced. A missing cost is unknown. A free call reports `"0.000000"`.

Structured output streams can omit routing headers. The Responses API does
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

## See also

- [LangChain](langchain.md): agents, structured output and streaming with `ChatOtari`.
- [Pydantic AI](pydantic-ai.md).
