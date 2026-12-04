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

## One session per run

Send the same `Otari-Conversation-Id` header on every request of one graph run,
and Otari groups them into one [session](sessions.md). Automatic routing also
keeps the session's requests to each model on the provider that served them,
which keeps its prompt cache warm, until that provider fails or a budget or rate
limit refuses it ([how](https://docs.otari.ai/reference/gateway/models#automatic-provider-selection)); nodes on
different models still reach their own providers. Build the run's model with
`ChatOtari(model="openai:gpt-4o", default_headers={"Otari-Conversation-Id": "run-42"})`,
and give each run its own id.

## See also

- [LangChain](langchain.md): agents, structured output and streaming with `ChatOtari`.
- [Pydantic AI](pydantic-ai.md).
