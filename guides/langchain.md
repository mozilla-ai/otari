# LangChain

`langchain-otari` gives LangChain a chat model, `ChatOtari`, that sends
requests through Otari. Your chains and agents then get Otari's budgets, usage
tracking, fallback routing and guardrails. For graphs, see
[the LangGraph guide](langgraph.md).

## Quick start

Install the package:

```bash
pip install langchain-otari langchain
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

Then create the chat model:

```python
from langchain_otari import ChatOtari

llm = ChatOtari(model="openai:gpt-4o")

print(llm.invoke("Say hello in one sentence.").content)
```

Without `OTARI_BASE_URL`, requests go to otari.ai's gateway,
`https://api.otari.ai/api/v1`. EU accounts set `OTARI_BASE_URL` to
`https://eu.api.otari.ai/api/v1` ([Base URL](https://docs.otari.ai/reference#base-url)).
The `base_url` and `api_key` arguments override both variables. `ChatOtari`
never reads `OPENAI_API_KEY`, so an OpenAI key in your environment is never sent
to the gateway, and it reports token usage on streams too.

`ChatOtari` takes every `ChatOpenAI` argument and works with every provider Otari
routes to, so a chain switches provider by changing only `model`. Write `model`
as Otari spells it, `provider:model` (such as
`ChatOtari(model="anthropic:claude-sonnet-4-6")`), or as a routing policy or
alias name. See [Model format](https://docs.otari.ai/reference/gateway/models#model-format) and
[Listing available models](https://docs.otari.ai/reference/gateway/models#listing-available-models).

## Discover models and set a profile

`OtariCatalog` uses the same key and base URL as `ChatOtari`. Construction makes
no requests. Call `list_models()` to see the catalog IDs, aliases and policies
visible to your key. For a known catalog ID, alias or provider selector, use
`get_model("openai:gpt-4o")`. Async callers can await `alist_models()` and
`aget_model(...)`.

```python
from langchain_otari import ChatOtari, OtariCatalog, routing_headers

models = OtariCatalog().list_models()
print([entry.id for entry in models])
entry = next((item for item in models if item.id == "openai/gpt-4o"), None)
if entry is not None and entry.private_only:
    print("This model requires the private inference relay.")
else:
    llm = (
        ChatOtari(model=entry.id, profile=entry.profile)
        if entry
        else ChatOtari(model="openai:gpt-4o")
    )
    print(llm.invoke("Say hello.", extra_headers=routing_headers(region="eu")).content)
```

An entry marked `private_only` requires the [encrypted relay](https://docs.otari.ai/reference/gateway/private-inference-reference).
It has an empty chat profile and cannot be used directly with `ChatOtari`.

Pass the entry's `profile` to give LangChain the advertised token limits,
modalities and capabilities. Missing fields mean unknown. Aliases and policies
have empty profiles because the target can change. A catalog profile describes
the preferred offering and can differ from a fallback. Without an explicit
profile, ChatOtari skips OpenAI's model lookup because an Otari alias can
share a name with an OpenAI model.

For a weighted or priority policy, pass
`extra_headers=routing_headers(router="off")` to start with its default for
one call. You can combine that with `region="us"` or `region="eu"`. Region is
a preference and allows cross-region fallback. See [per-request routing](https://docs.otari.ai/reference/gateway/routing#per-request-control)
and [automatic provider selection](https://docs.otari.ai/reference/gateway/models#automatic-provider-selection).

## Agents and tools

`create_agent` runs the tool loop, and every model call in it goes through
Otari:

```python
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_otari import ChatOtari


@tool
def get_weather(city: str) -> str:
    """Return the current weather for a city."""
    return f"Sunny and 21 C in {city}"


agent = create_agent(ChatOtari(model="openai:gpt-4o"), tools=[get_weather])
result = agent.invoke({"messages": [{"role": "user", "content": "What is the weather in Paris?"}]})
print(result["messages"][-1].content)
```

### Web search and fetch

To keep web requests on the same gateway and workspace as chat, import
`OtariWebSearch` and `OtariWebFetch` from `langchain_otari`. Pass
`tools=[OtariWebSearch.from_chat(llm, max_results=5), OtariWebFetch.from_chat(llm, max_chars=10000)]`
to `create_agent(llm, ...)`. Both tools copy the configured `ChatOtari` model's
static API key and API root at construction. They do not copy custom HTTP
clients or request headers.

Standalone tools resolve their own credentials and API root. Without explicit
overrides they use the Otari environment variables and default to the hosted
API root if `OTARI_BASE_URL` is unset. This can send queries and URLs to a
different gateway than chat. For standalone use, call `OtariWebSearch().invoke({"query": "Otari gateway"})`
or `await OtariWebFetch().ainvoke({"url": "https://example.com/"})`.
The model supplies only the query or URL. Set the result count (1 to 20)
and page text limit (1 to 50,000 characters) when constructing the tools.
Treat snippets and page text as untrusted data. Gateway failures return a
short error message so the agent can continue. Set `handle_tool_error=False`
to raise a `ToolException` instead.

Each tool makes a separate request and does not inherit the chat request's
end user. With a shared service key, construct tools for each authenticated
user with `OtariWebSearch.from_chat(llm, user=user_id)` and `OtariWebFetch.from_chat(llm, user=user_id)`.
Use the same trusted ID as the chat request so Otari applies that user's
limits and blocks. Omitting it attributes the request to the key owner.
Only the application can set this field.

If chat sends `Otari-End-User-Budget`, pass the same allowed budget ID to
both tools with `OtariWebSearch.from_chat(llm, user=user_id, end_user_budget_id=budget_id)`
and `OtariWebFetch.from_chat(llm, user=user_id, end_user_budget_id=budget_id)`. The first
request that creates the end user sets their [budget](end-users.md#3-name-the-end-user-on-each-request).
If a web tool runs first without a budget ID, the key's default applies,
which can leave the user without an individual cap. Later requests cannot
change that assignment. To correct it, [move the end user](end-users.md#4-manage-end-users).

LangChain calls [direct search](https://docs.otari.ai/reference/gateway/tools#direct-search) and
[direct fetch](https://docs.otari.ai/reference/gateway/tools#direct-fetch) separately from chat. The key needs
`web:search` or `web:fetch` respectively and access to the selected tool.
Fetch must be enabled on the gateway. Both calls honor the workspace web
access switch. Direct fetch checks the workspace domain lists. Direct search
honors the result ceiling but skips the domain lists, purpose hint and
provider options. If search must respect those lists, use Otari's
[gateway-managed tools](https://docs.otari.ai/reference/gateway/tools) in the model request instead.

## Structured output

```python
from langchain_otari import ChatOtari
from pydantic import BaseModel


class Weather(BaseModel):
    city: str
    temperature_c: int


llm = ChatOtari(model="openai:gpt-4o")

print(llm.with_structured_output(Weather).invoke("What is the weather in Paris?"))
```

## Streaming

```python
from langchain_otari import ChatOtari

llm = ChatOtari(model="openai:gpt-4o")

for chunk in llm.stream("Say hello in one sentence."):
    print(chunk.content, end="", flush=True)
print()
```

## Embeddings for retrieval

Use the same model for indexing and search so the vectors share a coordinate
system. Pass the embedder to a LangChain vector store or call it directly.

```python
from langchain_otari import OtariEmbeddings

embeddings = OtariEmbeddings(model="openai:text-embedding-3-small")
documents = embeddings.embed_documents(["Paris is in France.", "Tokyo is in Japan."])
query = embeddings.embed_query("Where is Paris?")
print(len(documents), len(query))
```

For async applications, await `aembed_documents` and `aembed_query`.
The adapter batches up to 96 texts per request. Set `chunk_size` to match
your provider's batch limit. Split long documents before indexing because
Otari accepts raw text and each model has its own token limit.

For [models that distinguish queries from documents](https://docs.otari.ai/reference#embedding-input-type),
set `document_input_type="search_document"` and `query_input_type="search_query"`
for Cohere, or `"document"` and `"query"` for Voyage. Leave both unset for OpenAI.

## Rerank retrieved documents

Pass the candidates from your retriever to `OtariRerank`. This example
requires a Cohere provider configured on the gateway.

```python
from langchain_core.documents import Document
from langchain_otari import OtariRerank

candidates = [
    Document(page_content="Tokyo is in Japan.", metadata={"source": "Tokyo"}),
    Document(page_content="Paris is in France.", metadata={"source": "Paris"}),
]
reranker = OtariRerank(model="cohere:rerank-v3.5", top_n=1)
for doc in reranker.compress_documents(candidates, "Where is Paris?"):
    print(doc.page_content, doc.metadata["relevance_score"])
```

Omit `top_n` to request all candidates. The returned copies keep their IDs
and metadata in relevance order. Only the document text goes to the gateway
alongside the query and model settings. For async applications, await
`reranker.acompress_documents(candidates, query)`.

## One session per run

Send the same `Otari-Conversation-Id` header on every request of one run, and
Otari groups them into one [session](sessions.md). Automatic routing also keeps
the session's requests on the provider that served them, which keeps its prompt
cache warm, until that provider fails or a budget or rate limit refuses it
([how](https://docs.otari.ai/reference/gateway/models#automatic-provider-selection)). Bind the header for each run
so concurrent conversations can safely share a chat model.

```python
from uuid import uuid4

from langchain_otari import ChatOtari

llm = ChatOtari(model="openai:gpt-4o")
run = llm.bind(extra_headers={"Otari-Conversation-Id": str(uuid4())})
print(run.invoke("Suggest a name for a travel guide.").content)
```

For a model dedicated to one conversation, you can also pass
`default_headers={"Otari-Conversation-Id": "run-42"}` at construction.
The header groups usage. Your application still supplies the chat history.

## One key per project

Give each project its own key. Its usage is then reported separately, a
[budget on the key](api-keys.md#cap-a-keys-spend) caps that project alone, and
deleting the key stops only that project.

## Without the package

`ChatOtari` is a thin layer over `ChatOpenAI`, so `langchain-openai` alone also
works:

```python
import os

from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="openai:gpt-4o",
    base_url=os.environ.get("OTARI_BASE_URL", "https://api.otari.ai/api/v1"),
    api_key=os.environ["OTARI_API_KEY"],
    stream_usage=True,
)

print(llm.invoke("Say hello in one sentence.").content)
```

## See also

- [LangGraph](langgraph.md): the same model inside your own graph.
- [Pydantic AI](pydantic-ai.md).
