# langchain-otari

Use [Otari](https://github.com/mozilla-ai/otari) for chat and retrieval in
LangChain and LangGraph. Chat and embedding calls share one gateway key, so
you can track usage and set a budget for the whole application.

## Install

```bash
pip install langchain-otari
export OTARI_API_KEY="your-otari-key"
```

The default API root is `https://api.otari.ai/api/v1`. For the EU region, set
`OTARI_BASE_URL=https://eu.api.otari.ai/api/v1`. For a local gateway, set
`OTARI_BASE_URL=http://localhost:8000/api/v1`. Both adapters accept explicit
`api_key` and `base_url` arguments and never fall back to `OPENAI_API_KEY`.

## Chat

```python
from langchain_otari import ChatOtari

model = ChatOtari(model="openai:gpt-4o")
reply = model.invoke("What is a vector index?")
print(reply.content)
print(reply.usage_metadata)
```

Use a `provider:model` selector, routing policy or alias available on your
gateway. `ChatOtari` extends `ChatOpenAI` and supports streaming, async calls,
`bind_tools` and `with_structured_output` when the selected model does.
Install `langchain` to use `create_agent` or `langgraph` for graph workflows.

## Retrieval

```python
from langchain_otari import OtariEmbeddings

embeddings = OtariEmbeddings(model="openai:text-embedding-3-small")
vectors = embeddings.embed_documents(["Paris is in France.", "Tokyo is in Japan."])
query = embeddings.embed_query("Where is Tokyo?")
print(len(vectors), len(query))
```

Pass the same embedder to a LangChain vector store to index and search.
The async methods are `aembed_documents` and `aembed_query`. Split documents
to fit your model's context window before embedding. Set `chunk_size` to
control how many texts go in each request (default 96).

For Cohere retrieval, set `document_input_type="search_document"` and
`query_input_type="search_query"`. Voyage takes `"document"` and `"query"`
respectively. Omit these options for other providers.

See the [LangChain guide](https://github.com/mozilla-ai/otari/blob/main/docs/langchain.md)
and [LangGraph guide](https://github.com/mozilla-ai/otari/blob/main/docs/langgraph.md)
for agent, session and streaming examples.

## Loading saved chat models

For a trusted configuration you created with LangChain's `dumps`, call
`loads(saved, allowed_objects=[ChatOtari], valid_namespaces=["langchain_otari"], secrets_from_env=True)`
from `langchain_core.load`. LangChain's built-in allowlist excludes Otari.
Version 0.2.0 saves a reference to `OTARI_API_KEY`. Recreate configurations
saved with 0.1.0 from the original model settings because they reference
`OPENAI_API_KEY` and an unavailable module.
