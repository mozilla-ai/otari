from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from langchain_core.load import dumps
from langchain_core.tools import ToolException
from langchain_otari import ChatOtari, OtariRerank, OtariSearchRetriever, OtariWebLoader


@pytest.mark.parametrize("asynchronous", [False, True])
def test_retrieval(monkeypatch: pytest.MonkeyPatch, asynchronous: bool) -> None:
    chat = ChatOtari(model="alias", api_key="project-secret", base_url="https://gateway.example/v1")
    settings = {"user": "trusted-id", "end_user_budget_id": "trusted-budget"}
    search = OtariSearchRetriever.from_chat(chat, max_results=1, **settings)
    rerank = OtariRerank.from_chat(chat, model="rank", **settings)
    urls = ["https://example.com/a", "https://example.com/b"]
    loader = OtariWebLoader.from_chat(chat, urls=urls, max_chars=4, **settings)
    for serialized in (dumps(search), repr(rerank), rerank.model_dump_json(), repr(loader), loader.model_dump_json()):
        assert "project-secret" not in serialized
        assert "trusted" not in serialized
        assert "gateway.example" not in serialized
    fetched = []

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer project-secret"
        assert request.headers["Otari-End-User-Budget"] == "trusted-budget"
        body = json.loads(request.content)
        assert body.pop("user") == "trusted-id"
        if request.url.path.endswith("/search"):
            assert body == {"query": "otari", "max_results": 1}
            result = {"url": urls[0], "title": "Title", "snippet": "snippet", "raw": "private"}
            return httpx.Response(200, json={"results": [result, result]})
        if request.url.path.endswith("/rerank"):
            assert body == {"model": "rank", "query": "otari", "documents": ["snippet"]}
            return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.9}]}, request=request)
        assert body == {"url": urls[len(fetched)], "max_chars": 4}
        fetched.append(body["url"])
        return httpx.Response(
            200, json={"final_url": body["url"] + "/", "title": "Page", "text": "longer", "truncated": False}
        )

    async def asend(client: httpx.AsyncClient, request: httpx.Request) -> httpx.Response:
        return respond(request)

    async def exercise() -> None:
        if asynchronous:
            monkeypatch.setattr(httpx.AsyncClient, "send", asend)
            results = await search.ainvoke("otari")
            ranked = await rerank.acompress_documents(results, "otari")
            pages = loader.alazy_load()
            assert not fetched
            page = await anext(pages)
        else:
            monkeypatch.setattr(httpx.Client, "send", lambda self, request: respond(request))
            results = search.invoke("otari")
            ranked = rerank.compress_documents(results, "otari")
            pages = loader.lazy_load()
            assert not fetched
            page = next(pages)
        assert ranked[0].metadata["source"] == urls[0]
        assert len(results) == 1
        assert results[0].page_content == "snippet"
        assert results[0].metadata == {"source": urls[0], "title": "Title"}
        assert fetched == urls[:1]
        assert page.page_content == "long"
        assert page.metadata == {"source": urls[0] + "/", "requested_url": urls[0], "title": "Page", "truncated": True}
        remaining = [item async for item in pages] if asynchronous else list(pages)
        assert [item.metadata["requested_url"] for item in remaining] == urls[1:]
        assert fetched == urls

    asyncio.run(exercise())


def test_empty_and_invalid_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_API_KEY", "secret")
    monkeypatch.setattr(httpx.Client, "send", lambda self, request: httpx.Response(200, json={"results": []}))
    assert OtariSearchRetriever().invoke("query") == []
    with pytest.raises(ToolException, match="Invalid Otari fetch response"):
        OtariWebLoader("https://example.com").load()
    with pytest.raises(ValueError, match="requires a user"):
        OtariSearchRetriever(end_user_budget_id="budget")
