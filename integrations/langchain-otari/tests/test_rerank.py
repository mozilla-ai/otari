from __future__ import annotations

import asyncio
import json
from unittest.mock import patch

import httpx
import pytest
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_otari import DEFAULT_BASE_URL, OtariRerank


@pytest.fixture(autouse=True)
def _environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_API_KEY", "gateway-key")
    monkeypatch.setenv("OTARI_BASE_URL", "https://gateway.example/api/v1/")
    monkeypatch.setenv("OPENAI_API_KEY", "wrong")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://wrong.example")


@pytest.mark.parametrize("use_async", [False, True])
def test_rerank(use_async: bool) -> None:
    reranker = OtariRerank(model="alias", top_n=2)
    assert isinstance(reranker, BaseDocumentCompressor)
    docs = [Document(id=str(i), page_content=str(i), metadata={"tags": [i]}) for i in range(3)]
    results = [{"index": i, "relevance_score": score} for i, score in [(2, 0.9), (0, 0.5), (1, 0.1)]]
    response = httpx.Response(200, json={"results": results}, request=httpx.Request("POST", "https://gateway.example"))
    with patch.object(httpx.AsyncClient if use_async else httpx.Client, "send", return_value=response) as send:
        if use_async:
            ranked = asyncio.run(reranker.acompress_documents(docs, "question"))
        else:
            ranked = reranker.compress_documents(docs, "question")
    request = send.call_args.args[0]
    assert request.method == "POST"
    assert request.extensions["timeout"] == httpx.Timeout(60).as_dict()
    assert request.url == "https://gateway.example/api/v1/rerank"
    assert request.headers["Authorization"] == "Bearer gateway-key"
    assert json.loads(request.content) == {
        "model": "alias",
        "query": "question",
        "documents": ["0", "1", "2"],
        "top_n": 2,
    }
    assert [doc.id for doc in ranked] == ["2", "0"]
    assert [doc.page_content for doc in ranked] == ["2", "0"]
    assert [doc.metadata["relevance_score"] for doc in ranked] == [0.9, 0.5]
    ranked[0].metadata["tags"].append(3)
    assert docs[2].metadata == {"tags": [2]}


def test_empty_input() -> None:
    reranker = OtariRerank(model="alias")
    with patch.object(httpx.Client, "send") as sync, patch.object(httpx.AsyncClient, "send") as async_send:
        assert reranker.compress_documents([], "q") == []
        assert asyncio.run(reranker.acompress_documents([], "q")) == []
        sync.assert_not_called()
        async_send.assert_not_called()


@pytest.mark.parametrize("indices", [[-1], [1], [0, 0], [False], ["0"], [0.5]])
def test_invalid_indices(indices: list[object]) -> None:
    results = [{"index": i, "relevance_score": 0.5} for i in indices]
    response = httpx.Response(200, json={"results": results}, request=httpx.Request("POST", "https://gateway.example"))
    with patch.object(httpx.Client, "send", return_value=response), pytest.raises(ValueError, match="index"):
        OtariRerank(model="alias").compress_documents([Document(page_content="a")], "q")


def test_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OTARI_BASE_URL")
    monkeypatch.delenv("OTARI_API_KEY")
    with pytest.raises(ValueError, match="OTARI_API_KEY"):
        OtariRerank(model="alias")
    reranker = OtariRerank(model="alias", api_key="private-key")
    assert reranker.base_url == DEFAULT_BASE_URL
    assert "private-key" not in repr(reranker)
    assert "api_key" not in reranker.model_dump()
    with pytest.raises(ValueError, match="top_n") as error:
        OtariRerank(model="alias", api_key="private-key", top_n=0)
    assert "private-key" not in str(error.value)


def test_explicit_settings_and_gateway_error() -> None:
    reranker = OtariRerank(model="alias", api_key="explicit", base_url="https://custom.example/v1")
    response = httpx.Response(403, request=httpx.Request("POST", "https://custom.example/v1/rerank"))
    with patch.object(httpx.Client, "send", return_value=response) as send, pytest.raises(httpx.HTTPStatusError):
        reranker.compress_documents([Document(page_content="a")], "q")
    request = send.call_args.args[0]
    assert request.url == "https://custom.example/v1/rerank"
    assert request.headers["Authorization"] == "Bearer explicit"
    assert "top_n" not in json.loads(request.content)


def test_saved_reranker_keeps_gateway_without_credentials_or_identity() -> None:
    reranker = OtariRerank(
        model="alias", top_n=2, base_url="https://custom.example/v1", user="trusted", end_user_budget_id="budget"
    )
    saved = json.loads(reranker.model_dump_json())
    assert saved == {"model": "alias", "top_n": 2, "base_url": "https://custom.example/v1"}
    assert OtariRerank(**saved, api_key="replacement").base_url == reranker.base_url
