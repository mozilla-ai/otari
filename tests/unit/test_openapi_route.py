"""The schema is served as FastAPI serves it, encoded once."""

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from gateway import main as gateway_main


def _with_a_route(app: FastAPI) -> FastAPI:
    @app.get("/items/{item_id}")
    def read_item(item_id: int) -> dict[str, int]:
        return {"item_id": item_id}

    return app


@pytest.mark.parametrize("root_path", ["", "/proxy"])
@pytest.mark.parametrize(
    "options", [{}, {"servers": [{"url": "https://otari.example"}]}, {"root_path_in_servers": False}]
)
def test_the_schema_is_byte_for_byte_fastapis(root_path: str, options: dict[str, Any]) -> None:
    ours = TestClient(_with_a_route(gateway_main._GatewayApp(**options)), root_path=root_path)
    fastapis = TestClient(_with_a_route(FastAPI(**options)), root_path=root_path)

    served, expected = ours.get("/openapi.json"), fastapis.get("/openapi.json")

    assert served.status_code == expected.status_code == 200
    assert served.content == expected.content
    assert served.headers == expected.headers


def test_the_schema_is_encoded_once_for_a_root_path_and_again_once_it_is_rebuilt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encoded: list[Any] = []

    class _Counting(JSONResponse):
        def render(self, content: Any) -> bytes:
            encoded.append(content)
            return super().render(content)

    monkeypatch.setattr(gateway_main, "JSONResponse", _Counting)
    app = _with_a_route(gateway_main._GatewayApp())
    client = TestClient(app)

    client.get("/openapi.json")
    client.get("/openapi.json")
    assert len(encoded) == 1

    app.openapi_schema = None
    assert client.get("/openapi.json").status_code == 200
    assert len(encoded) == 2


def test_no_route_is_added_without_a_schema_url() -> None:
    client = TestClient(gateway_main._GatewayApp(openapi_url=None))

    assert client.get("/openapi.json").status_code == 404
