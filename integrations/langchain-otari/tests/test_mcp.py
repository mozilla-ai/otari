from __future__ import annotations

import asyncio
import json
import re
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from langchain_core.load import dumps
from langchain_core.tools import ToolException
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_otari import ChatOtari, OtariMCPToolkit
from langchain_otari.mcp import OtariMCPSignInRequired

SERVER = str(uuid4())
SCHEMA = {"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]}
CATALOG = {
    "server_id": SERVER,
    "server_revision": "rev-1",
    "tools": [{"name": name, "input_schema": SCHEMA} for name in ("a.b", "a/b", "x" * 256)],
}
RESULT = {"content": [{"type": "text", "text": "ok"}], "structuredContent": {"number": 42}, "isError": False}


@pytest.fixture
def requests(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    monkeypatch.setenv("OTARI_API_KEY", "project-secret")
    monkeypatch.setenv("OTARI_BASE_URL", "https://gateway.example/api/v1/")
    seen = []

    def send(client: httpx.Client | httpx.AsyncClient, request: httpx.Request) -> httpx.Response:
        assert request.extensions["timeout"]["read"] == (30 if request.method == "GET" else 60)
        seen.append(request)
        return httpx.Response(200, json=CATALOG if request.method == "GET" else RESULT)

    async def asend(client: httpx.AsyncClient, request: httpx.Request) -> httpx.Response:
        return send(client, request)

    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setattr(httpx.AsyncClient, "send", asend)
    return seen


@pytest.mark.parametrize("asynchronous", [False, True])
def test_exact_execution(requests: list[httpx.Request], asynchronous: bool) -> None:
    arguments = {"title": "approved", "self": 1, "tool_name": "other", "server_revision": "other", "api_key": "arg"}
    approvals = []

    def approve(*args: Any) -> bool:
        approvals.append(args)
        return args[:-1] == (SERVER, "rev-1", "a/b", arguments)

    chat = ChatOtari(model="alias", base_url="https://chat.example/v1/", api_key="chat-secret")
    kit = OtariMCPToolkit.from_chat(chat, server_id=SERVER, authorize=approve)
    assert not requests
    tools = asyncio.run(kit.aget_tools()) if asynchronous else kit.get_tools()
    assert len({tool.name for tool in tools}) == 3
    assert all(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", tool.name) for tool in tools)
    tool = tools[1]
    assert convert_to_openai_tool(tool)["function"]["parameters"] == SCHEMA
    for serialized in (repr(kit), kit.model_dump_json(), repr(tool), dumps(tool), tool.model_dump_json()):
        assert "chat-secret" not in serialized and "chat.example" not in serialized
    assert len(requests) == 1
    assert str(requests[0].url) == f"https://chat.example/v1/mcp/servers/{SERVER}/tools"
    with pytest.raises(ToolException, match="denied"):
        tools[0].invoke(arguments)
    assert len(requests) == 1
    ids = set()
    for _ in range(2):
        result = asyncio.run(tool.ainvoke(arguments)) if asynchronous else tool.invoke(arguments)
        assert result == RESULT
        request = requests[-1]
        assert request.method == "POST"
        assert str(request.url) == "https://chat.example/v1/mcp/execute"
        body = json.loads(request.content)
        assert approvals[-1][-1] == body["client_execution_id"]
        ids.add(UUID(body.pop("client_execution_id")))
        assert body == {"mcp_server_id": SERVER, "server_revision": "rev-1", "tool_name": "a/b", "arguments": arguments}
    assert len(ids) == 2
    assert len(approvals) == len(requests) == 3
    assert all(r.headers["authorization"] == "Bearer chat-secret" for r in requests)


def test_policy_snapshot(requests: list[httpx.Request]) -> None:
    def approve(server: str, revision: str, name: str, args: dict[str, Any], execution_id: str) -> bool:
        args["nested"].clear()
        return True

    tool = OtariMCPToolkit(server_id=SERVER, authorize=approve).get_tools()[0]
    call = {"type": "tool_call", "name": tool.name, "id": "call-1", "args": {"nested": {"a": 1}}}
    assert tool.invoke(call).tool_call_id == "call-1"
    assert json.loads(requests[-1].content)["arguments"] == {"nested": {"a": 1}}


@pytest.mark.parametrize(
    "change",
    [
        {"server_id": str(uuid4())},
        {"server_revision": ""},
        {"tools": CATALOG["tools"] * 2},
        {"tools": [{"name": "bad", "input_schema": "project-secret"}]},
    ],
)
def test_invalid_catalog(
    monkeypatch: pytest.MonkeyPatch, requests: list[httpx.Request], change: dict[str, Any]
) -> None:
    monkeypatch.setattr(httpx.Client, "send", lambda *_: httpx.Response(200, json=CATALOG | change))
    with pytest.raises(ToolException) as error:
        OtariMCPToolkit(server_id=SERVER, authorize=lambda *_: True).get_tools()
    assert "project-secret" not in str(error.value)


@pytest.mark.parametrize(
    ("status", "data", "message"),
    [
        (409, {"execution_state": "not_started", "code": "mcp_server_changed"}, "Rediscover"),
        (403, {"execution_state": "not_started", "code": "project-secret"}, "not_started"),
        (502, {"execution_state": "outcome_unknown"}, "outcome_unknown"),
        (200, {"isError": True, "content": []}, "tool error"),
        (200, {}, "outcome_unknown"),
        (0, {}, "outcome_unknown"),
    ],
)
def test_no_retry(
    monkeypatch: pytest.MonkeyPatch, requests: list[httpx.Request], status: int, data: dict[str, Any], message: str
) -> None:
    tool = OtariMCPToolkit(server_id=SERVER, authorize=lambda *_: True).get_tools()[0]

    def send(client: httpx.Client, request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if not status:
            raise httpx.ReadTimeout("project-secret")
        return httpx.Response(status, json=data | {"detail": "project-secret"})

    monkeypatch.setattr(httpx.Client, "send", send)
    with pytest.raises(ToolException, match=message) as error:
        tool.invoke({})
    assert "project-secret" not in str(error.value)
    assert len(requests) == 2


def test_managed_servers() -> None:
    extra = {"other": True}
    model = ChatOtari(model="alias", api_key="key", mcp_server_ids=[SERVER], extra_body=extra)
    assert json.loads(dumps(model))["kwargs"]["mcp_server_ids"] == [SERVER]
    assert model._get_request_payload("hi")["extra_body"] == {**extra, "mcp_server_ids": [SERVER]}
    assert model._get_request_payload("hi", mcp_server_ids=[])["extra_body"] == {**extra, "mcp_server_ids": []}
    assert model._get_request_payload("hi", mcp_server_ids=None)["extra_body"] == extra == {"other": True}
    for invalid in (["bad"], [SERVER] * 51):
        with pytest.raises(ValueError):
            model._get_request_payload("hi", mcp_server_ids=invalid)


def test_wrong_target_and_policy_failure(requests: list[httpx.Request]) -> None:
    def approve(*args: Any) -> bool:
        raise RuntimeError("project-secret")

    tool = OtariMCPToolkit(server_id=SERVER, authorize=approve).get_tools()[0]
    call = {"type": "tool_call", "name": "other", "id": "call-1", "args": {}}
    with pytest.raises(ToolException, match="Mismatched"):
        asyncio.run(tool.ainvoke(call))
    with pytest.raises(ToolException, match="authorization failed") as error:
        tool.invoke({})
    assert "project-secret" not in str(error.value)
    assert len(requests) == 1


def test_discovery_omissions_and_implicit_object(monkeypatch, requests):
    catalog = CATALOG | {
        "tools": [{"name": "ping", "input_schema": {}}],
        "warnings": [{"tool_name": "private", "code": "unsupported_schema"}],
    }
    monkeypatch.setattr(httpx.Client, "send", lambda *_: httpx.Response(200, json=catalog))
    with pytest.warns(UserWarning, match="omitted 1") as caught:
        (tool,) = OtariMCPToolkit(server_id=SERVER, authorize=lambda *_: True).get_tools()
    assert "private" not in str(caught[0].message)
    assert tool.args == {}


@pytest.mark.parametrize("args", [None, [], "bad"])
def test_malformed_tool_call(requests, args):
    tool = OtariMCPToolkit(server_id=SERVER, authorize=lambda *_: pytest.fail("unexpected approval")).get_tools()[0]
    call = {"type": "tool_call", "name": tool.name, "id": "call-1", "args": args}
    with pytest.raises(ToolException, match="Invalid MCP"):
        tool.invoke(call)
    with pytest.raises(ToolException, match="Invalid MCP"):
        asyncio.run(tool.ainvoke(call))
    assert len(requests) == 1


def test_root_reference_and_incompatible_sibling(monkeypatch, requests):
    schema = {"$ref": "#/$defs/Arguments", "$defs": {"Arguments": SCHEMA}}
    catalog = CATALOG | {
        "tools": [
            {"name": "bad", "input_schema": {"type": "string"}},
            {"name": "good", "input_schema": schema},
        ]
    }
    monkeypatch.setattr(httpx.Client, "send", lambda *_: httpx.Response(200, json=catalog))
    with pytest.warns(UserWarning, match="unsupported schema"):
        (tool,) = OtariMCPToolkit(server_id=SERVER, authorize=lambda *_: True).get_tools()
    assert tool.args == SCHEMA["properties"]
    parameters = convert_to_openai_tool(tool)["function"]["parameters"]
    assert parameters["properties"] == SCHEMA["properties"]
    assert parameters["required"] == SCHEMA["required"]


@pytest.mark.parametrize("discovery", [False, True])
def test_sign_in_handoff(monkeypatch, requests, discovery):
    kit = OtariMCPToolkit(server_id=SERVER, authorize=lambda *_: True)
    tool = kit.get_tools()[0]
    link = "https://gateway.example/sign-in?token=private"
    data = {"code": "mcp_sign_in_required", "execution_state": "not_started", "sign_in_url": link}
    monkeypatch.setattr(httpx.Client, "send", lambda *_: httpx.Response(403, json=data))
    with pytest.raises(OtariMCPSignInRequired) as caught:
        if discovery:
            kit.get_tools()
        else:
            tool.invoke({})
    assert caught.value.sign_in_url.get_secret_value() == link
    assert "private" not in repr(caught.value) + str(caught.value) + repr(vars(caught.value))


@pytest.mark.parametrize("asynchronous", [False, True])
def test_bad_references_do_not_hide_other_tools(monkeypatch, requests, asynchronous):
    definitions = {"leaf": {"type": "string", "description": "x" * 2048}}
    previous = "leaf"
    for index in range(10):
        child = {"$ref": f"#/$defs/{previous}"}
        previous = str(index)
        definitions[previous] = {"type": "object", "properties": {"a": child, "b": child}}
    shared = {"$defs": definitions, "$ref": f"#/$defs/{previous}"}
    invalid = [
        {"$ref": None},
        {"$ref": 5},
        {"$ref": "#/missing"},
        {"properties": {"payload": {"$id": "urn:child", "type": "object"}}},
        {"$defs": {"A": {"required": ["y"]}}, "$ref": "#/$defs/A", "required": ["x"]},
        {"$defs": {"A": SCHEMA}, "$ref": "#/$defs/A", "properties": {"x": {"type": "integer"}}},
        {"$ref": "#/allOf/01", "allOf": [SCHEMA, SCHEMA]},
        {"$ref": "#/allOf/1", "allOf": [SCHEMA]},
        {"$ref": "#/allOf/-1", "allOf": [SCHEMA]},
        {"$ref": "#/$defs/%FF"},
        {"$defs": {"loop": {"$ref": "#/$defs/loop"}}, "$ref": "#/$defs/loop"},
        shared,
        {"$defs": definitions, "properties": {"nested": {"$ref": shared["$ref"]}}},
    ]
    tools = [{"name": f"bad{i}", "input_schema": schema} for i, schema in enumerate(invalid)]
    tools.append({"name": "good", "input_schema": SCHEMA})
    catalog = CATALOG | {"tools": tools}

    async def asend(*_):
        return httpx.Response(200, json=catalog)

    monkeypatch.setattr(httpx.Client, "send", lambda *_: httpx.Response(200, json=catalog))
    monkeypatch.setattr(httpx.AsyncClient, "send", asend)
    kit = OtariMCPToolkit(server_id=SERVER, authorize=lambda *_: True)
    with pytest.warns(UserWarning, match="invalid or oversized") as caught:
        (tool,) = asyncio.run(kit.aget_tools()) if asynchronous else kit.get_tools()
    assert len(caught) == len(invalid)
    assert convert_to_openai_tool(tool)["function"]["parameters"] == SCHEMA


@pytest.mark.parametrize("ref", ["#/$defs/Arg%20Type", "#%2F$defs%2FArg%20Type", "#/allOf/0", "#/$defs/a~1b~0c"])
def test_schema_pointer_preserves_literals_and_argument_names(monkeypatch, requests, ref):
    literal = {"$ref": "#/components/schemas/Widget"}
    properties = {
        "$ref": {"type": "string"},
        "payload": {"type": "object", "default": literal, "examples": [literal], "const": literal, "enum": [literal]},
        "nested": {"$ref": "#/$defs/Number"},
    }
    target = {"type": "object", "properties": properties}
    schema = {
        "$ref": ref,
        "$defs": {"Arg Type": target, "a/b~c": target, "Number": {"type": "integer"}},
        "allOf": [target],
    }
    catalog = CATALOG | {"tools": [{"name": "good", "input_schema": schema}]}
    monkeypatch.setattr(httpx.Client, "send", lambda *_: httpx.Response(200, json=catalog))
    (tool,) = OtariMCPToolkit(server_id=SERVER, authorize=lambda *_: True).get_tools()
    expected = properties | {"nested": {"type": "integer"}}
    assert tool.args == expected
    bound = ChatOtari(model="alias").bind_tools([tool])
    assert bound.kwargs["tools"][0]["function"]["parameters"]["properties"] == expected


def test_a_reference_keeps_the_description_beside_it(monkeypatch, requests):
    address = {"title": "Address", "description": "Any address.", "type": "object", "properties": {}, "readOnly": True}
    beside = {"title": "Home", "description": "Home address", "default": {}, "readOnly": False}
    schema = {
        "type": "object",
        "properties": {"home": {"$ref": "#/$defs/Address"} | beside},
        "$defs": {"Address": address},
    }
    catalog = CATALOG | {"tools": [{"name": "good", "input_schema": schema}]}
    monkeypatch.setattr(httpx.Client, "send", lambda *_: httpx.Response(200, json=catalog))
    (tool,) = OtariMCPToolkit(server_id=SERVER, authorize=lambda *_: True).get_tools()
    assert tool.args == {"home": address | beside}


@pytest.mark.parametrize("strict", [True, False])
def test_strict_binding_preserves_original_schema(requests, strict):
    tool = OtariMCPToolkit(server_id=SERVER, authorize=lambda *_: True).get_tools()[0]
    bound = ChatOtari(model="alias").bind_tools([tool], strict=strict)
    function = bound.kwargs["tools"][0]["function"]
    assert function["strict"] is strict
    if strict:
        assert function["parameters"]["additionalProperties"] is False
    assert tool.args_schema == SCHEMA


def test_conflicting_managed_server_selectors(requests):
    raw = {"mcp_server_ids": [str(uuid4())]}
    model = ChatOtari(model="alias", mcp_server_ids=[SERVER])
    with pytest.raises(ValueError, match="mcp_server_ids"):
        model._get_request_payload("hi", extra_body=raw)
    assert model._get_request_payload("hi", extra_body=raw, mcp_server_ids=None)["extra_body"] == raw


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]"])
def test_local_gateway_http(requests, host):
    model = ChatOtari(model="alias", base_url=f"http://{host}:8000/api/v1")
    OtariMCPToolkit.from_chat(model, server_id=SERVER, authorize=lambda *_: True)


def test_cleartext_gateway_requires_exact_trust(requests, monkeypatch):
    root = "http://internal.example/api/v1"
    monkeypatch.setenv("OTARI_BASE_URL", root)
    monkeypatch.setenv("OTARI_TRUSTED_HTTP_BASE_URL", root + "/other")
    with pytest.raises(ValueError, match="HTTPS"):
        ChatOtari(model="alias")
    with pytest.raises(ValueError, match="HTTPS"):
        OtariMCPToolkit(server_id=SERVER, authorize=lambda *_: True)
    monkeypatch.setenv("OTARI_TRUSTED_HTTP_BASE_URL", root)
    model = ChatOtari(model="alias")
    OtariMCPToolkit.from_chat(model, server_id=SERVER, authorize=lambda *_: True)
    monkeypatch.delenv("OTARI_TRUSTED_HTTP_BASE_URL")
    with pytest.raises(ValueError, match="HTTPS"):
        OtariMCPToolkit.from_chat(model, server_id=SERVER, authorize=lambda *_: True)


def test_multiple_trusted_http_gateways(requests, monkeypatch):
    roots = ["http://first.internal/v1", "http://second.internal/v1/"]
    monkeypatch.setenv("OTARI_TRUSTED_HTTP_BASE_URL", " ".join(roots))
    for root in roots:
        model = ChatOtari(model="alias", base_url=root)
        OtariMCPToolkit.from_chat(model, server_id=SERVER, authorize=lambda *_: True)
    with pytest.raises(ValueError, match="HTTPS"):
        ChatOtari(model="alias", base_url=roots[0] + "/other")


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]", "internal.example"])
def test_http_mcp_ignores_environment_proxy(monkeypatch, asynchronous, host):
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.example:8080")
    monkeypatch.setenv("NO_PROXY", "")
    url = f"http://{host}:8000/v1"
    if host == "internal.example":
        monkeypatch.setenv("OTARI_TRUSTED_HTTP_BASE_URL", url)
    chat = ChatOtari(model="alias", api_key="key", base_url=url)
    kit = OtariMCPToolkit.from_chat(chat, server_id=SERVER, authorize=lambda *_: True)

    def send(client, request):
        assert not client.trust_env
        return httpx.Response(200, json=CATALOG if request.method == "GET" else RESULT)

    async def asend(client, request):
        return send(client, request)

    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setattr(httpx.AsyncClient, "send", asend)
    if asynchronous:
        tool = asyncio.run(kit.aget_tools())[0]
        assert asyncio.run(tool.ainvoke({"title": "test"})) == RESULT
    else:
        tool = kit.get_tools()[0]
        assert tool.invoke({"title": "test"}) == RESULT
