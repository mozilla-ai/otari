"""Caller-orchestrated tools for stored Otari MCP servers."""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from collections.abc import Callable
from copy import deepcopy
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote
from uuid import UUID, uuid4

import httpx
from langchain_core.tools import BaseTool, BaseToolkit, ToolException
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from ._config import gateway_settings

if TYPE_CHECKING:
    from . import ChatOtari

_Authorize = Callable[[str, str, str, dict[str, Any], str], bool]
_UNKNOWN = "Otari MCP execution outcome_unknown. Do not retry automatically."


class OtariMCPSignInRequired(ToolException):
    """The authenticated user needs to connect their stored MCP account."""

    def __init__(self, url: str | None) -> None:
        super().__init__("Otari MCP sign-in required. Execution not_started.")
        self.sign_in_url = SecretStr(url) if url else None


def _check_sign_in(response: httpx.Response) -> None:
    if response.status_code != 403:
        return
    try:
        body = response.json()
    except (ValueError, RecursionError):
        return
    if (
        isinstance(body, dict)
        and body.get("code") == "mcp_sign_in_required"
        and body.get("execution_state") == "not_started"
    ):
        url = body.get("sign_in_url")
        raise OtariMCPSignInRequired(url if isinstance(url, str) else None)


class _Definition(BaseModel):
    name: str = Field(min_length=1, max_length=256)
    description: str | None = None
    input_schema: dict[str, Any]


class _Catalog(BaseModel):
    server_id: UUID
    server_revision: str = Field(pattern=r"^[A-Za-z0-9._:\-]{1,128}$")
    tools: list[_Definition]
    warnings: list[dict[str, Any]] = Field(default_factory=list)


_SCHEMA_MAPS = {"properties", "patternProperties", "dependentSchemas", "dependencies"}
# They describe a value without constraining it, so the one beside a "$ref" wins.
_ANNOTATIONS = {"title", "description", "default", "examples", "deprecated", "readOnly", "writeOnly", "$comment"}
_SCHEMA_KEYS = {
    "additionalProperties",
    "unevaluatedProperties",
    "propertyNames",
    "contains",
    "items",
    "prefixItems",
    "additionalItems",
    "unevaluatedItems",
    "allOf",
    "anyOf",
    "oneOf",
    "not",
    "if",
    "then",
    "else",
    "contentSchema",
}


def _pointer(root: dict[str, Any], ref: str) -> dict[str, Any]:
    if not ref.startswith("#") or re.search(r"%(?![0-9a-fA-F]{2})", ref):
        raise ValueError
    path = unquote(ref[1:], errors="strict")
    if not path.startswith("/"):
        raise ValueError
    target: Any = root
    for part in path[1:].split("/"):
        if re.search(r"~(?![01])", part):
            raise ValueError
        key = part.replace("~1", "/").replace("~0", "~")
        if isinstance(target, dict):
            target = target.get(key)
        elif isinstance(target, list) and re.fullmatch(r"0|[1-9][0-9]*", key) and int(key) < len(target):
            target = target[int(key)]
        else:
            raise ValueError
    if not isinstance(target, dict):
        raise ValueError
    return target


def _expand_schema(root: dict[str, Any]) -> dict[str, Any]:
    """Inline local object references before LangChain converts the tool schema."""
    # A small catalog can reference the same subtree many times. Charge each
    # visit, including pointer traversal, before constructing the expanded tree.
    remaining = 64 * 1024

    def charge(size: int) -> None:
        nonlocal remaining
        remaining -= size
        if remaining < 0:
            raise ValueError

    def expand(node: Any, depth: int, *, schema_map: bool = False, literal: bool = False) -> Any:
        if depth > 32:
            raise ValueError
        charge(1)
        if isinstance(node, list):
            return [expand(item, depth + 1, literal=literal) for item in node]
        if not isinstance(node, dict):
            charge(len(json.dumps(node)))
            return node
        result = {}
        if depth and not literal and not schema_map and "$id" in node:
            raise ValueError
        if not literal and not schema_map and "$ref" in node:
            ref = node["$ref"]
            if not isinstance(ref, str):
                raise ValueError
            charge(len(ref))
            result = expand(_pointer(root, ref), depth + 1)
            # A sibling constraint and its referenced counterpart must both hold.
            if any(key in result and result[key] != value for key, value in node.items() if key not in _ANNOTATIONS):
                raise ValueError
        for key, value in node.items():
            if not literal and not schema_map and key in ("$ref", "$defs", "definitions"):
                continue
            charge(len(json.dumps(key)) + 1)
            if not literal and (schema_map or key in _SCHEMA_KEYS):
                result[key] = expand(value, depth + 1)
            elif not literal and key in _SCHEMA_MAPS:
                result[key] = expand(value, depth + 1, schema_map=True)
            else:
                # Defaults, examples and extension data are literal JSON, even when they contain "$ref".
                result[key] = expand(value, depth + 1, literal=True)
        return result

    return expand(root, 0)


def _alias(server_id: UUID, name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]", "_", name)[:43]
    digest = hashlib.sha256(server_id.bytes + name.encode()).hexdigest()[:16]
    return f"mcp_{slug}_{digest}"


def _result(response: httpx.Response) -> dict[str, Any]:
    _check_sign_in(response)
    try:
        body = response.json()
    except (ValueError, RecursionError):
        raise ToolException(_UNKNOWN) from None
    if not isinstance(body, dict):
        raise ToolException(_UNKNOWN)
    if not response.is_success:
        if body.get("execution_state") == "not_started":
            hint = {
                "mcp_server_changed": "Rediscover tools and obtain fresh authorization.",
                "mcp_tool_not_allowed": "Tool access denied.",
            }.get(str(body.get("code")), "")
            raise ToolException(f"Otari MCP execution not_started (HTTP {response.status_code}). {hint}".rstrip())
        raise ToolException(_UNKNOWN)
    if body.get("isError") is True:
        raise ToolException("The MCP server reported a tool error. Do not retry automatically.")
    if body.get("isError", False) is not False or not isinstance(body.get("content"), list):
        raise ToolException(_UNKNOWN)
    return {key: body[key] for key in ("content", "structuredContent", "isError", "resultType") if key in body}


class OtariMCPToolkit(BaseToolkit):
    """Require authorize(server_id, revision, remote_name, arguments, execution_id) to return True."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)
    server_id: UUID
    authorize: _Authorize = Field(exclude=True, repr=False)
    api_key: SecretStr = Field(exclude=True, repr=False)
    base_url: str = Field(exclude=True, repr=False)

    def __init__(self, *, server_id: str | UUID, authorize: _Authorize, **kwargs: Any) -> None:
        super().__init__(server_id=server_id, authorize=authorize, **gateway_settings(kwargs))

    @classmethod
    def from_chat(cls, chat: ChatOtari, *, server_id: str | UUID, authorize: _Authorize) -> OtariMCPToolkit:
        """Reuse the chat model's resolved static Otari credentials."""
        if not chat.openai_api_base or not isinstance(chat.openai_api_key, SecretStr):
            raise ValueError("from_chat() requires a resolved API root and a static Otari key.")
        return cls(server_id=server_id, authorize=authorize, api_key=chat.openai_api_key, base_url=chat.openai_api_base)

    def _request(self, client: httpx.Client | httpx.AsyncClient, body: dict[str, Any] | None = None) -> httpx.Request:
        endpoint = "execute" if body is not None else f"servers/{self.server_id}/tools"
        return client.build_request(
            "POST" if body is not None else "GET",
            f"{self.base_url.rstrip('/')}/mcp/{endpoint}",
            headers={"Authorization": f"Bearer {self.api_key.get_secret_value()}"},
            json=body,
        )

    def _send(self, body: dict[str, Any] | None = None) -> httpx.Response:
        try:
            with httpx.Client(
                timeout=60 if body is not None else 30, trust_env=httpx.URL(self.base_url).scheme == "https"
            ) as client:
                return client.send(self._request(client, body))
        except (httpx.HTTPError, httpx.InvalidURL, ValueError):
            raise ToolException(_UNKNOWN if body is not None else "Otari MCP discovery failed.") from None

    async def _asend(self, body: dict[str, Any] | None = None) -> httpx.Response:
        try:
            async with httpx.AsyncClient(
                timeout=60 if body is not None else 30, trust_env=httpx.URL(self.base_url).scheme == "https"
            ) as client:
                return await client.send(self._request(client, body))
        except (httpx.HTTPError, httpx.InvalidURL, ValueError):
            raise ToolException(_UNKNOWN if body is not None else "Otari MCP discovery failed.") from None

    def get_tools(self) -> list[BaseTool]:
        return self._tools(self._send())

    async def aget_tools(self) -> list[BaseTool]:
        return self._tools(await self._asend())

    def _tools(self, response: httpx.Response) -> list[BaseTool]:
        _check_sign_in(response)
        if not response.is_success:
            raise ToolException(f"Otari MCP discovery failed (HTTP {response.status_code}).")
        try:
            catalog = _Catalog.model_validate_json(response.content)
        except ValueError:
            raise ToolException("Invalid Otari MCP catalog.") from None
        if catalog.server_id != self.server_id:
            raise ToolException("Unexpected Otari MCP server.")
        if catalog.warnings:
            warnings.warn(f"Otari omitted {len(catalog.warnings)} MCP tool(s) during discovery.", stacklevel=3)
        tools: dict[str, BaseTool] = {}
        for definition in catalog.tools:
            alias = _alias(self.server_id, definition.name)
            schema = definition.input_schema
            if alias in tools:
                raise ToolException("Ambiguous MCP tool name.")
            try:
                schema = _expand_schema(schema)
            except ValueError:
                warnings.warn(f"Skipping MCP tool {alias} with an invalid or oversized schema.", stacklevel=3)
                continue
            if (
                not isinstance(schema, dict)
                or schema.get("type", "object") != "object"
                or not isinstance(schema.get("properties", {}), dict)
            ):
                warnings.warn(f"Skipping MCP tool {alias} with an unsupported schema.", stacklevel=3)
                continue
            schema.setdefault("type", "object")
            schema.setdefault("properties", {})
            tools[alias] = _MCPTool(
                name=alias,
                description=definition.description or definition.name,
                args_schema=schema,
                toolkit=self,
                server_revision=catalog.server_revision,
                remote_name=definition.name,
            )
        return list(tools.values())


class _MCPTool(BaseTool):
    toolkit: OtariMCPToolkit = Field(exclude=True, repr=False, frozen=True)
    server_revision: str = Field(frozen=True)
    remote_name: str = Field(frozen=True)

    def as_openai_tool(self) -> dict[str, Any]:
        """Pass the expanded schema to a chat model without another reference resolution pass."""
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": deepcopy(self.args_schema)},
        }

    def _check_call(self, value: Any) -> None:
        # BaseTool unwraps a ToolCall without checking which tool it names.
        if isinstance(value, dict) and value.get("type") == "tool_call":
            if value.get("name") != self.name:
                raise ToolException("Mismatched MCP tool call.")
            if not isinstance(value.get("args"), dict) or "id" not in value:
                raise ToolException("Invalid MCP tool call.")

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        self._check_call(input)
        return super().invoke(input, config, **kwargs)

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        self._check_call(input)
        return await super().ainvoke(input, config, **kwargs)

    def _body(self, arguments: dict[str, Any]) -> dict[str, Any]:
        # A policy may retain or mutate its input. Dispatch only the snapshot it saw.
        try:
            snapshot = json.dumps(arguments, allow_nan=False)
        except (ValueError, TypeError, RecursionError):
            raise ToolException("Expected JSON arguments for an MCP tool.") from None
        server_id = str(self.toolkit.server_id)
        execution_id = str(uuid4())
        try:
            allowed = self.toolkit.authorize(
                server_id, self.server_revision, self.remote_name, json.loads(snapshot), execution_id
            )
        except Exception:
            raise ToolException("MCP authorization failed.") from None
        if allowed is not True:
            raise ToolException("MCP tool call denied.")
        return {
            "mcp_server_id": server_id,
            "server_revision": self.server_revision,
            "tool_name": self.remote_name,
            "arguments": json.loads(snapshot),
            "client_execution_id": execution_id,
        }

    def _run(self, /, **arguments: Any) -> dict[str, Any]:
        return _result(self.toolkit._send(self._body(arguments)))

    async def _arun(self, /, **arguments: Any) -> dict[str, Any]:
        return _result(await self.toolkit._asend(self._body(arguments)))
