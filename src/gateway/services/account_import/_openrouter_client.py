"""The reads the importer makes at OpenRouter, and nothing else.

A Gateway with an anticorruption layer: OpenRouter's statuses become this
domain's errors, and no body OpenRouter sends back reaches a message or a log.
The key is sent as a bearer on each request and never logged.
"""

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, SecretStr, TypeAdapter, ValidationError

from gateway.core.outbound_proxy import environment_proxy
from gateway.core.retry_after import bounded_retry_after
from gateway.exceptions.account_import_exceptions import (
    ImportSourceKeyRejectedError,
    ImportSourceRateLimitedError,
    ImportSourceUnavailableError,
)
from gateway.log_config import logger
from gateway.schemas.account_import import (
    MAX_PLAN_KEYS,
    MAX_PLAN_PROVIDER_KEYS,
    MAX_PLAN_WORKSPACES,
    CoverageEntity,
    NotReadReason,
)
from gateway.services.account_import._openrouter_snapshot import (
    OpenRouterByok,
    OpenRouterCredits,
    OpenRouterKeyInfo,
    OpenRouterListedKey,
    OpenRouterSnapshot,
    OpenRouterWorkspace,
)

CONNECT_TIMEOUT_SECONDS = 5.0
READ_TIMEOUT_SECONDS = 15.0
WHOLE_READ_SECONDS = 60.0
MAX_BODY_BYTES = 4 * 1024 * 1024
RATE_LIMIT_RETRIES = 3
MAX_RETRY_DELAY_SECONDS = 10.0
# /keys pages by 100 and takes no page size, and /byok is asked for as many, so a short page is the last one.
# The account's read stops at MAX_PLAN_KEYS keys and MAX_PLAN_PROVIDER_KEYS provider keys, which bounds the pages.
PAGE_SIZE = 100

Sleep = Callable[[float], Awaitable[None]]
_Model = TypeVar("_Model", bound=BaseModel)
_Listed = TypeVar("_Listed", OpenRouterListedKey, OpenRouterByok)


class OpenRouterClient:
    """Read an OpenRouter account with a key the caller pastes."""

    def __init__(
        self, base_url: str, *, transport: httpx.AsyncBaseTransport | None = None, sleep: Sleep = asyncio.sleep
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._transport = transport
        self._sleep = sleep

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(READ_TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS),
            follow_redirects=False,
            trust_env=False,
            transport=self._transport,
            proxy=None if self._transport is not None else environment_proxy(self._base_url),
        )

    async def read_key(self, token: SecretStr) -> OpenRouterKeyInfo:
        """``GET /key``: what the key is.

        Raises:
            ImportSourceKeyRejectedError: OpenRouter refused the key.
            ImportSourceRateLimitedError: OpenRouter kept rate-limiting it.
            ImportSourceUnavailableError: OpenRouter could not be read.
        """
        async with self._session() as client:
            return await self._read_key(client, token)

    async def read_account(self, token: SecretStr) -> OpenRouterSnapshot:
        """Read everything the key can see: itself, and with a management key its workspaces' keys and BYOK.

        A read the key may not make lands in ``not_read`` rather than failing.

        Raises:
            ImportSourceKeyRejectedError: OpenRouter refused the key.
            ImportSourceRateLimitedError: OpenRouter kept rate-limiting it.
            ImportSourceUnavailableError: OpenRouter could not be read.
        """
        async with self._session() as client:
            info = await self._read_key(client, token)
            if not info.is_management:
                return OpenRouterSnapshot(key=info, scope="key")
            snapshot = OpenRouterSnapshot(key=info, scope="organization")
            workspaces = await self._get(client, token, "/workspaces", {"limit": MAX_PLAN_WORKSPACES, "offset": 0})
            if workspaces is None:
                snapshot.scope = "workspace"
                snapshot.not_read.append(("workspaces", "workspace_scoped_key"))
                workspace_ids: list[str | None] = [info.workspace_id]
            else:
                listed, total = _list_of(workspaces, OpenRouterWorkspace)
                snapshot.workspaces = listed[:MAX_PLAN_WORKSPACES]
                if max(len(listed), total or 0) > MAX_PLAN_WORKSPACES:
                    snapshot.not_read.append(("workspaces", "truncated"))
                workspace_ids = [workspace.id for workspace in snapshot.workspaces]
            for workspace_id in workspace_ids:
                await self._read_workspace(client, token, workspace_id, snapshot)
            credits = await self._get(client, token, "/credits", {})
            if credits is None:
                reason: NotReadReason = "workspace_scoped_key" if snapshot.scope == "workspace" else "forbidden"
                snapshot.not_read.append(("credits", reason))
            else:
                snapshot.credits = _one(credits, OpenRouterCredits)
            return snapshot

    @asynccontextmanager
    async def _session(self) -> AsyncIterator[httpx.AsyncClient]:
        """A client whose whole read, every request and retry wait included, runs under one deadline."""
        try:
            async with asyncio.timeout(WHOLE_READ_SECONDS), self._client() as client:
                yield client
        except TimeoutError:
            raise ImportSourceUnavailableError("the read took too long") from None

    async def _read_key(self, client: httpx.AsyncClient, token: SecretStr) -> OpenRouterKeyInfo:
        payload = await self._get(client, token, "/key", {})
        if payload is None:
            raise ImportSourceKeyRejectedError
        return _one(payload, OpenRouterKeyInfo)

    async def _read_workspace(
        self, client: httpx.AsyncClient, token: SecretStr, workspace_id: str | None, snapshot: OpenRouterSnapshot
    ) -> None:
        scoped: dict[str, Any] = {} if workspace_id is None else {"workspace_id": workspace_id}
        keys_before, byok_before = len(snapshot.keys), len(snapshot.byok)
        keys = {**scoped, "include_disabled": "false", "include_expired": "false"}
        await self._read_pages(
            client, token, "/keys", keys, OpenRouterListedKey, into=snapshot.keys, entity="keys", snapshot=snapshot
        )
        byok = {**scoped, "limit": PAGE_SIZE}
        await self._read_pages(
            client, token, "/byok", byok, OpenRouterByok, into=snapshot.byok, entity="provider_keys", snapshot=snapshot
        )
        for key in snapshot.keys[keys_before:]:
            key.workspace_id = key.workspace_id or workspace_id
        for credential in snapshot.byok[byok_before:]:
            credential.workspace_id = credential.workspace_id or workspace_id

    async def _read_pages(
        self,
        client: httpx.AsyncClient,
        token: SecretStr,
        path: str,
        params: dict[str, Any],
        model: type[_Listed],
        *,
        into: list[_Listed],
        entity: CoverageEntity,
        snapshot: OpenRouterSnapshot,
    ) -> None:
        """Page through one list into ``into`` until the list ends or the plan's cap for it is reached.

        A page that does not fit is cut and the list recorded as truncated, so a row never goes missing unsaid.
        """
        cap = MAX_PLAN_KEYS if entity == "keys" else MAX_PLAN_PROVIDER_KEYS
        offset = 0
        while (entity, "truncated") not in snapshot.not_read:
            payload = await self._get(client, token, path, {**params, "offset": offset})
            if payload is None:
                _not_read(snapshot, entity, "forbidden")
                return
            rows, total = _list_of(payload, model, PAGE_SIZE)
            room = cap - len(into)
            into.extend(rows[:room])
            if len(rows) > room:
                _not_read(snapshot, entity, "truncated")
            offset += len(rows)
            if len(rows) < PAGE_SIZE or (total is not None and offset >= total):
                return

    async def _get(self, client: httpx.AsyncClient, token: SecretStr, path: str, params: dict[str, Any]) -> Any | None:
        """The ``data`` OpenRouter answered at ``path``, or None when it refused the key that one read (403).

        A 401 refuses the key everywhere, so it raises rather than returning None.
        """
        headers = {"Authorization": f"Bearer {token.get_secret_value()}", "Accept": "application/json"}
        for attempt in range(RATE_LIMIT_RETRIES + 1):
            try:
                async with client.stream("GET", path, params=params, headers=headers) as response:
                    status = response.status_code
                    logger.info("OpenRouter import read %s answered %s", path, status)
                    if status == httpx.codes.TOO_MANY_REQUESTS:
                        delay = _retry_delay(response.headers.get("Retry-After"), attempt)
                    elif status == httpx.codes.OK:
                        body = await _read_capped(response)
                        return _data(body)
                    elif status == httpx.codes.UNAUTHORIZED:
                        raise ImportSourceKeyRejectedError
                    elif status == httpx.codes.FORBIDDEN:
                        return None
                    else:
                        raise ImportSourceUnavailableError(f"{path} answered {status}")
            except httpx.HTTPError as exc:
                raise ImportSourceUnavailableError(f"{path} failed with {type(exc).__name__}") from None
            if attempt == RATE_LIMIT_RETRIES:
                break
            await self._sleep(delay)
        raise ImportSourceRateLimitedError


def _retry_delay(raw: str | None, attempt: int) -> float:
    bounded = bounded_retry_after(raw)
    delay = float(bounded) if bounded is not None else float(2 ** (attempt + 1))
    return min(delay, MAX_RETRY_DELAY_SECONDS)


async def _read_capped(response: httpx.Response) -> bytes:
    body = bytearray()
    async for chunk in response.aiter_bytes():
        body.extend(chunk)
        if len(body) > MAX_BODY_BYTES:
            raise ImportSourceUnavailableError("the answer was too large")
    return bytes(body)


def _not_read(snapshot: OpenRouterSnapshot, entity: CoverageEntity, reason: NotReadReason) -> None:
    if (entity, reason) not in snapshot.not_read:
        snapshot.not_read.append((entity, reason))


def _data(body: bytes) -> Any:
    try:
        parsed = json.loads(body)
    except (ValueError, RecursionError):
        raise ImportSourceUnavailableError("the answer was not JSON") from None
    if not isinstance(parsed, dict) or "data" not in parsed:
        raise ImportSourceUnavailableError("the answer had no data")
    return {"data": parsed["data"], "total_count": parsed.get("total_count")}


def _one(payload: Any, model: type[_Model]) -> _Model:
    try:
        return model.model_validate(payload["data"])
    except ValidationError:
        raise ImportSourceUnavailableError("the answer was not understood") from None


def _list_of(payload: Any, model: type[_Model], page_size: int | None = None) -> tuple[list[_Model], int | None]:
    """The rows of a list answer, refusing a page longer than ``page_size``."""
    try:
        rows = TypeAdapter(list[model]).validate_python(payload["data"])  # type: ignore[valid-type]
    except ValidationError:
        raise ImportSourceUnavailableError("the answer was not understood") from None
    if page_size is not None and len(rows) > page_size:
        raise ImportSourceUnavailableError("the answer was not understood")
    total = payload.get("total_count")
    return rows, total if isinstance(total, int) else None
