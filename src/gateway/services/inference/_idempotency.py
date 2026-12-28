"""The stored body is encrypted with OTARI_SECRET_KEY; without that key nothing is stored."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, ClassVar

from any_llm import LLMProvider
from any_llm.types.completion import CreateEmbeddingResponse
from any_llm.types.image import ImagesResponse
from any_llm.types.rerank import RerankResponse as ProviderRerankResponse

from gateway.core.config import GatewayConfig
from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.core.unit_of_work import UnitOfWork
from gateway.log_config import logger
from gateway.models.inference import IdempotencyRecord, IdempotencyState
from gateway.repositories.inference import InferenceRepositories
from gateway.schemas.inference import CountryDatabaseStatus, EmbeddingResponse, RerankResponse
from gateway.services.inference._country_database import CountryDatabaseStore, CountryLimitedProviders
from gateway.services.inference._embeddings import embedding_provider_options
from gateway.services.inference._passthrough_responses import embeddings_response, images_response, rerank_response
from gateway.services.pricing_service import ResolvedPricing
from gateway.services.secret_box import (
    SecretBoxUnavailableError,
    SecretDecryptionError,
    decrypt_secret,
    encrypt_secret,
    secret_box_configured,
)

# After this many claim changes in a row between insert and read, the retry is answered as still in
# flight.
_CHANGES_BEFORE_CONFLICT = 3
_MAX_STORED_BODY_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class InvalidKey: ...


@dataclass(frozen=True)
class IdempotentRequest:
    MAX_KEY_LENGTH: ClassVar[int] = 255

    scope: str
    key: str
    request_hash: str
    user_id: str
    api_key_id: str | None

    @classmethod
    def of(
        cls,
        key: str,
        *,
        endpoint: str,
        body: bytes,
        options: Sequence[str | None],
        user_id: str,
        api_key_id: str | None,
    ) -> IdempotentRequest | InvalidKey:
        """A key belongs to the sending API key, or to the billed user for the master key, so two
        callers never share one.
        """
        if not _usable(key):
            return InvalidKey()
        return cls(
            scope=f"key:{api_key_id}" if api_key_id is not None else f"master:{user_id}",
            key=key,
            request_hash=_request_hash(endpoint, body, options),
            user_id=user_id,
            api_key_id=api_key_id,
        )


def _usable(key: str) -> bool:
    return (
        0 < len(key) <= IdempotentRequest.MAX_KEY_LENGTH and key.isascii() and key.isprintable() and key.strip() == key
    )


def _request_hash(endpoint: str, body: bytes, options: Sequence[str | None]) -> str:
    try:
        canonical = json.dumps(json.loads(body), sort_keys=True, separators=(",", ":")).encode()
    except ValueError:
        canonical = body
    encoded_options = json.dumps(list(options)).encode()
    return hashlib.sha256(endpoint.encode() + b"\n" + encoded_options + b"\n" + canonical).hexdigest()


@dataclass(frozen=True)
class Claimed:
    token: str


@dataclass(frozen=True)
class Replay:
    status_code: int
    body: str
    headers: dict[str, str]


@dataclass(frozen=True)
class KeyReused: ...


@dataclass(frozen=True)
class StillInFlight: ...


@dataclass(frozen=True)
class UnknownCaller: ...


@dataclass(frozen=True)
class BlockedCaller:
    external_id: str | None = None


Admission = Claimed | Replay | KeyReused | StillInFlight | UnknownCaller | BlockedCaller


class _Retry: ...


_RETRY = _Retry()


def _as_utc(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


class InferenceService:
    def __init__(
        self,
        uow: UnitOfWork,
        repositories: InferenceRepositories,
        config: GatewayConfig,
        *,
        country_limited_providers: CountryLimitedProviders,
    ) -> None:
        self._uow = uow
        self._keys = repositories.idempotency
        self._config = config
        self._country_database = CountryDatabaseStore(
            uow, repositories.country_database, config, country_limited_providers=country_limited_providers
        )

    async def country_database_status(self) -> CountryDatabaseStatus:
        return await self._country_database.status()

    async def store_country_database(self, chunks: AsyncIterator[bytes]) -> CountryDatabaseStatus:
        return await self._country_database.store(chunks)

    async def remove_country_database(self) -> None:
        await self._country_database.remove()

    @staticmethod
    def embedding_provider_options(provider: LLMProvider, *, selector: str, input_type: str | None) -> dict[str, Any]:
        return embedding_provider_options(provider, selector=selector, input_type=input_type)

    @staticmethod
    def rerank_response(
        result: ProviderRerankResponse,
        *,
        pricing: ResolvedPricing | None,
        cost: Decimal | None,
    ) -> RerankResponse:
        return rerank_response(result, pricing=pricing, cost=cost)

    @staticmethod
    def embeddings_response(
        result: CreateEmbeddingResponse,
        *,
        pricing: ResolvedPricing | None,
        cost: Decimal | None,
    ) -> EmbeddingResponse:
        return embeddings_response(result, pricing=pricing, cost=cost)

    @staticmethod
    def images_response(
        result: ImagesResponse,
        *,
        pricing: ResolvedPricing | None,
        cost: Decimal | None,
    ) -> dict[str, Any]:
        return images_response(result, pricing=pricing, cost=cost)

    @staticmethod
    def is_enabled(config: GatewayConfig) -> bool:
        return config.idempotency_retention_sec > 0 and secret_box_configured()

    async def peek_replay(self, request: IdempotentRequest) -> Admission | None:
        """Inspect an existing key without inserting or taking over a claim."""
        async with self._uow:
            caller = await self._keys.get_caller(request.user_id)
            if caller is None:
                return UnknownCaller()
            if caller.blocked:
                return BlockedCaller(external_id=caller.external_id)
            now = await self._keys.get_database_time()
            record = await self._keys.find(request.scope, request.key)
        if record is None:
            return None
        stale_at = record.locked_until if record.state == IdempotencyState.IN_PROGRESS else record.expires_at
        if _as_utc(stale_at) <= now:
            return None
        if record.request_hash != request.request_hash:
            return KeyReused()
        if record.state == IdempotencyState.COMPLETED:
            return _replay(record)
        return StillInFlight()

    async def admit(self, request: IdempotentRequest) -> Admission:
        async with self._uow:
            caller = await self._keys.get_caller(request.user_id)
        if caller is None:
            return UnknownCaller()
        if caller.blocked:
            return BlockedCaller(external_id=caller.external_id)
        for _ in range(_CHANGES_BEFORE_CONFLICT):
            async with self._uow:
                outcome = await self._try_admit(request)
            if not isinstance(outcome, _Retry):
                return outcome
        return StillInFlight()

    async def _try_admit(self, request: IdempotentRequest) -> Admission | _Retry:
        now = await self._keys.get_database_time()
        token = str(uuid.uuid4())
        claim = self._claim_values(request, token, now)
        if await self._keys.insert_claim({"scope": request.scope, "idempotency_key": request.key, **claim}):
            return Claimed(token)
        record = await self._keys.find(request.scope, request.key)
        if record is None:
            return _RETRY
        # A running claim is stale when its lease lapses, since the request renews the lease, not
        # the retention.
        stale_at = record.locked_until if record.state == IdempotencyState.IN_PROGRESS else record.expires_at
        if _as_utc(stale_at) <= now:
            taken = await self._keys.take_over(record, now=now, values=claim)
            return Claimed(token) if taken else _RETRY
        if record.request_hash != request.request_hash:
            return KeyReused()
        if record.state == IdempotencyState.COMPLETED:
            replay = _replay(record)
            if replay is not None:
                return replay
            taken = await self._keys.take_over(record, now=now, values=claim)
            return Claimed(token) if taken else _RETRY
        return StillInFlight()

    def _claim_values(self, request: IdempotentRequest, token: str, now: datetime) -> dict[str, Any]:
        lease = timedelta(seconds=self._config.idempotency_lease_sec)
        retention = timedelta(seconds=self._config.idempotency_retention_sec)
        return {
            "request_hash": request.request_hash,
            "claim_token": token,
            "state": IdempotencyState.IN_PROGRESS,
            "user_id": request.user_id,
            "api_key_id": request.api_key_id,
            "status_code": None,
            "response_body": None,
            "response_headers": None,
            "created_at": now,
            "locked_until": now + lease,
            # A claim is kept at least as long as its lease so the sweep never deletes a live one.
            "expires_at": now + max(lease, retention),
        }

    async def complete(
        self,
        request: IdempotentRequest,
        claimed: Claimed,
        *,
        status_code: int,
        body: str,
        headers: dict[str, str],
    ) -> bool:
        if len(body.encode()) > _MAX_STORED_BODY_BYTES:
            logger.info("Response too large to store for idempotent replay; releasing the key")
            await self.release(request, claimed)
            return False
        try:
            ciphertext = encrypt_secret(body)
        except SecretBoxUnavailableError:
            logger.warning("Could not encrypt the response for idempotent replay; releasing the key")
            await self.release(request, claimed)
            return False
        retention = timedelta(seconds=self._config.idempotency_retention_sec)
        try:
            async with self._uow:
                expires_at = await self._keys.get_database_time() + retention
                stored = await self._keys.complete(
                    request.scope,
                    request.key,
                    claim_token=claimed.token,
                    status_code=status_code,
                    response_body=ciphertext,
                    response_headers=headers,
                    expires_at=expires_at,
                )
        except DATABASE_ERRORS as exc:
            logger.warning("Could not store the response for idempotent replay: %s", describe_database_error(exc))
            return False
        if not stored:
            logger.warning("Idempotency claim was taken over before the request completed")
        return stored

    async def renew(self, request: IdempotentRequest, claimed: Claimed) -> bool:
        async with self._uow:
            locked_until = await self._keys.get_database_time() + timedelta(seconds=self._config.idempotency_lease_sec)
            return await self._keys.extend_lease(
                request.scope, request.key, claim_token=claimed.token, locked_until=locked_until
            )

    async def release(self, request: IdempotentRequest, claimed: Claimed) -> None:
        try:
            async with self._uow:
                await self._keys.release(request.scope, request.key, claim_token=claimed.token)
        except DATABASE_ERRORS as exc:
            logger.warning(
                "Could not release an idempotency claim; it lapses at its lease: %s", describe_database_error(exc)
            )

    async def sweep(self, *, batch_size: int = 500) -> int:
        if batch_size < 1:
            raise ValueError("A sweep needs a positive batch size")
        total = 0
        while True:
            async with self._uow:
                deleted = await self._keys.delete_expired(await self._keys.get_database_time(), limit=batch_size)
            total += deleted
            if deleted < batch_size:
                return total


def _replay(record: IdempotencyRecord) -> Replay | None:
    if record.response_body is None:
        return None
    try:
        body = decrypt_secret(record.response_body)
    except (SecretBoxUnavailableError, SecretDecryptionError):
        return None
    return Replay(status_code=record.status_code or 200, body=body, headers=dict(record.response_headers or {}))
