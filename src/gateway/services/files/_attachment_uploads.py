"""Gemini refuses a request past about 20 MB, so a larger attachment is uploaded through its Files
API; a forgotten URI only costs one more upload.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
import uuid
from collections import OrderedDict

from any_llm import LLMProvider

from gateway.exceptions.files_exceptions import ProviderUploadFailedError
from gateway.log_config import logger
from gateway.ports.provider_file_port import ProviderFilePort
from gateway.types.provider_account import ResolvedCredential

# Vertex AI shares the Gemini request format but has no Files API in any-llm.
_UPLOAD_PROVIDERS = frozenset({LLMProvider.GEMINI})

# Gemini keeps an uploaded file for 48 hours; an hour's margin keeps a remembered URI from expiring
# between lookup and provider call.
_REMEMBER_SECONDS = 47 * 3600
_REMEMBERED_MAX = 512

# The request waits on the upload before dispatch, so it is bounded as a whole.
_UPLOAD_SECONDS = 300.0

# Per process, as the memory is; keys remembered URIs on the account without keeping the credential.
_ACCOUNT_KEY = os.urandom(32)

_remembered: OrderedDict[tuple[str, str, str, str], tuple[str, float]] = OrderedDict()


def uploads_attachments(provider: LLMProvider | str | None) -> bool:
    try:
        return provider is not None and LLMProvider(provider) in _UPLOAD_PROVIDERS
    except ValueError:
        return False


def _account(provider: LLMProvider, credential: ResolvedCredential) -> str:
    canonical = json.dumps(
        {"provider": provider.value, "api_base": credential.api_base, "api_key": credential.api_key},
        sort_keys=True,
        separators=(",", ":"),
    )
    # scrypt because the input holds an API key; the per-process salt keeps it from being matched
    # against known keys.
    return hashlib.scrypt(canonical.encode(), salt=_ACCOUNT_KEY, n=2**12, r=8, p=1, dklen=32).hex()


def _recall(key: tuple[str, str, str, str]) -> str | None:
    entry = _remembered.get(key)
    if entry is None:
        return None
    uri, expires = entry
    if expires <= time.monotonic():
        del _remembered[key]
        return None
    _remembered.move_to_end(key)
    return uri


def _remember(key: tuple[str, str, str, str], uri: str) -> None:
    _remembered[key] = (uri, time.monotonic() + _REMEMBER_SECONDS)
    _remembered.move_to_end(key)
    while len(_remembered) > _REMEMBERED_MAX:
        _remembered.popitem(last=False)


async def upload_attachment(
    provider_files: ProviderFilePort,
    *,
    provider: LLMProvider,
    credential: ResolvedCredential,
    workspace_id: uuid.UUID | None,
    data: bytes,
    mime_type: str,
    filename: str,
) -> str:
    """A URI is only readable by the account that uploaded it, so the memory is keyed per account
    and workspace as well as content and MIME type.
    """
    if provider not in _UPLOAD_PROVIDERS:
        raise ProviderUploadFailedError
    account = await asyncio.to_thread(_account, provider, credential)
    key = (account, str(workspace_id or ""), mime_type, hashlib.sha256(data).hexdigest())
    if (uri := _recall(key)) is not None:
        return uri
    try:
        async with asyncio.timeout(_UPLOAD_SECONDS):
            uri = await provider_files.upload_attachment(
                provider=provider, credential=credential, data=data, filename=filename, mime_type=mime_type
            )
    except TimeoutError as exc:
        logger.warning(
            "Provider %s took over %ss to accept a %d byte attachment", provider.value, _UPLOAD_SECONDS, len(data)
        )
        raise ProviderUploadFailedError from exc
    _remember(key, uri)
    return uri
