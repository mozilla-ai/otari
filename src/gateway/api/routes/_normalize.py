"""An attachment the model reads never fails the request; one the provider's code execution reads
does, so no caller-chosen file ID reaches the provider.
"""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from any_llm import AnyLLM, LLMProvider
from fastapi import HTTPException

from gateway.api.routes._attempts import CandidateCannotServe, PrepareKwargs
from gateway.core.config import GatewayConfig
from gateway.exceptions import TenancyError
from gateway.exceptions.api_keys_exceptions import KeyScopeMissingError
from gateway.exceptions.files_exceptions import (
    AttachedFileUnavailableError,
    InlineAttachmentsTooLargeError,
    NoCandidateHoldsCopiesError,
    ProviderAttachmentError,
    ProviderAttachmentRefusedError,
    ProviderUploadFailedError,
)
from gateway.log_config import logger
from gateway.models.tools import CodeExecutor
from gateway.services.content_normalizer import (
    NormalizationStats,
    WireFormat,
    has_container_blocks,
    inline_limit_for,
    name_container_copies,
    normalize_messages,
)
from gateway.services.files import FileScope, FileService, StagedFile
from gateway.services.model_capabilities import resolve_capabilities
from gateway.services.provider_kwargs import ProviderAccounts, effective_credential
from gateway.services.tools import (
    CODE_EXECUTION_TOOL,
    CandidateTools,
    Dialect,
    ProviderToolDeclaration,
    decide_candidate_tools,
    extract_code_execution_tool,
    first_provider_code_execution_tool,
    parse_code_execution_header,
    resolve_request_code_executor,
)
from gateway.types.country_gate import CountryGate
from gateway.types.key_scope import KeyScope
from gateway.types.normalization_target import NormalizationTarget, VisionSpend
from gateway.types.provider_account import ResolvedCredential


def _executor_preference(
    config: GatewayConfig,
    code_execution_header: str | None,
    workspace_executor: CodeExecutor | None,
    containers: tuple[object, ...],
) -> CodeExecutor | None:
    try:
        requested = parse_code_execution_header(code_execution_header)
    except ValueError:
        return None
    preference, _ = resolve_request_code_executor(
        requested=requested,
        workspace=workspace_executor,
        deployment=config.effective_code_executor(),
        containers=containers,
        sandbox_configured=config.sandbox_configured(),
    )
    return preference


def _keyword_candidates(
    keyword: dict[str, Any],
    *,
    config: GatewayConfig,
    providers: Sequence[LLMProvider | None],
    dialect: Dialect,
    code_execution_header: str | None,
    workspace_executor: CodeExecutor | None,
    container_id: object,
) -> list[CandidateTools] | None:
    preference = _executor_preference(
        config, code_execution_header, workspace_executor, (container_id, keyword.get("container"))
    )
    if preference is None or (preference is CodeExecutor.OTARI and not config.sandbox_configured()):
        return None
    declaration = ProviderToolDeclaration(
        tool=CODE_EXECUTION_TOOL,
        entry=keyword,
        preference=preference,
        backend_configured=config.sandbox_configured(),
    )
    names = [provider.value if provider is not None else None for provider in providers] or [None]
    return decide_candidate_tools([declaration], providers=names, dialect=dialect)


def provider_container_requested(
    tools: list[dict[str, Any]] | None,
    *,
    config: GatewayConfig,
    providers: Sequence[LLMProvider | None],
    dialect: Dialect,
    code_execution_header: str | None,
    workspace_executor: CodeExecutor | None = None,
    container_id: object = None,
) -> bool:
    explicit, remaining = extract_code_execution_tool(tools)
    keyword = first_provider_code_execution_tool(remaining)
    if explicit is not None or keyword is None:
        return False
    candidates = _keyword_candidates(
        keyword,
        config=config,
        providers=providers,
        dialect=dialect,
        code_execution_header=code_execution_header,
        workspace_executor=workspace_executor,
        container_id=container_id,
    )
    if not candidates:
        return False
    claimed = [CODE_EXECUTION_TOOL.name in candidate.claimed for candidate in candidates]
    if any(claimed) and not all(claimed):
        return True
    return CODE_EXECUTION_TOOL.name in candidates[0].native


def sandbox_requested(
    tools: list[dict[str, Any]] | None,
    *,
    config: GatewayConfig,
    providers: Sequence[LLMProvider | None],
    dialect: Dialect,
    code_execution_header: str | None,
    workspace_executor: CodeExecutor | None = None,
    container_id: object = None,
) -> bool:
    explicit, remaining = extract_code_execution_tool(tools)
    if explicit is not None:
        return True
    keyword = first_provider_code_execution_tool(remaining)
    if keyword is None or not config.sandbox_configured():
        return False
    candidates = _keyword_candidates(
        keyword,
        config=config,
        providers=providers,
        dialect=dialect,
        code_execution_header=code_execution_header,
        workspace_executor=workspace_executor,
        container_id=container_id,
    )
    return any(CODE_EXECUTION_TOOL.name in candidate.claimed for candidate in candidates or [])


async def normalize_request_messages(
    messages: list[dict[str, Any]],
    *,
    fmt: WireFormat,
    config: GatewayConfig,
    provider: LLMProvider | None,
    model: str,
    files: FileService | None,
    user_id: str | None,
    may_read_files: bool,
    instance: str | None = None,
    workspace_id: uuid.UUID | None = None,
    upstream_user: str | None = None,
    country_gate: CountryGate | None = None,
    sandbox_requested: bool = False,
    provider_container: bool = False,
    candidates: Sequence[LLMProvider | None] = (),
    credential_workspace_id: uuid.UUID | None,
    hosted_credential: Callable[[], Awaitable[ResolvedCredential | None]] | None = None,
    vision_spend: VisionSpend | None = None,
) -> tuple[list[dict[str, Any]], NormalizationStats]:
    spend = vision_spend if vision_spend is not None else VisionSpend()
    if provider is None:
        return messages, NormalizationStats(vision_spend=spend)
    try:
        caps = resolve_capabilities(config, provider, model, instance=instance)
        inline_limit = inline_limit_for(
            config,
            provider,
            fmt,
            files=files,
            candidates=candidates or (provider,),
            instance=instance,
            workspace_id=credential_workspace_id,
            hosted_credential=hosted_credential,
        )
        normalized, stats = await normalize_messages(
            messages,
            config=config,
            caps=caps,
            fmt=fmt,
            files=files,
            user_id=user_id,
            may_read_files=may_read_files,
            workspace_id=workspace_id,
            upstream_user=upstream_user,
            country_gate=country_gate,
            billed_workspace_id=credential_workspace_id,
            sandbox_requested=sandbox_requested,
            provider_container=provider_container,
            inline_limit=inline_limit,
            vision_spend=spend,
        )
    except (KeyScopeMissingError, ProviderAttachmentError, InlineAttachmentsTooLargeError):
        raise
    except Exception as exc:  # noqa: BLE001 - never fail the request or leak the reservation
        if provider_container:
            # An aborted pass leaves the payload as it arrived, so forwarding it would hand the
            # provider the caller's own file ids.
            logger.warning("content normalization failed for a provider container: %s", exc)
            raise ProviderUploadFailedError from exc
        logger.warning("content normalization failed; forwarding messages unchanged: %s", exc)
        return messages, NormalizationStats(vision_spend=spend)
    return normalized, stats


def container_copies_step(
    *,
    files: FileService,
    inputs: Sequence[StagedFile],
    accounts: ProviderAccounts,
    render: Callable[[TenancyError], HTTPException],
) -> PrepareKwargs:
    """A copy that could not be made is that candidate's own failure, not a refusal of the request."""

    async def _prepare(instance: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        if not has_container_blocks(kwargs["messages"], "anthropic"):
            return kwargs
        provider, _ = AnyLLM.split_model_provider(kwargs["model"])
        if provider is not LLMProvider.ANTHROPIC:
            raise CandidateCannotServe(render(NoCandidateHoldsCopiesError()))
        try:
            credential = effective_credential(provider, kwargs)
        except LookupError as exc:
            # codeql[py/clear-text-logging-sensitive-data]
            logger.warning("No credential to copy attached files to %s: %s", instance, exc)
            raise ProviderUploadFailedError from exc
        account = accounts.name(provider, instance, credential)
        try:
            copies = await files.provider_file_ids(inputs, account, credential)
        except ProviderAttachmentRefusedError as exc:
            raise render(exc) from exc
        return {**kwargs, "messages": name_container_copies(kwargs["messages"], copies)}

    return _prepare


def interpreter_file_ids(tools: list[dict[str, Any]] | None) -> list[str]:
    ids: list[str] = []
    for tool in tools or []:
        container = tool.get("container")
        if tool.get("type") != "code_interpreter" or not isinstance(container, dict) or container.get("type") != "auto":
            continue
        file_ids = container.get("file_ids")
        if file_ids is None:
            container.pop("file_ids", None)
            continue
        if not isinstance(file_ids, list) or any(not isinstance(file_id, str) for file_id in file_ids):
            raise ProviderAttachmentRefusedError("code_interpreter.container.file_ids must be an array of strings")
        ids.extend(file_ids)
    return ids


async def resolve_interpreter_files(
    ids: Sequence[str], *, files: FileService | None, target: NormalizationTarget, config: GatewayConfig
) -> list[StagedFile]:
    if not ids:
        return []
    if not target.may_read_files:
        raise KeyScopeMissingError(KeyScope.FILES_READ, "attaching a stored file")
    if files is None or target.file_user_id is None:
        FileService.require_provider_uploads(config)
        raise AttachedFileUnavailableError(ids[0])
    return await files.prepare_provider_attachments(ids, FileScope(target.file_user_id, target.file_workspace_id))


def interpreter_copies_step(
    *,
    files: FileService,
    inputs: Sequence[StagedFile],
    accounts: ProviderAccounts,
    render: Callable[[TenancyError], HTTPException],
) -> PrepareKwargs:

    async def _prepare(instance: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        tools = kwargs.get("tools")
        if kwargs.get("provider") != LLMProvider.OPENAI or not interpreter_file_ids(tools):
            raise render(
                ProviderAttachmentRefusedError(
                    "code_interpreter.container.file_ids requires OpenAI's native Code Interpreter. "
                    "For Otari sandbox execution, remove container.file_ids, attach the file as input_file, "
                    "and select the Otari executor."
                )
            )
        try:
            credential = effective_credential(LLMProvider.OPENAI, kwargs)
        except LookupError as exc:
            raise ProviderUploadFailedError from exc
        account = accounts.name(LLMProvider.OPENAI, instance, credential)
        try:
            copies = await files.provider_file_ids(inputs, account, credential)
        except ProviderAttachmentRefusedError as exc:
            raise render(exc) from exc
        rewritten = [
            {
                **tool,
                "container": {**tool["container"], "file_ids": [copies[id_] for id_ in tool["container"]["file_ids"]]},
            }
            if tool.get("type") == "code_interpreter"
            and isinstance(tool.get("container"), dict)
            and tool["container"].get("file_ids")
            else tool
            for tool in tools or []
        ]
        return {**kwargs, "tools": rewritten}

    return _prepare
