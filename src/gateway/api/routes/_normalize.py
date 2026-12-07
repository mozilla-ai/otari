"""Normalizing a request's attachments, and deciding who runs its code.

Two rules govern what leaves here, and they pull in opposite directions.

An attachment the model reads never fails the request.
The payload is forwarded unchanged instead, because a request refused here would
lose a budget reservation already taken and a caller gains nothing from the
refusal.

An attachment the provider's own code execution reads does fail the request when
it cannot be given.
The caller asked for code to be run over that file, so an answer written without
it is worse than no answer, and a block Otari cannot resolve must not reach the
provider carrying a file ID of the caller's choosing.
"""

from __future__ import annotations

import asyncio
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
    attach_vision_usage,
    has_container_blocks,
    inline_limit_for,
    name_container_copies,
    normalize_messages,
    vision_usage_of,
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
    resolve_code_executor_preference,
)
from gateway.types.country_gate import CountryGate
from gateway.types.key_scope import KeyScope
from gateway.types.normalization_target import NormalizationTarget, VisionSpend
from gateway.types.provider_account import ResolvedCredential


def _executor_preference(
    config: GatewayConfig, code_execution_header: str | None, workspace_executor: CodeExecutor | None
) -> CodeExecutor | None:
    """The three layers admission uses, composed into one preference.

    The workspace pin, the header and the deployment default.
    None for a header outside the vocabulary, which admission refuses, so
    nothing here decides on it.
    """
    try:
        requested = parse_code_execution_header(code_execution_header)
    except ValueError:
        return None
    preference, _ = resolve_code_executor_preference(
        requested=requested, workspace=workspace_executor, deployment=config.effective_code_executor()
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
) -> list[CandidateTools] | None:
    """What each candidate is sent for ``keyword``, as admission decides it, head first.

    ``None`` where admission refuses the request: a header outside the vocabulary,
    or ``otari`` with no sandbox to run it on.
    """
    preference = _executor_preference(config, code_execution_header, workspace_executor)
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
) -> bool:
    """Whether some attempt of this request runs its code in the provider's own container.

    The other side of ``sandbox_requested``: a provider's own declaration, in the
    wire format that declaration is native to, which the executor leaves with a
    candidate that runs it natively. A file the request attaches then has to be one
    that provider holds, so it is copied there rather than read for the model.
    ``providers`` is every candidate the request may dispatch to, head first; unless
    ``auto`` splits them, the head decides.
    """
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
) -> bool:
    """Whether some attempt of this request runs its code on the gateway's sandbox.

    True for the explicit ``otari_code_execution`` type, and for a provider's own
    declaration the executor would bring here for any candidate (see
    ``_tools.decide_code_executor``): a file the request attaches is then staged for
    the sandbox rather than only shown to the model. Decided from the same three
    layers admission uses, the workspace pin (``workspace_executor``, read once in
    the preamble), the header and the deployment default, against every candidate
    the request may dispatch to (``providers``, head first). A header outside the
    vocabulary answers false here and is refused at admission.
    """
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
    credential_workspace_id: uuid.UUID | None = None,
    hosted_credential: Callable[[], Awaitable[ResolvedCredential | None]] | None = None,
    vision_spend: VisionSpend | None = None,
) -> tuple[list[dict[str, Any]], NormalizationStats]:
    """Normalize ``messages`` for the resolved ``provider/model``.

    ``vision_spend`` counts the describe side-calls' usage as they run, so a
    normalization that fails afterwards, or is abandoned for the original
    messages, still reports what they cost.

    ``sandbox_requested`` is whether the request declared the gateway's
    code-execution tool; the normalizer then records referenced uploads on the
    stats for the sandbox backend to seed (see ``NormalizationStats.sandbox_inputs``).

    ``provider_container`` is set where the provider runs the code in a container
    of its own. The uploads its ``container_upload`` blocks name are then
    recorded on ``NormalizationStats.container_inputs``, and a block naming none
    refuses the request.

    ``candidates`` is every provider the request may dispatch to, head first, and
    ``credential_workspace_id`` the workspace it dispatches under. Together they
    decide whether attachments past the provider's inline limit are moved to its
    own storage (see ``inline_limit_for``).

    An attachment the model reads does not fail the request when it cannot be
    rendered: the input is returned untouched instead, which is also the answer
    where the provider could not be parsed. A ``file_id`` the caller cannot reach
    is refused, as the provider could not read it either.
    The exception is an attachment past an inline limit that could not be moved,
    which the provider would refuse anyway, so the request is refused here first.

    ``may_read_files`` is whether the caller may resolve a stored file at all.

    Raises:
        AttachedFileUnavailableError: a ``file_id`` the caller cannot reach.
        KeyScopeMissingError: a message names a stored file and ``may_read_files`` is false.
        ProviderAttachmentError: otherwise only where ``provider_container`` is set.
        InlineAttachmentsTooLargeError: the attachments pass the provider's inline limit and could not be moved.
    """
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
            sandbox_requested=sandbox_requested,
            provider_container=provider_container,
            inline_limit=inline_limit,
            vision_spend=spend,
        )
    except (KeyScopeMissingError, ProviderAttachmentError, InlineAttachmentsTooLargeError) as exc:
        # Describe calls already ran and were paid for; this refusal still bills them.
        if vision_usage_of(exc) is None:
            attach_vision_usage(exc, spend.usage())
        raise
    except asyncio.CancelledError as exc:
        # A client that drops the connection during a slow upload cancels the pass.
        # It is the same case as a refusal, so the usage rides out on the instance
        # the request is already unwinding and it is raised again, not replaced.
        attach_vision_usage(exc, spend.usage())
        raise
    except Exception as exc:  # noqa: BLE001 - never fail the request or leak the reservation
        if provider_container:
            # An aborted pass leaves the payload as it arrived, container blocks
            # and all, so forwarding it would hand the provider the caller's own
            # file ids. That is what this path exists to stop.
            logger.warning("content normalization failed for a provider container: %s", exc)
            refusal = ProviderUploadFailedError()
            attach_vision_usage(refusal, spend.usage())
            raise refusal from exc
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
    """The step that sends each candidate the IDs of copies in its own provider account.

    A candidate whose provider cannot hold a copy cannot serve the request.
    A refusal is rendered with ``render``, the dialect's own envelope.
    A copy that could not be made raises :class:`ProviderUploadFailedError`,
    which is that candidate's own failure rather than a refusal of the request.
    A candidate sent no ``container_upload`` block, as one whose sandbox holds the files is, needs no copy.
    """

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
    """Collect original references from automatic containers, omitting explicit nulls."""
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
    """Authorize all originals before dispatch can upload any provider copy."""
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
    """Rewrite each attempt from original references using its resolved credential."""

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
