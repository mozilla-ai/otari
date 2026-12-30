"""Exit releases the session unless a container registry is given and the adapter says it outlives
the block; then the lease is recorded.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AsyncExitStack, aclosing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Protocol

from opentelemetry import trace

from gateway.ports.code_execution_port import (
    CodeExecutionPort,
    CodeExecutionSession,
    OutputOverBudget,
    SandboxNotReachableError,
    SandboxSessionGoneError,
    SandboxUnavailableError,
)
from gateway.ports.file_storage_port import FILE_STORE_ERRORS
from gateway.services.code_execution import CONTAINER_ID_PREFIX, ContainerLease, SandboxContainers, new_container_id
from gateway.services.tool_usage import TOOL_BUDGET_EXCEEDED_TEXT, TOOL_ERROR_SENTINEL, ToolUsageTally, is_tool_error
from gateway.services.traces import RequestTrace, ToolSpans
from gateway.types.code_execution import ResultBlock
from gateway.types.tool_charges import gateway_tool_pricing_key

if TYPE_CHECKING:
    from types import TracebackType

    from gateway.services.files import StagedFile

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)

# SandboxNotReachableError and SandboxUnavailableError are the port's, re-exported so callers that
# catch them from this module still can.
__all__ = [
    "CODE_EXECUTION_TOOL_NAME",
    "CODE_EXECUTION_TOOL_NAMES",
    "CONTAINER_ID_PREFIX",
    "SERVED_TOOL_NAMES",
    "CodeExecution",
    "SandboxBackend",
    "SandboxFiles",
    "SandboxNotReachableError",
    "SandboxSessionGoneError",
    "SandboxUnavailableError",
    "code_execution_rate_keys",
    "code_execution_tool_definition",
]

CODE_EXECUTION_TOOL_NAME = "code_execution"


def code_execution_rate_keys(image: str | None) -> tuple[str, ...]:
    """The environment's own row otari:code_execution:<image> wins over otari:code_execution."""
    tool_key = gateway_tool_pricing_key(CODE_EXECUTION_TOOL_NAME)
    return (f"{tool_key}:{image}", tool_key) if image else (tool_key,)


# The tool kinds a policy may name; only the first is served, so a stored allow-list intersects down
# to code_execution or nothing.
CODE_EXECUTION_TOOL_NAMES: tuple[str, ...] = (
    CODE_EXECUTION_TOOL_NAME,
    "bash_code_execution",
    "text_editor_code_execution",
)
# A stored list intersects with this, so a list sharing nothing with it narrows to empty, which is
# refused rather than stored.
SERVED_TOOL_NAMES: tuple[str, ...] = (CODE_EXECUTION_TOOL_NAME,)
# Public because a workspace code-execution policy floors its ceiling against this value rather than
# carrying a second default.
DEFAULT_EXEC_TIMEOUT_S = 60.0
# Headroom for seeding uploads and collecting outputs, which run outside any execution budget, so a
# provider's own timer cannot reclaim the sandbox.
_SESSION_TTL_SLACK_S = 60.0
# The iteration cap bounds rounds, not calls; guessing high is cheap since the session is released
# when the request ends.
_CALLS_PER_ROUND_ALLOWANCE = 4
# Providers cap sandbox lifetime and a plan's ceiling refuses creation rather than shortening the
# lease, so a generous estimate is clamped.
_MAX_SESSION_TTL_S = 3600.0
_DEFAULT_PURPOSE_HINT = (
    "Prefer `code_execution` for any computation, data analysis, date "
    "arithmetic, statistics, or anything that benefits from exact output. "
    "Python with the packages installed in its environment. Files the "
    "user attached are in the working directory under their own names. A file "
    "you write there comes back with a file_id; give the user that file_id so "
    "they can download it."
)


class SandboxFiles(Protocol):
    @property
    def inputs(self) -> list[StagedFile]: ...

    @property
    def max_output_files(self) -> int: ...

    @property
    def max_output_bytes(self) -> int: ...

    async def read_input(self, staged: StagedFile) -> bytes: ...

    async def store_output(self, filename: str, chunks: AsyncIterator[bytes]) -> str | None:
        """None for an empty file; an exception from the chunk source propagates after the partial
        blob is removed.
        """
        ...


# It carries the sentinel, so the call counts as a failure, is never billed, and the model can try
# again.
EMPTY_CODE_TEXT = (
    f"{TOOL_ERROR_SENTINEL} invalid_input: the call had no code, so nothing was run. "
    "Call the tool again with the Python code to run."
)
_SHOWN_LANGUAGE_CHARS = 40


def _language_refusal(language: str, languages: Sequence[str]) -> str:
    """The value the call named is the model's and can be any length, so it is shortened."""
    if language:
        if len(language) > _SHOWN_LANGUAGE_CHARS:
            language = f"{language[:_SHOWN_LANGUAGE_CHARS]}..."
        reason = f"{language} is not a language this sandbox runs"
    else:
        reason = "the call named no language"
    return (
        f"{TOOL_ERROR_SENTINEL} invalid_input: {reason}, so nothing was run. "
        f"Call the tool again with `language` set to one of: {', '.join(languages)}."
    )


def code_execution_tool_definition(languages: Sequence[str]) -> dict[str, Any]:
    description = (
        "Execute code in a sandboxed REPL. Returns stdout, stderr, and any rich "
        "result blocks. State persists across calls within the same request."
    )
    language: dict[str, Any] = {"type": "string", "description": "The language the code is written in."}
    if languages:
        language["enum"] = list(languages)
        # A model asked for an unsupported language tends to rewrite it in a supported one and pass
        # off the output; this tells it to say so.
        listed = " or ".join(name.capitalize() for name in languages)
        description += (
            f" The code must be {listed}: code written in other languages does not run as is. "
            "When asked to run code in another language, tell the user it cannot be run as is here. "
            f"If you rewrite it in {listed} and run that instead, say so, and never present the "
            "output as the original program's."
        )
    return {
        "type": "function",
        "function": {
            "name": CODE_EXECUTION_TOOL_NAME,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    "language": language,
                    "code": {
                        "type": "string",
                        "description": "The code to execute, written in `language`.",
                    },
                },
                "required": ["language", "code"],
            },
        },
    }


@dataclass(frozen=True)
class CodeExecution:
    """result is None when the call never produced one (backend unreachable), which the loop renders
    as its vocabulary's error shape.
    """

    code: str
    result: ResultBlock | None
    # True for a call refused before reaching the sandbox, so a loop reports bad input rather than
    # an unreachable sandbox.
    invalid_input: bool = False
    # A produced file with no entry is one the caller cannot download, so a native block does not
    # announce it.
    file_ids: dict[str, str] = field(default_factory=dict)


class _CountedChunks:
    def __init__(self, source: AsyncIterator[bytes], budget: int) -> None:
        self._source = source
        self._budget = budget
        self.total = 0

    def __aiter__(self) -> _CountedChunks:
        return self

    async def __anext__(self) -> bytes:
        chunk = await self._source.__anext__()
        self.total += len(chunk)
        if self.total > self._budget:
            raise OutputOverBudget
        return chunk


class SandboxBackend:
    def __init__(
        self,
        *,
        port: CodeExecutionPort,
        purpose_hint: str | None = None,
        timeout_s: float = DEFAULT_EXEC_TIMEOUT_S,
        max_executions: int = 1,
        image: str | None = None,
        allowed_tools: frozenset[str] | None = None,
        tally: ToolUsageTally | None = None,
        trace: RequestTrace | None = None,
        files: SandboxFiles | None = None,
        container: ContainerLease | None = None,
        containers: SandboxContainers | None = None,
        on_lease: Callable[[ContainerLease], None] | None = None,
    ) -> None:
        self._port = port
        self._resume = container
        self._containers = containers
        self._on_lease = on_lease
        self.lease: ContainerLease | None = None
        self._files = files
        self._tally = tally
        self._trace = trace
        self._spans = ToolSpans(trace, "otari_code_execution", CODE_EXECUTION_TOOL_NAME)
        self._purpose_hint = purpose_hint or _DEFAULT_PURPOSE_HINT
        self._timeout_s = timeout_s
        # A provider that reclaims on its own timer (E2B) must be told the whole request's worth,
        # since a request runs code at least once per round.
        self._session_ttl_s = min(
            timeout_s * max(max_executions, 1) * _CALLS_PER_ROUND_ALLOWANCE + _SESSION_TTL_SLACK_S,
            _MAX_SESSION_TTL_S,
        )
        # Sent as an additive field on CreateSession, so a backend leasing from a fixed pre-baked
        # pool ignores it.
        self._image = image
        # An allow-list can only remove a kind: a name outside the intersection is never offered and
        # never dispatched if the model invents it.
        self._allowed_tools = allowed_tools
        self._session: CodeExecutionSession | None = None
        self._stack: AsyncExitStack = AsyncExitStack()
        # A loop drains this right after each awaited call, which keeps native result blocks paired
        # with their calls.
        self._executions: list[CodeExecution] = []
        # True once the sandbox has run a command, which is when a run is owed for.
        self.ran = False
        # What a call produced is whatever differs from this listing afterwards.
        self._workspace: dict[str, tuple[int, float | None]] = {}
        # Kept across resumes, so the same sandbox has one name for as long as it lives.
        self.container_id = container.container_id if container is not None else new_container_id()

    @property
    def trace(self) -> RequestTrace | None:
        return self._trace

    async def __aenter__(self) -> SandboxBackend:
        keep_alive_s = self._containers.keep_alive_s(self._resume) if self._containers is not None else None
        session = await self._stack.enter_async_context(
            self._port.open_session(
                image=self._image,
                timeout_s=self._timeout_s,
                session_ttl_s=self._session_ttl_s,
                resume=self._resume.provider_session_id if self._resume is not None else None,
                keep_alive_s=keep_alive_s,
            )
        )
        self._session = session
        # Only where the adapter says the session will outlive this block: a container id promising
        # a sandbox already gone is worse than none.
        if self._containers is not None and session.holds_across_requests:
            self.lease = self._containers.lease(
                self.container_id, session.session_id, resumed=self._resume, image=self._image
            )
            if self._on_lease is not None:
                self._on_lease(self.lease)
        try:
            await self._seed_inputs()
            if self._files is not None:
                self._workspace = await self._list_workspace()
        except BaseException:
            # Released rather than held: no caller was told this container id, and holding it would
            # bill the deployment for an unreachable sandbox.
            session.discard()
            self.lease = None
            await self.__aexit__(None, None, None)
            raise
        return self

    async def _seed_inputs(self) -> None:
        """A refused seed is terminal: code looking for a missing file is worse than no run."""
        if self._files is None or not self._files.inputs:
            return
        assert self._session is not None
        for staged in self._files.inputs:
            try:
                data = await self._files.read_input(staged)
            except FILE_STORE_ERRORS as exc:
                raise SandboxNotReachableError(f"could not read attachment {staged.file_id} for the sandbox") from exc
            try:
                await self._session.put_file(staged.filename, data, mime_type=staged.mime_type)
            except SandboxNotReachableError as exc:
                raise SandboxNotReachableError(f"sandbox refused attachment {staged.file_id}: {exc}") from exc
            logger.info("sandbox session %s seeded with file %s", self._session.session_id, staged.file_id)

    async def _list_workspace(self) -> dict[str, tuple[int, float | None]]:
        """Listing is optional, so an adapter that cannot do it reports nothing and the result
        block's list is the only source.
        """
        assert self._session is not None
        return {entry.path: (entry.size_bytes, entry.modified_at) for entry in await self._session.list_files()}

    async def _produced_files(self, block: ResultBlock) -> list[str]:
        """Not every backend fills the block's list (the reference container reports files only via
        ListFiles), so it is unioned with the workspace diff.
        """
        names = [ref.filename for ref in block.content.content if ref.filename]
        if self._files is None:
            return names
        after = await self._list_workspace()
        if after:
            names += [path for path, stamp in after.items() if path not in names and self._workspace.get(path) != stamp]
            self._workspace = after
        return names

    async def _collect_outputs(self, block: ResultBlock) -> tuple[list[str], dict[str, str]]:
        """Best-effort per file; output is untrusted, so one call stores at most max_output_files
        and max_output_bytes and names the rest.
        """
        if self._files is None:
            return [], {}
        produced = await self._produced_files(block)
        max_files = self._files.max_output_files
        if len(produced) > max_files:
            logger.warning("sandbox produced %d files; storing the first %d", len(produced), max_files)
        ids: dict[str, str] = {}
        budget = self._files.max_output_bytes
        for filename in produced[:max_files]:
            # Refusing from the listing keeps an adapter whose provider hands a file over whole from
            # being asked for one that cannot be stored.
            listed = self._workspace.get(filename)
            if listed is not None and listed[0] > budget:
                logger.warning(
                    "sandbox output %r skipped: over the %d byte budget left for this call", filename, budget
                )
                continue
            try:
                stored = await self._store_output(filename, budget)
            except SandboxNotReachableError as exc:
                logger.warning("sandbox output %r could not be fetched: %s", filename, exc)
                continue
            except OutputOverBudget:
                logger.warning(
                    "sandbox output %r skipped: over the %d byte budget left for this call", filename, budget
                )
                continue
            except Exception as exc:  # noqa: BLE001 - a storage failure must not fail the run
                logger.warning("sandbox output %r could not be stored: %s", filename, exc)
                continue
            if stored is None:
                continue
            file_id, size = stored
            ids[filename] = file_id
            budget -= size
        return produced, ids

    async def _store_output(self, filename: str, budget: int) -> tuple[str, int] | None:
        """Never holds the file whole: the count is checked as bytes stream, so a file past budget
        is abandoned and the store removes the partial blob.
        """
        assert self._session is not None and self._files is not None
        async with aclosing(self._session.read_file(filename, budget_bytes=budget)) as chunks:
            counted = _CountedChunks(chunks, budget)
            file_id = await self._files.store_output(filename, counted)
        if file_id is None:
            logger.warning("sandbox output %r skipped: empty", filename)
            return None
        return file_id, counted.total

    async def __aexit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: TracebackType | None,
    ) -> None:
        self._session = None
        await self._stack.aclose()
        if self._containers is None:
            return
        if self.lease is not None:
            # Written after the hold so a row never promises a sandbox not yet kept; a failed write
            # leaves the id unresumable and the provider's timer cleans up.
            try:
                await self._containers.record(self.lease)
            except Exception:  # noqa: BLE001 - bookkeeping must not fail a completed run
                logger.warning("could not record container lease %s", self.lease.container_id, exc_info=True)
                self.lease = None
        if self.lease is None and self._resume is not None:
            # Without a successful upsert the admission claim would otherwise last until its TTL.
            try:
                await self._containers.release(self._resume)
            except Exception:  # noqa: BLE001 - the claim expires on its own either way
                logger.warning("could not release container claim %s", self._resume.container_id, exc_info=True)

    @property
    def openai_tools(self) -> list[dict[str, Any]]:
        return [code_execution_tool_definition(self._port.languages)] if self._serves_code_execution else []

    def owns_tool(self, name: str) -> bool:
        return name == CODE_EXECUTION_TOOL_NAME and self._serves_code_execution

    def purpose_hints(self) -> list[tuple[str, str]]:
        return [(CODE_EXECUTION_TOOL_NAME, self._purpose_hint)] if self._serves_code_execution else []

    @property
    def _serves_code_execution(self) -> bool:
        """Callers refuse the request already when it does not survive (prepare_gateway_tools
        answers 403); this keeps advertising and dispatch consistent.
        """
        return self._allowed_tools is None or CODE_EXECUTION_TOOL_NAME in self._allowed_tools

    def take_executions(self) -> list[CodeExecution]:
        """A code-execution rendering reads the whole buffer as one call's, so calls run
        concurrently would swap results.
        """
        executions, self._executions = self._executions, []
        return executions

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """A result carrying the [tool error] sentinel is counted and never billed."""
        if not self.owns_tool(name):
            raise KeyError(f"SandboxBackend does not own tool {name!r}")
        code = str(arguments.get("code") or "")
        language = str(arguments.get("language") or "").strip().lower()
        started = datetime.now(UTC)
        languages = self._port.languages
        refusal = None
        if language not in languages:
            refusal = _language_refusal(language, languages)
        elif not code.strip():
            # An exit status from an empty program would read as a run that worked.
            refusal = EMPTY_CODE_TEXT
        if refusal is not None:
            self._executions.append(CodeExecution(code=code, result=None, invalid_input=True))
            if self._tally is not None:
                self._tally.record_failure(CODE_EXECUTION_TOOL_NAME)
            self._spans.record(started, ok=False, arguments=arguments)
            return refusal
        # The sandbox is the deployment's, whichever backend runs it.
        rate_keys = code_execution_rate_keys(self._image)
        if self._tally is not None and not await self._tally.admit(
            CODE_EXECUTION_TOOL_NAME, rate_keys=rate_keys, deployment_paid=True
        ):
            self._tally.record_failure(CODE_EXECUTION_TOOL_NAME)
            self._spans.record(started, ok=False, arguments=arguments)
            return TOOL_BUDGET_EXCEEDED_TEXT
        try:
            result, block, file_ids = await self._exec_tool(code, language)
        except Exception as exc:
            self._executions.append(CodeExecution(code=code, result=None))
            if self._tally is not None:
                self._tally.record_failure(CODE_EXECUTION_TOOL_NAME)
            self._spans.record(started, ok=False, arguments=arguments, error_type=type(exc).__name__)
            raise
        self._executions.append(CodeExecution(code=code, result=block, file_ids=file_ids))
        if self._tally is not None:
            self._tally.record_result(CODE_EXECUTION_TOOL_NAME, result, rate_keys=rate_keys, deployment_paid=True)
        self._spans.record(started, ok=not is_tool_error(result), arguments=arguments, result=result)
        return result

    async def _exec_tool(self, code: str, language: str) -> tuple[str, ResultBlock, dict[str, str]]:
        if self._session is None:
            raise RuntimeError("SandboxBackend not entered as an async context manager")

        with tracer.start_as_current_span(
            CODE_EXECUTION_TOOL_NAME,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            span.set_attribute("tool.name", CODE_EXECUTION_TOOL_NAME)
            span.set_attribute("tool.type", "otari_code_execution")
            span.set_attribute("code_execution.code_size", len(code))
            span.set_attribute("code_execution.language", language)
            span.set_attribute("code_execution.backend", self._port.label)
            span.set_attribute("code_execution.session_id", self._session.session_id)
            try:
                block = await self._session.execute(code, language=language, timeout_s=self._timeout_s)
            except SandboxNotReachableError as exc:
                # A reply that failed validation is raised with no cause on purpose, so neither the
                # payload nor a credential reaches the span.
                recorded = exc.__cause__ or exc
                span.record_exception(recorded)
                span.set_status(trace.StatusCode.ERROR, str(recorded))
                raise
            self.ran = True

            produced, file_ids = await self._collect_outputs(block)
            result = _flatten_result_block(block, file_ids, produced)
            if result.startswith("[tool error]"):
                span.set_status(trace.StatusCode.ERROR, result)
            return result, block, file_ids


def _flatten_result_block(
    block: ResultBlock, file_ids: dict[str, str] | None = None, produced: list[str] | None = None
) -> str:
    """The contract has no top-level is_error flag; errors are a non-zero return_code or non-empty
    stderr.
    """
    content = block.content
    file_ids = file_ids or {}
    produced = produced or []

    parts: list[str] = []
    if content.stdout:
        parts.append(f"stdout:\n{content.stdout}")
    if content.stderr:
        parts.append(f"stderr:\n{content.stderr}")
    if content.return_code not in (None, 0):
        parts.append(f"return_code: {content.return_code}")
    # A reference with no name was never fetched, so there is nothing the model could do with it.
    listed = [ref.filename for ref in content.content if ref.filename]
    listed = list(dict.fromkeys([*listed, *produced, *file_ids]))
    if listed:
        names = [f"{name} (file_id: {file_ids[name]})" if name in file_ids else name for name in listed]
        parts.append("files: " + ", ".join(names))

    flattened = "\n".join(parts)
    if not flattened:
        return "(no output)"
    if (content.return_code not in (None, 0)) or (content.stderr and not content.stdout):
        return f"[tool error] {flattened}"
    return flattened
