"""A workspace row may veto and refine but never grants; no row means no narrowing, unless
``code_execution_workspace_default`` makes it opt-in.
"""

from __future__ import annotations

import uuid
from collections.abc import Collection
from typing import Any

from pydantic import BaseModel, Field, field_validator

from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.tools_exceptions import SandboxImageNotAllowedError, SandboxToolsUnrunnableError
from gateway.models.tenancy import User, Workspace
from gateway.models.tools import CodeExecutor, ResolvedCodeExecutionPolicy, WorkspaceCodeExecutionPolicy
from gateway.repositories.tools import WorkspaceCodeExecutionPolicyRepository
from gateway.services.sandbox_backend import (
    CODE_EXECUTION_TOOL_NAMES,
    DEFAULT_EXEC_TIMEOUT_S,
    SERVED_TOOL_NAMES,
)
from gateway.services.tenancy.authorization import WorkspaceAccess
from gateway.services.tools._loop_limits import MAX_TOOL_ITERATIONS_CAP

# A policy may only narrow, so the write refuses a value above the ceiling rather than clamping it.
_MAX_ITERATIONS = MAX_TOOL_ITERATIONS_CAP
_MAX_EXEC_TIMEOUT_S = int(DEFAULT_EXEC_TIMEOUT_S)
# Matches the hosted ``String(255)`` column.
_MAX_IMAGE_LENGTH = 255


class WorkspaceCodeExecutionPolicyUpdate(BaseModel):
    """The policy to store for a workspace, as a whole.

    ``PUT`` semantics, ported from the hosted ``CodeExecutionConfigUpsert``:
    what is sent is what the workspace has afterwards, so an omitted limit is
    cleared rather than left as it was.
    """

    # Required rather than defaulted: no row means unnarrowed, so an omitted flag would silently
    # turn the workspace off or on.
    enabled: bool = Field(description="False refuses code execution for this workspace")
    default_purpose_hint: str | None = Field(
        default=None,
        max_length=2048,
        description="Hint used when a request declares otari_code_execution without one of its own",
    )
    max_iterations: int | None = Field(
        default=None,
        gt=0,
        le=_MAX_ITERATIONS,
        description=(
            f"Ceiling on tool-loop iterations; only ever lowers the effective limit, so at most {_MAX_ITERATIONS}"
        ),
    )
    exec_timeout_s: int | None = Field(
        default=None,
        gt=0,
        le=_MAX_EXEC_TIMEOUT_S,
        description=(
            "Ceiling on one execution's runtime in seconds; only ever lowers the effective limit, "
            f"so at most {_MAX_EXEC_TIMEOUT_S}"
        ),
    )
    image: str | None = Field(
        default=None,
        max_length=_MAX_IMAGE_LENGTH,
        description=(
            "Sandbox image this workspace's code runs in. Must be one the operator curated into "
            "sandbox_allowed_session_images (or the deployment's own sandbox_session_image); null uses the "
            "deployment's"
        ),
    )
    tools: list[str] | None = Field(
        default=None,
        description=(
            "Code-execution tool kinds this workspace may use, from "
            f"{', '.join(CODE_EXECUTION_TOOL_NAMES)}. Only ever removes one the backend serves; "
            "null exposes whatever it serves"
        ),
    )
    executor: CodeExecutor | None = Field(
        default=None,
        description=(
            "Who runs a provider-native code-execution declaration for this workspace: 'auto' (the "
            "provider when it runs the tool natively for the model, else this gateway's sandbox), "
            "'otari' or 'provider'. Pins over the deployment default and over the request's "
            "Otari-Code-Execution header; null leaves both in charge"
        ),
    )

    @field_validator("tools")
    @classmethod
    def _validate_tools(cls, value: list[str] | None) -> list[str] | None:
        """Empty is refused even when ``enabled`` is false: ``null`` narrows nothing and
        ``enabled=False`` refuses, so a stored ``[]`` would be a third spelling of one decision.
        """
        if value is None:
            return None
        unknown = sorted({name for name in value if name not in CODE_EXECUTION_TOOL_NAMES})
        if unknown:
            msg = f"unknown tool(s): {', '.join(unknown)}; allowed: {', '.join(CODE_EXECUTION_TOOL_NAMES)}"
            raise ValueError(msg)
        deduped = list(dict.fromkeys(value))
        if not deduped:
            msg = "tools must name at least one tool; use null to narrow nothing, or enabled=false to refuse"
            raise ValueError(msg)
        return deduped

    @field_validator("executor", mode="before")
    @classmethod
    def _parse_executor(cls, value: object) -> object:
        """An unparseable value passes through for the enum to refuse, because ``None`` would store
        no pin at all.
        """
        if isinstance(value, str) and not value.strip():
            return None
        parsed = CodeExecutor.parse(value)
        return value if parsed is None else parsed


class WorkspaceCodeExecutionPolicyPublic(BaseModel):
    """A workspace's policy, or the unconfigured policy it has without one."""

    workspace_id: uuid.UUID
    # False when the workspace has no row: everything else is then the deployment's own behavior
    # rather than a stored decision.
    configured: bool
    sandbox_configured: bool
    default_enabled: bool
    allowed_images: list[str]
    available_tools: list[str]
    enabled: bool
    default_purpose_hint: str | None
    max_iterations: int | None
    exec_timeout_s: int | None
    image: str | None
    tools: list[str] | None
    executor: CodeExecutor | None
    created_at: str | None
    updated_at: str | None

    @classmethod
    def unconfigured(
        cls,
        workspace_id: uuid.UUID,
        *,
        sandbox_configured: bool,
        default_enabled: bool,
        allowed_images: tuple[str, ...],
    ) -> WorkspaceCodeExecutionPolicyPublic:
        return cls(
            workspace_id=workspace_id,
            configured=False,
            sandbox_configured=sandbox_configured,
            default_enabled=default_enabled,
            allowed_images=list(allowed_images),
            available_tools=list(SERVED_TOOL_NAMES),
            enabled=default_enabled,
            default_purpose_hint=None,
            max_iterations=None,
            exec_timeout_s=None,
            image=None,
            tools=None,
            executor=None,
            created_at=None,
            updated_at=None,
        )

    @classmethod
    def from_model(
        cls,
        policy: WorkspaceCodeExecutionPolicy,
        *,
        sandbox_configured: bool,
        default_enabled: bool,
        allowed_images: tuple[str, ...],
    ) -> WorkspaceCodeExecutionPolicyPublic:
        return cls(
            workspace_id=policy.workspace_id,
            configured=True,
            sandbox_configured=sandbox_configured,
            default_enabled=default_enabled,
            allowed_images=list(allowed_images),
            available_tools=list(SERVED_TOOL_NAMES),
            enabled=policy.enabled,
            default_purpose_hint=policy.default_purpose_hint,
            max_iterations=policy.max_iterations,
            exec_timeout_s=policy.exec_timeout_s,
            image=policy.image,
            tools=list(policy.tools) if policy.tools is not None else None,
            executor=CodeExecutor.parse(policy.executor),
            created_at=policy.created_at.isoformat(),
            updated_at=policy.updated_at.isoformat(),
        )


_NOT_TURNED_ON = ResolvedCodeExecutionPolicy(
    enabled=False,
    default_purpose_hint=None,
    max_iterations=None,
    exec_timeout_s=None,
    image=None,
    tools=None,
    executor=None,
)


class WorkspaceCodeExecutionPolicies:
    def __init__(self, policies: WorkspaceCodeExecutionPolicyRepository, *, on_without_policy: bool) -> None:
        self._policies = policies
        self._on_without_policy = on_without_policy

    async def for_request(self, workspace_id: uuid.UUID) -> ResolvedCodeExecutionPolicy | None:
        policy = await self.resolve(workspace_id)
        if policy is None and not self._on_without_policy:
            return _NOT_TURNED_ON
        return policy

    async def allows_sandbox(self, workspace_id: uuid.UUID, *, pinnable_images: Collection[str]) -> bool:
        policy = await self.for_request(workspace_id)
        return policy is None or (
            policy.enabled
            and leaves_a_served_tool(policy.tools)
            and (policy.image is None or policy.image in pinnable_images)
        )

    async def resolve(self, workspace_id: uuid.UUID) -> ResolvedCodeExecutionPolicy | None:
        policy = await self._policies.get(workspace_id)
        if policy is None:
            return None
        return ResolvedCodeExecutionPolicy(
            enabled=policy.enabled,
            default_purpose_hint=policy.default_purpose_hint,
            max_iterations=policy.max_iterations,
            exec_timeout_s=policy.exec_timeout_s,
            image=policy.image,
            tools=frozenset(policy.tools) if policy.tools is not None else None,
            # NOTE: a stored executor outside the vocabulary reads as no pin, so an old row does not fail every request.
            executor=CodeExecutor.parse(policy.executor),
        )


class WorkspaceCodeExecutionPolicyService:
    """Reads and writes run in a block of ``uow`` through ``policies``, so the block's end is the
    only commit.
    """

    def __init__(
        self,
        uow: UnitOfWork,
        policies: WorkspaceCodeExecutionPolicyRepository,
        access: WorkspaceAccess,
        *,
        sandbox_configured: bool,
        default_enabled: bool,
        allowed_images: tuple[str, ...] = (),
    ):
        self._uow = uow
        self._policies = policies
        self._access = access
        self.sandbox_configured = sandbox_configured
        self.default_enabled = default_enabled
        self.allowed_images = allowed_images

    async def get_policy(self, *, user: User, workspace_id: uuid.UUID) -> WorkspaceCodeExecutionPolicyPublic:
        workspace = await self._resolve_manageable(user=user, workspace_id=workspace_id)
        async with self._uow:
            policy = await self._policies.get(workspace.id)
            if policy is None:
                return self._unconfigured(workspace.id)
            return self._public(policy)

    async def set_policy(
        self,
        *,
        user: User,
        workspace_id: uuid.UUID,
        request: WorkspaceCodeExecutionPolicyUpdate,
    ) -> WorkspaceCodeExecutionPolicyPublic:
        """Two writers may both find no row; the repository settles that race."""
        workspace = await self._resolve_manageable(user=user, workspace_id=workspace_id)
        self._require_allowed_image(request.image)
        _require_runnable_tools(request.tools)
        async with self._uow:
            return self._public(await self._policies.put(workspace.id, **_stored_values(request)))

    def _require_allowed_image(self, image: str | None) -> None:
        """An image is code executed here, so the choosable set is the operator's; enforced again at
        admission because the list may shrink.
        """
        candidate = _blank_to_none(image)
        if candidate is None or candidate in self.allowed_images:
            return
        if not self.allowed_images:
            raise SandboxImageNotAllowedError(
                "This deployment has curated no sandbox images, so a workspace cannot pin one. "
                "Set sandbox_allowed_session_images (or sandbox_session_image) on the gateway first."
            )
        raise SandboxImageNotAllowedError(
            f"Sandbox image {candidate!r} is not one this deployment allows. Allowed: {', '.join(self.allowed_images)}."
        )

    async def clear_policy(self, *, user: User, workspace_id: uuid.UUID) -> WorkspaceCodeExecutionPolicyPublic:
        workspace = await self._resolve_manageable(user=user, workspace_id=workspace_id)
        async with self._uow:
            await self._policies.delete_for(workspace.id)
        return self._unconfigured(workspace.id)

    def _public(self, policy: WorkspaceCodeExecutionPolicy) -> WorkspaceCodeExecutionPolicyPublic:
        return WorkspaceCodeExecutionPolicyPublic.from_model(
            policy,
            sandbox_configured=self.sandbox_configured,
            default_enabled=self.default_enabled,
            allowed_images=self.allowed_images,
        )

    def _unconfigured(self, workspace_id: uuid.UUID) -> WorkspaceCodeExecutionPolicyPublic:
        return WorkspaceCodeExecutionPolicyPublic.unconfigured(
            workspace_id,
            sandbox_configured=self.sandbox_configured,
            default_enabled=self.default_enabled,
            allowed_images=self.allowed_images,
        )

    async def _resolve_manageable(self, *, user: User, workspace_id: uuid.UUID) -> Workspace:
        """Visibility first, so a workspace the caller may not see answers 404 rather than 403 and
        stays indistinguishable from one that does not exist.
        """
        workspace = await self._access.resolve_visible_workspace(user=user, workspace_id=workspace_id)
        await self._access.require_workspace_management_access(user=user, workspace=workspace)
        return workspace


def leaves_a_served_tool(tools: Collection[str] | None) -> bool:
    return tools is None or bool(set(tools) & set(SERVED_TOOL_NAMES))


def _require_runnable_tools(tools: list[str] | None) -> None:
    """A tool list naming only kinds the backend does not serve would be a second spelling of
    ``enabled=False``; the request path re-checks.
    """
    if leaves_a_served_tool(tools):
        return
    raise SandboxToolsUnrunnableError(SERVED_TOOL_NAMES)


def _stored_values(request: WorkspaceCodeExecutionPolicyUpdate) -> dict[str, Any]:
    return {
        "enabled": request.enabled,
        "default_purpose_hint": _blank_to_none(request.default_purpose_hint),
        "max_iterations": request.max_iterations,
        "exec_timeout_s": request.exec_timeout_s,
        "image": _blank_to_none(request.image),
        "tools": request.tools,
        "executor": request.executor.value if request.executor is not None else None,
    }


def _blank_to_none(value: str | None) -> str | None:
    """A cleared text input arrives as ``""``, which would store an empty default hint that reads as
    configured while injecting nothing.
    """
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None
