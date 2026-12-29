"""A guardrail is a request-level policy the caller opts into, not a model-callable tool; its field
is stripped before forwarding upstream.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Annotated, Any, ClassVar, Literal

from pydantic import AfterValidator, BaseModel, Field, SecretStr, model_validator
from sqlalchemy import JSON, CheckConstraint, ForeignKey, ForeignKeyConstraint, Text, UniqueConstraint, Uuid, true
from sqlalchemy.orm import Mapped, mapped_column

from gateway.core.change_audit import ScopeKind
from gateway.models.base import Base, UtcDateTime

GuardrailDirection = Literal["input", "tool_results", "tool_calls", "output"]
"""What a guardrail reads: the caller's input, tool results, the tool calls the model makes, or its answer."""

GuardrailMode = Literal["block", "monitor"]
"""What a guardrail does when it fires: record it, or refuse or withhold the content."""

DEFAULT_DIRECTIONS: tuple[GuardrailDirection, ...] = ("input",)


def _default_directions() -> list[GuardrailDirection]:
    return list(DEFAULT_DIRECTIONS)


def distinct_directions(value: list[GuardrailDirection]) -> list[GuardrailDirection]:
    return list(dict.fromkeys(value))


class GuardrailConfig(BaseModel):
    """A single guardrail check the caller wants the gateway to enforce.

    URL safety: when ``url`` is supplied it is validated by
    :func:`gateway.services.guardrails.check_guardrail_urls` (not here at parse
    time, since the check does a DNS lookup that must be awaited) with the same
    SSRF guard used for MCP server URLs: public addresses only, connected at the
    address that was checked, with no redirect followed. Most deployments omit
    ``url`` and rely on the operator-set ``OTARI_GUARDRAILS_URL`` instead, which
    may be on a private address.
    """

    profile: str = Field(min_length=1, max_length=128)
    """Profile name configured on the guardrails service (e.g. ``"alinia"``)."""

    url: str | None = Field(default=None, min_length=1)
    """Optional per-request override of the operator-set ``OTARI_GUARDRAILS_URL``.

    The base address of the service: the gateway adds ``/validate`` to it.
    """

    on: Annotated[list[GuardrailDirection], AfterValidator(distinct_directions)] = Field(
        default_factory=_default_directions, min_length=1
    )
    """What the guardrail reads. ``input`` is the caller's input, ``tool_results``
    every tool result whoever ran the tool, ``tool_calls`` each call the model
    makes before it runs or reaches the client, and ``output`` the model's
    answer. Defaults to ``input`` alone."""

    mode: GuardrailMode = "monitor"
    """``monitor`` (default) → forward the request anyway and annotate the
    response with the verdict (shadow mode); good for observing without
    disrupting workflows on false positives. ``block`` → refuse flagged input or
    a flagged answer with a 403, and withhold a flagged tool result or tool call
    so the agent can recover."""

    on_unavailable: Literal["block", "monitor"] = "block"
    """What to do when the check cannot be evaluated: the guardrails service
    cannot be reached, or it answers with no verdict (``valid: null``), as
    opposed to reachable-and-flagging. Only meaningful with ``mode="block"``,
    since a ``monitor`` guardrail already fails open.

    ``block`` (default, and the pre-existing behavior) fails closed: an enforcing
    guardrail that could not run must not be silently skipped. The cost is that a
    guardrails outage rejects every request carrying this guardrail, ahead of any
    fallback chain, so an operator mandating one on a routing policy is choosing
    to make that service a hard dependency. ``monitor`` is the escape hatch: the
    request is served and the skipped check is recorded, trading enforcement for
    availability. A tool result that a failing-closed check cannot evaluate is
    withheld rather than refused, as a flagged one is."""

    validate_kwargs: dict[str, Any] = Field(default_factory=dict)
    """Extra kwargs for the check itself. Forwarded to the guardrails service
    ``/validate`` call, where they merge on top of the profile's own
    ``validate_kwargs`` server-side, or handed to a guardrail this gateway holds
    when an organization's definition serves the profile."""

    # Mandates never set this: theirs travels beside the config, and the merge drops a caller's
    # credential for any profile a mandate claims.
    credential: SecretStr | None = Field(default=None, min_length=1, exclude=True)
    """Sent to ``url`` as ``Authorization: Bearer``. Requires ``url``, which must
    then be ``https``, so it never reaches the deployment's guardrails service."""

    @model_validator(mode="after")
    def _credential_needs_url(self) -> GuardrailConfig:
        if self.credential is not None and self.url is None:
            msg = "guardrail 'credential' requires 'url': it is sent only to an endpoint the entry names"
            raise ValueError(msg)
        return self


def _one_entry_per_credentialed_profile(guardrails: list[GuardrailConfig]) -> list[GuardrailConfig]:
    """Credentials reach the runner keyed by profile, so two entries of one profile would send a
    token to both endpoints, including one falling back to the deployment's service.
    """
    seen: set[str] = set()
    credentialed: set[str] = set()
    for guardrail in guardrails:
        if guardrail.profile in seen and (guardrail.credential is not None or guardrail.profile in credentialed):
            msg = f"guardrail profile {guardrail.profile!r} appears more than once alongside a 'credential'"
            raise ValueError(msg)
        seen.add(guardrail.profile)
        if guardrail.credential is not None:
            credentialed.add(guardrail.profile)
    return guardrails


RequestedGuardrails = Annotated[
    list[GuardrailConfig], Field(max_length=8), AfterValidator(_one_entry_per_credentialed_profile)
]
"""The ``guardrails`` field of a completion request body."""


class OrganizationGuardrailDefinition(Base):
    """Holds what the check is, kept apart from the mandate that says where it runs, so one
    guardrail under two policies does not duplicate vendor keys.
    """

    __tablename__ = "organization_guardrail_definitions"
    __audit_scope__: ClassVar[tuple[ScopeKind, str]] = ("organization", "organization_id")
    __audited__: ClassVar[tuple[str, ...]] = ("name", "guardrail_name", "enabled")
    __audited_secrets__: ClassVar[tuple[str, ...]] = ("encrypted_create_secrets",)
    __audited_urls__: ClassVar[tuple[str, ...]] = ("create_kwargs",)
    __table_args__ = (
        UniqueConstraint("organization_id", "name", name="uq_org_guardrail_definitions_org_name"),
        # Lets the mandate carry a composite foreign key, pinning each mandate to a definition of
        # its own organization.
        UniqueConstraint("organization_id", "id", name="uq_org_guardrail_definitions_org_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("organization.id", ondelete="CASCADE"), nullable=False, index=True
    )
    # The organization's own label, not the caller's ``profile`` or the vendor class: one guardrail
    # may be configured twice under two names.
    name: Mapped[str] = mapped_column(nullable=False)
    # A plain string because the set of guardrails is upstream's to grow; the catalog is what a
    # write path checks it against.
    guardrail_name: Mapped[str] = mapped_column(nullable=False)
    create_kwargs: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    # One encrypted ``{name: value}`` map, because guardrails need differing numbers of credentials.
    encrypted_create_secrets: Mapped[str | None] = mapped_column(Text, default=None)
    enabled: Mapped[bool] = mapped_column(default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
    # ``(id, updated_at)`` is the fingerprint a runner diffs, so an unchanged definition is not
    # rebuilt on every refresh.
    updated_at: Mapped[datetime] = mapped_column(
        UtcDateTime(),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class OrganizationGuardrail(Base):
    """Merged into the effective list at admission so it can only add or tighten a check;
    ``profile`` is unique per organization because the effective set is keyed by profile.
    """

    __tablename__ = "organization_guardrails"
    __audit_scope__: ClassVar[tuple[ScopeKind, str]] = ("organization", "organization_id")
    __audited__: ClassVar[tuple[str, ...]] = (
        "profile",
        "definition_id",
        "mode",
        "on_unavailable",
        "on",
        "enabled",
        "applies_to_all_workspaces",
    )
    __audited_secrets__: ClassVar[tuple[str, ...]] = ("encrypted_credential", "encrypted_validate_kwargs")
    __audited_urls__: ClassVar[tuple[str, ...]] = ("url",)
    __table_args__ = (
        UniqueConstraint("organization_id", "profile", name="uq_organization_guardrails_org_profile"),
        # Composite so the database refuses one organization mandating another's definition.
        ForeignKeyConstraint(
            ["organization_id", "definition_id"],
            [
                "organization_guardrail_definitions.organization_id",
                "organization_guardrail_definitions.id",
            ],
            name="fk_organization_guardrails_definition",
            # RESTRICT: dropping a definition a mandate still names would silently stop a guardrail.
            # Deleting the organization still removes both.
            ondelete="RESTRICT",
        ),
        # Not an XOR: both NULL is the ordinary row falling back to the deployment's
        # ``guardrails_url``. This only says the two backends are exclusive.
        CheckConstraint(
            "NOT (url IS NOT NULL AND definition_id IS NOT NULL)",
            name="ck_organization_guardrails_single_backend",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    organization_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("organization.id", ondelete="CASCADE"), nullable=False, index=True
    )
    profile: Mapped[str] = mapped_column(nullable=False)
    # NULL uses the deployment's guardrails_url; an organization running its own any-guardrail
    # deployment names it here.
    url: Mapped[str | None] = mapped_column(default=None)
    encrypted_credential: Mapped[str | None] = mapped_column(Text, default=None)
    # NULL means this mandate names a profile on a service; set means Otari builds and runs the
    # check itself from the definition.
    definition_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, default=None)
    mode: Mapped[str] = mapped_column(default="monitor", nullable=False)
    on_unavailable: Mapped[str] = mapped_column(default="block", nullable=False)
    # The column is not called ``on``, which SQL reserves.
    on: Mapped[list[str]] = mapped_column(
        "directions", JSON, default=_default_directions, server_default='["input"]', nullable=False
    )
    # Held like ``encrypted_credential``, since a guardrail class can take a vendor key as a
    # parameter.
    encrypted_validate_kwargs: Mapped[str | None] = mapped_column(Text, default=None)
    enabled: Mapped[bool] = mapped_column(default=True, nullable=False)
    # True means every workspace of the organization runs this, including one created later, and the
    # scope rows are not consulted. False means only the workspaces named there.
    applies_to_all_workspaces: Mapped[bool] = mapped_column(default=False, nullable=False)
    # Whether it also checks what agents propose to agent memory in those workspaces, before the consolidator
    # keeps it. On by default: what is kept reaches other members' prompts through recall. Off is for a check
    # that misreads memory notes, such as a prompt-injection model that takes "do X before Y" for an injection.
    applies_to_memory: Mapped[bool] = mapped_column(default=True, server_default=true(), nullable=False)
    # A plain DateTime(timezone=True) reads back naive on SQLite, which the dashboard then shows as
    # local time.
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
    updated_at: Mapped[datetime] = mapped_column(
        UtcDateTime(),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class OrganizationGuardrailWorkspace(Base):
    """A row means the guardrail runs in this workspace, and a workspace has no veto because that
    would widen what succeeds. Ignored when ``applies_to_all_workspaces`` is set.
    """

    __tablename__ = "organization_guardrail_workspaces"
    __audit_scope__: ClassVar[tuple[ScopeKind, str]] = ("workspace", "workspace_id")
    __audited__: ClassVar[tuple[str, ...]] = ("organization_guardrail_id", "workspace_id")

    organization_guardrail_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("organization_guardrails.id", ondelete="CASCADE"), primary_key=True
    )
    workspace_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="CASCADE"), primary_key=True, index=True
    )
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
