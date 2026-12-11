"""What the importer reads from OpenRouter, and its translation into a source-neutral account.

OpenRouter's vocabulary stops at :func:`normalize`: the planner reads only the
``Source*`` records it returns. The payload models bound what OpenRouter may
send, so a value out of range fails the read as one not understood, and
:func:`normalize` cleans every name it passes on.
"""

import unicodedata
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Annotated, get_args

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field

from gateway.core.metered_pricing import quantize_cost
from gateway.models.money import MAX_USD_LIMIT
from gateway.schemas.account_import import (
    CoverageEntity,
    LimitReset,
    NotReadReason,
    SourceTokenKind,
    SourceTokenScope,
)

_RESETS: tuple[LimitReset, ...] = get_args(LimitReset)
NAME_LENGTH = 100


def _identifier(value: str) -> str:
    # An id lands in row ids, names and the ledger, so one holding a control or a space is refused, not cleaned.
    if not value.isprintable() or " " in value:
        raise ValueError("not an identifier")
    return value


def _utc(value: datetime) -> datetime:
    try:
        return value.astimezone(UTC)
    except OverflowError:
        raise ValueError("out of range") from None


# Within the bounds, and at the scale, every other budget write has.
_Usd = Annotated[Decimal, Field(ge=0, le=MAX_USD_LIMIT), AfterValidator(quantize_cost)]
# Within the ledger's source id column.
_SourceId = Annotated[str, Field(min_length=1, max_length=128), AfterValidator(_identifier)]
_ModelId = Annotated[str, Field(max_length=256), AfterValidator(_identifier)]
_Expiry = Annotated[AwareDatetime, AfterValidator(_utc)]


class _Payload(BaseModel):
    model_config = ConfigDict(extra="ignore")


class _KeyLimits(_Payload):
    """What ``GET /key`` and a row of ``GET /keys`` both say of a key: its limit, its use, its workspace."""

    limit: _Usd | None = None
    limit_reset: str | None = None
    include_byok_in_limit: bool = False
    usage: _Usd | None = None
    usage_daily: _Usd | None = None
    usage_weekly: _Usd | None = None
    usage_monthly: _Usd | None = None
    expires_at: _Expiry | None = None
    workspace_id: _SourceId | None = None


class OpenRouterKeyInfo(_KeyLimits):
    """``GET /key``: the key that authenticates the request."""

    label: str = ""
    is_management_key: bool = False
    is_provisioning_key: bool = False

    @property
    def is_management(self) -> bool:
        return self.is_management_key or self.is_provisioning_key


class OpenRouterListedKey(_KeyLimits):
    """One row of ``GET /keys``."""

    hash: _SourceId
    name: str | None = None
    label: str | None = None
    disabled: bool = False


class OpenRouterByok(_Payload):
    """One row of ``GET /byok``: a provider credential the account brought."""

    id: _SourceId
    provider: Annotated[_SourceId, Field(max_length=64)]
    name: str | None = None
    label: str | None = None
    disabled: bool = False
    allowed_models: list[_ModelId] | None = Field(default=None, max_length=1_000)
    allowed_api_key_hashes: list[str] | None = None
    allowed_user_ids: list[str] | None = None
    workspace_id: _SourceId | None = None


class OpenRouterWorkspace(_Payload):
    """One row of ``GET /workspaces``."""

    id: _SourceId
    name: str


class OpenRouterCredits(_Payload):
    """``GET /credits``."""

    total_credits: _Usd
    total_usage: _Usd


@dataclass
class OpenRouterSnapshot:
    """Everything one read of an account found, and what it could not read."""

    key: OpenRouterKeyInfo
    scope: SourceTokenScope
    workspaces: list[OpenRouterWorkspace] = field(default_factory=list)
    keys: list[OpenRouterListedKey] = field(default_factory=list)
    byok: list[OpenRouterByok] = field(default_factory=list)
    credits: OpenRouterCredits | None = None
    not_read: list[tuple[CoverageEntity, NotReadReason]] = field(default_factory=list)


@dataclass(frozen=True)
class SourceTokenFacts:
    kind: SourceTokenKind
    scope: SourceTokenScope
    label: str
    limit: Decimal | None
    reset: LimitReset | None


@dataclass(frozen=True)
class SourceKey:
    source_id: str
    name: str
    label: str | None
    workspace: str | None
    limit: Decimal | None
    reset: LimitReset | None
    used: Decimal | None
    includes_byok: bool
    expires_at: datetime | None


@dataclass(frozen=True)
class SourceCredential:
    source_id: str
    source_provider: str
    name: str | None
    label: str | None
    workspace: str | None
    allowed_models: list[str] | None
    # Set from OpenRouter's workspace id, so a credential whose workspace the read did not list still counts.
    workspace_scoped: bool = False
    only_some_keys: bool = False
    only_some_users: bool = False


@dataclass(frozen=True)
class SourceWorkspace:
    source_id: str
    name: str
    key_count: int


@dataclass(frozen=True)
class SourceCoverage:
    read: list[tuple[CoverageEntity, int, str | None]]
    not_read: list[tuple[CoverageEntity, NotReadReason]]


@dataclass(frozen=True)
class SourceAccount:
    """An account read from another gateway, in this domain's words."""

    token: SourceTokenFacts
    keys: list[SourceKey]
    credentials: list[SourceCredential]
    workspaces: list[SourceWorkspace]
    credits_usd: Decimal | None
    coverage: SourceCoverage


def clean_text(value: str | None) -> str | None:
    """A name OpenRouter sent, as Otari shows and stores it: no control characters, trimmed, capped; None if empty."""
    if value is None:
        return None
    spaced = "".join(" " if unicodedata.category(char).startswith("C") else char for char in value)
    return " ".join(spaced.split())[:NAME_LENGTH] or None


def _reset(raw: str | None) -> LimitReset | None:
    return next((reset for reset in _RESETS if reset == raw), None)


def _source_key(row: _KeyLimits, names: dict[str, str], *, source_id: str, name: str, label: str | None) -> SourceKey:
    reset = _reset(row.limit_reset)
    used = {"daily": row.usage_daily, "weekly": row.usage_weekly, "monthly": row.usage_monthly, None: row.usage}
    return SourceKey(
        source_id=source_id,
        name=name,
        label=label,
        workspace=names.get(row.workspace_id or ""),
        limit=row.limit,
        reset=reset,
        used=used[reset],
        includes_byok=row.include_byok_in_limit,
        expires_at=row.expires_at,
    )


def regular_key_name(label: str) -> str:
    """The name a key read only through ``GET /key`` gets, which carries no name of its own."""
    return f"OpenRouter {label}".strip()


def token_facts(info: OpenRouterKeyInfo, scope: SourceTokenScope) -> SourceTokenFacts:
    """What a key read with ``GET /key`` is, in this domain's words."""
    return SourceTokenFacts(
        kind="management" if info.is_management else "regular",
        scope=scope,
        label=clean_text(info.label) or "",
        limit=info.limit,
        reset=_reset(info.limit_reset),
    )


def _is_the_read_key(listed: OpenRouterListedKey, info: OpenRouterKeyInfo, token_sha256: str) -> bool:
    """Whether ``listed`` is the management key the account is read with, which no application calls with."""
    return listed.hash == token_sha256 or bool(info.label and clean_text(listed.label) == clean_text(info.label))


def normalize(snapshot: OpenRouterSnapshot, *, token_sha256: str) -> SourceAccount:
    """Translate one read of an OpenRouter account into a source-neutral account.

    A regular key sees only itself, so its own digest is its source id: OpenRouter
    lists every key under the SHA-256 of its secret, which a management read of the
    same key matches.
    """
    info = snapshot.key
    token = token_facts(info, snapshot.scope)
    names = {
        workspace.id: clean_text(workspace.name) or workspace.id[:NAME_LENGTH] for workspace in snapshot.workspaces
    }
    if not info.is_management:
        keys = [
            _source_key(
                info, names, source_id=token_sha256, name=regular_key_name(token.label), label=token.label or None
            )
        ]
        return SourceAccount(
            token=token,
            keys=keys,
            credentials=[],
            workspaces=[],
            credits_usd=None,
            coverage=SourceCoverage(
                read=[("keys", 1, None)],
                not_read=[
                    ("provider_keys", "needs_management_key"),
                    ("workspaces", "needs_management_key"),
                    ("credits", "needs_management_key"),
                    *_never_read(),
                ],
            ),
        )

    keys = []
    per_workspace: dict[str | None, int] = {}
    seen: set[str] = set()
    for listed in snapshot.keys:
        # A hash listed twice is one key, so its plan rows stay distinct.
        if listed.disabled or listed.hash in seen or _is_the_read_key(listed, info, token_sha256):
            continue
        seen.add(listed.hash)
        keys.append(
            _source_key(
                listed,
                names,
                source_id=listed.hash,
                name=clean_text(listed.name) or clean_text(listed.label) or listed.hash[:12],
                label=clean_text(listed.label),
            )
        )
        per_workspace[listed.workspace_id] = per_workspace.get(listed.workspace_id, 0) + 1
    byoks: dict[str, OpenRouterByok] = {}
    for byok in snapshot.byok:
        if not byok.disabled:
            byoks.setdefault(byok.id, byok)
    credentials = [
        SourceCredential(
            source_id=byok.id,
            source_provider=byok.provider,
            name=clean_text(byok.name),
            label=clean_text(byok.label),
            workspace=names.get(byok.workspace_id or ""),
            allowed_models=byok.allowed_models,
            workspace_scoped=byok.workspace_id is not None or snapshot.scope == "workspace",
            only_some_keys=bool(byok.allowed_api_key_hashes),
            only_some_users=bool(byok.allowed_user_ids),
        )
        for byok in byoks.values()
    ]
    workspaces = [
        SourceWorkspace(source_id=workspace.id, name=names[workspace.id], key_count=per_workspace.get(workspace.id, 0))
        for workspace in snapshot.workspaces
    ]
    workspace_order: list[str | None] = [workspace.id for workspace in snapshot.workspaces] or list(per_workspace)
    read: list[tuple[CoverageEntity, int, str | None]] = [
        ("keys", per_workspace.get(workspace_id, 0), names.get(workspace_id or "")) for workspace_id in workspace_order
    ] or [("keys", len(keys), None)]
    read.append(("provider_keys", len(credentials), None))
    if snapshot.workspaces:
        read.append(("workspaces", len(snapshot.workspaces), None))
    if snapshot.credits is not None:
        read.append(("credits", 1, None))
    credits_usd = (
        snapshot.credits.total_credits - snapshot.credits.total_usage if snapshot.credits is not None else None
    )
    return SourceAccount(
        token=token,
        keys=keys,
        credentials=credentials,
        workspaces=workspaces,
        credits_usd=credits_usd,
        coverage=SourceCoverage(read=read, not_read=[*snapshot.not_read, *_never_read()]),
    )


def _never_read() -> list[tuple[CoverageEntity, NotReadReason]]:
    """What no read in this version covers."""
    return [("presets", "not_supported_yet"), ("guardrails", "not_supported_yet"), ("members", "not_supported_yet")]
