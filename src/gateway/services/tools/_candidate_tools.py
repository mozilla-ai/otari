from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, Any

from gateway.models.tools import CodeExecutor

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gateway.services.tools._builtin_tool import BuiltinTool
    from gateway.services.tools._native import Dialect


@dataclass(frozen=True)
class ProviderToolDeclaration:
    tool: BuiltinTool
    entry: dict[str, Any]
    preference: CodeExecutor | None
    backend_configured: bool
    uniform: bool = False


@dataclass(frozen=True)
class CandidateTools:
    claimed: frozenset[str] = frozenset()
    native: frozenset[str] = frozenset()

    def __or__(self, other: CandidateTools) -> CandidateTools:
        return CandidateTools(claimed=self.claimed | other.claimed, native=self.native | other.native)


class _Decision(Enum):
    CLAIMED = auto()
    NATIVE = auto()
    FORWARDED = auto()


def _forwarded(
    declaration: ProviderToolDeclaration, *, provider: str | None, model: str | None, dialect: Dialect
) -> _Decision:
    native = declaration.tool.runs_natively(declaration.entry, provider=provider, dialect=dialect, model=model)
    return _Decision.NATIVE if native else _Decision.FORWARDED


def _decide(
    declaration: ProviderToolDeclaration, *, provider: str | None, model: str | None, dialect: Dialect
) -> _Decision:
    forwarded = _forwarded(declaration, provider=provider, model=model, dialect=dialect)
    native = forwarded is _Decision.NATIVE
    match declaration.preference:
        case CodeExecutor.OTARI:
            return _Decision.CLAIMED if declaration.backend_configured else forwarded
        case CodeExecutor.AUTO:
            return _Decision.CLAIMED if declaration.backend_configured and not native else forwarded
        case _:
            return forwarded


def decide_candidate_tools(
    declarations: Sequence[ProviderToolDeclaration],
    *,
    providers: Sequence[str | None],
    dialect: Dialect,
    models: Sequence[str | None] | None = None,
) -> list[CandidateTools]:
    """Without ``models``, no candidate counts as running a tool that only some of its provider's
    models run.
    """
    candidates = list(zip(providers, models if models is not None else [None] * len(providers), strict=True))
    decisions = [
        [_decide(declaration, provider=provider, model=model, dialect=dialect) for declaration in declarations]
        for provider, model in candidates
    ]
    for index, declaration in enumerate(declarations):
        if declaration.uniform and any(row[index] is _Decision.CLAIMED for row in decisions):
            for row in decisions:
                row[index] = _Decision.CLAIMED
    return [
        CandidateTools(
            claimed=frozenset(
                declaration.tool.name
                for declaration, decision in zip(declarations, row, strict=True)
                if decision is _Decision.CLAIMED
            ),
            native=frozenset(
                declaration.tool.name
                for declaration, decision in zip(declarations, row, strict=True)
                if decision is _Decision.NATIVE
            ),
        )
        for row in decisions
    ]
