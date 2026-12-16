from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from gateway.api.deps import verify_api_key_or_master_key
from gateway.api.key_scopes import key_scope
from gateway.types.key_scope import KeyScope
from otari_agent.domain.check import PolicyCheckError, run_policy_check
from otari_agent.domain.policy import MAX_GATE_ID_LENGTH, MAX_POLICY_BYTES
from otari_agent.domain.types import CheckVerdict, EvidenceScope, JudgeVerdict, RunsAt

router = APIRouter(
    prefix="/hooks",
    tags=["hooks"],
    dependencies=[Depends(verify_api_key_or_master_key)],
)

_MAX_PATHS = 10_000
_MAX_COMMANDS = 10_000

_MAX_JUDGE_RESULTS = 1_000
_MAX_REASONING_LENGTH = 4_096

_MAX_CHECK_RESULTS = 1_000
_MAX_CHECK_DETAIL_LENGTH = 4_096


class JudgeVerdictRequest(BaseModel):
    """One judge gate's verdict, as the caller's own model call produced it."""

    model_config = ConfigDict(extra="forbid")

    # Shares domain.policy's MAX_GATE_ID_LENGTH so every gate id the parser accepts can round-trip
    # in a verdict.
    gate_id: str = Field(min_length=1, max_length=MAX_GATE_ID_LENGTH)
    outcome: Literal["pass", "fail", "error"]
    reasoning: str = Field(default="", max_length=_MAX_REASONING_LENGTH)


class CheckVerdictRequest(BaseModel):
    """One verifier gate's verdict, as the caller's own verifier run produced it.

    Mirrors ``JudgeVerdictRequest`` field-for-field: ``gate_id`` echoes back
    the gate the policy itself named (same bound, same reason), ``outcome``
    is the caller's own report of the verifier's exit code (0/1/anything
    else, mapped by the caller to pass/fail/error), and ``detail`` is the
    verifier's captured stdout, capped the same way ``reasoning`` is.
    """

    model_config = ConfigDict(extra="forbid")

    gate_id: str = Field(min_length=1, max_length=MAX_GATE_ID_LENGTH)
    outcome: Literal["pass", "fail", "error"]
    detail: str = Field(default="", max_length=_MAX_CHECK_DETAIL_LENGTH)


class PolicyCheckRequest(BaseModel):
    """A policy body plus the evidence to check it against, both caller-supplied."""

    model_config = ConfigDict(extra="forbid")

    # Pydantic max_length counts characters, not UTF-8 bytes, so this is an early rejection;
    # parse_policy re-checks the byte length.
    policy_yaml: str = Field(min_length=1, max_length=MAX_POLICY_BYTES)
    # None means the caller never collects path evidence, so required gates block as unknown; []
    # means collected and none (not_applicable).
    paths: list[str] | None = Field(
        default=None,
        max_length=_MAX_PATHS,
        description=(
            "Repo-relative paths this moment of the session puts in scope: what `git status "
            "--porcelain` reports, or the single target a tool call is about to write or read. "
            "`path_source` says which."
        ),
    )
    # None means the caller never collects command evidence, so required gates block as unknown; []
    # means collected and none (not_applicable).
    commands: list[str] | None = Field(
        default=None,
        max_length=_MAX_COMMANDS,
        description="Shell commands the caller observed run or is about to run.",
    )
    # No default: a path list must say which moment it was read at, and any default would wrongly
    # enable or fail working-tree gates.
    path_source: RunsAt | None = Field(
        default=None,
        description=(
            "Which moment `paths` was read at, matching the `runs` values a path gate declares. "
            "Only three of the six `runs` values are legal here, because only those three are "
            "moments a path can be read at: `pre_tool_use.edit_target` for a write tool's own "
            "target before it runs, `pre_tool_use.read_target` for a read tool's, and "
            "`stop.working_tree` for `git status` once the turn is over. Required whenever "
            "`paths` is non-empty, and rejected with a 422 if omitted or set to any other "
            "value: either would resolve every path gate `not_applicable`, which loses "
            "enforcement without reporting anything. An empty `paths` needs no source."
        ),
    )
    # Defaults to call so older clients keep one-command semantics; only a caller that sees the
    # whole session says session.
    command_scope: EvidenceScope = Field(
        default="call",
        description=(
            "What `commands` covers: `call` for the single tool call about to run, "
            "`session` for every command the session has run so far."
        ),
    )
    # None means this event type never runs judge gates (PreToolUse); unknown would warn on every
    # edit to a when_changed path.
    judge_results: list[JudgeVerdictRequest] | None = Field(
        default=None,
        max_length=_MAX_JUDGE_RESULTS,
        description="Model verdicts the caller collected for this request's judge gates.",
    )
    # None means this event type never runs verifier gates (PreToolUse), resolving them
    # not_applicable rather than unknown.
    check_results: list[CheckVerdictRequest] | None = Field(
        default=None,
        max_length=_MAX_CHECK_RESULTS,
        description="Verifier verdicts the caller collected for this request's verifier gates.",
    )


class GateResultResponse(BaseModel):
    gate_id: str
    enforcement: str
    outcome: str
    message: str
    detail: str | None = None


class PolicyCheckResponse(BaseModel):
    policy_id: str
    schema_version: str
    provenance: str = "client_reported"
    results: list[GateResultResponse]
    blocked: bool


@router.post("/check", openapi_extra=key_scope(KeyScope.AGENTS_WRITE))
async def check_policy(request: PolicyCheckRequest) -> PolicyCheckResponse:
    """Evaluate a submitted policy against submitted evidence.

    Authenticated with either an API key or the master key (the router-level
    gate), like ``POST /api/v1/usage/external-events``: this identifies who
    sent the request, not whether its evidence is true. `blocked` is set when
    a required gate's outcome is not `pass`/`not_applicable` (an unresolved
    gate never counts as a pass).

    The actual parse-and-evaluate work is
    ``otari_agent.domain.check.run_policy_check``, shared with ``otari
    hook``'s own local evaluation: this route's own job is authentication,
    translating that function's tri-state request fields into its own typed
    ones, and turning ``PolicyCheckError`` into a 422.
    """
    try:
        result = run_policy_check(
            request.policy_yaml,
            source="request body",
            paths=request.paths,
            commands=request.commands,
            path_source=request.path_source,
            command_scope=request.command_scope,
            judge_results=(
                None
                if request.judge_results is None
                else [
                    JudgeVerdict(gate_id=verdict.gate_id, outcome=verdict.outcome, reasoning=verdict.reasoning)
                    for verdict in request.judge_results
                ]
            ),
            check_results=(
                None
                if request.check_results is None
                else [
                    CheckVerdict(gate_id=verdict.gate_id, outcome=verdict.outcome, detail=verdict.detail)
                    for verdict in request.check_results
                ]
            ),
        )
    except PolicyCheckError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return PolicyCheckResponse(
        policy_id=result.policy_id,
        schema_version=result.schema_version,
        results=[
            GateResultResponse(
                gate_id=gate_result.gate_id,
                enforcement=gate_result.enforcement,
                outcome=gate_result.outcome.value,
                message=gate_result.message,
                detail=gate_result.detail,
            )
            for gate_result in result.results
        ],
        blocked=result.blocked,
    )
