"""Who runs a provider-native code-execution declaration: the executor decision.

Pure logic in ``gateway.services.tools``, the settings that feed it, and the
workspace policy write schema. The request-path wiring (claiming the keyword,
the policy pin, the header) is covered by
``tests/integration/test_code_execution_executor.py``, and each candidate's attempt
by ``tests/integration/test_code_execution_per_attempt.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import pytest
from any_llm import LLMProvider
from pydantic import ValidationError

from gateway.api.routes._normalize import provider_container_requested, sandbox_requested
from gateway.core.config import GatewayConfig
from gateway.exceptions.tools_exceptions import CodeExecutionDeclarationError, CodeExecutionRefusedError
from gateway.models.tools import CodeExecutor, ResolvedCodeExecutionPolicy
from gateway.services.sandbox_backend import CODE_EXECUTION_TOOL_NAME
from gateway.services.tool_settings_service import get_field_options, validate_value
from gateway.services.tools import (
    CODE_EXECUTION_HEADER,
    DeclaredCodeExecution,
    Dialect,
    WorkspaceCodeExecutionPolicyUpdate,
    code_execution_declaration_forms,
    decide_candidate_tools,
    decide_code_executor,
    declare_code_execution,
    extract_code_execution_tool,
    first_provider_code_execution_tool,
    native_code_execution_dialect,
    parse_code_execution_header,
    provider_attempt_kwargs,
    provider_runs_code_natively,
    resolve_code_executor_preference,
    with_native_code_execution_tool,
    with_typed_code_execution_tool,
)

ANTHROPIC_DATED = {"type": "code_execution_20250825", "name": "code_execution"}
OPENAI_INTERPRETER = {"type": "code_interpreter", "container": {"type": "auto"}}
BARE = {"type": "code_execution"}


# --- the vocabulary -----------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("auto", CodeExecutor.AUTO),
        ("OTARI", CodeExecutor.OTARI),
        (" provider ", CodeExecutor.PROVIDER),
        (CodeExecutor.OTARI, CodeExecutor.OTARI),
        ("anthropic", None),
        ("", None),
        (None, None),
        (3, None),
    ],
)
def test_parse_accepts_the_three_values_in_any_case_and_nothing_else(
    raw: object, expected: CodeExecutor | None
) -> None:
    assert CodeExecutor.parse(raw) is expected


def test_header_absent_or_blank_means_no_request_preference() -> None:
    assert parse_code_execution_header(None) is None
    assert parse_code_execution_header("   ") is None


def test_header_value_is_parsed_case_insensitively() -> None:
    assert parse_code_execution_header(" OTARI ") is CodeExecutor.OTARI


def test_header_outside_the_vocabulary_is_a_caller_error() -> None:
    with pytest.raises(ValueError, match=CODE_EXECUTION_HEADER):
        parse_code_execution_header("anthropic")


# --- composing the three layers ---------------------------------------------------


def test_deployment_default_applies_when_nobody_closer_said_otherwise() -> None:
    assert resolve_code_executor_preference(requested=None, workspace=None, deployment=CodeExecutor.AUTO) == (
        CodeExecutor.AUTO,
        False,
    )


def test_request_header_wins_over_the_deployment_default() -> None:
    preference, conflict = resolve_code_executor_preference(
        requested=CodeExecutor.OTARI, workspace=None, deployment=CodeExecutor.PROVIDER
    )
    assert preference is CodeExecutor.OTARI
    assert conflict is False


def test_workspace_pin_wins_over_both_and_a_disagreeing_header_is_a_conflict() -> None:
    preference, conflict = resolve_code_executor_preference(
        requested=CodeExecutor.PROVIDER, workspace=CodeExecutor.OTARI, deployment=CodeExecutor.AUTO
    )
    assert preference is CodeExecutor.OTARI
    assert conflict is True


def test_a_header_that_agrees_with_the_pin_is_not_a_conflict() -> None:
    preference, conflict = resolve_code_executor_preference(
        requested=CodeExecutor.OTARI, workspace=CodeExecutor.OTARI, deployment=CodeExecutor.PROVIDER
    )
    assert preference is CodeExecutor.OTARI
    assert conflict is False


# --- turning a preference into a decision -----------------------------------------


@pytest.mark.parametrize("native_available", [True, False])
@pytest.mark.parametrize("sandbox_configured", [True, False])
def test_an_explicit_preference_is_returned_as_asked(native_available: bool, sandbox_configured: bool) -> None:
    for explicit in (CodeExecutor.OTARI, CodeExecutor.PROVIDER):
        assert (
            decide_code_executor(explicit, sandbox_configured=sandbox_configured, native_available=native_available)
            is explicit
        )


def test_auto_prefers_a_provider_that_runs_the_tool_natively() -> None:
    assert (
        decide_code_executor(CodeExecutor.AUTO, sandbox_configured=True, native_available=True) is CodeExecutor.PROVIDER
    )


def test_auto_brings_the_code_here_when_the_provider_cannot_run_it() -> None:
    assert (
        decide_code_executor(CodeExecutor.AUTO, sandbox_configured=True, native_available=False) is CodeExecutor.OTARI
    )


def test_auto_leaves_the_provider_in_charge_when_there_is_no_sandbox() -> None:
    """Nothing to bring the code to, so the declaration is forwarded as it always was."""
    assert (
        decide_code_executor(CodeExecutor.AUTO, sandbox_configured=False, native_available=False)
        is CodeExecutor.PROVIDER
    )


# --- which declarations a provider runs natively -----------------------------------


def test_anthropics_dated_keyword_is_native_on_messages_against_anthropic() -> None:
    assert provider_runs_code_natively(ANTHROPIC_DATED, provider="anthropic", dialect=Dialect.MESSAGES) is True


def test_openais_interpreter_is_native_on_responses_against_openai() -> None:
    assert provider_runs_code_natively(OPENAI_INTERPRETER, provider="openai", dialect=Dialect.RESPONSES) is True


@pytest.mark.parametrize(
    ("entry", "provider", "dialect"),
    [
        (ANTHROPIC_DATED, "mistral", Dialect.MESSAGES),  # the model swap the executor exists for
        (ANTHROPIC_DATED, "anthropic", Dialect.CHAT),  # no native form on Chat Completions
        (ANTHROPIC_DATED, "anthropic", Dialect.RESPONSES),  # Anthropic's words in OpenAI's format
        (OPENAI_INTERPRETER, "openai", Dialect.CHAT),
        (OPENAI_INTERPRETER, "anthropic", Dialect.RESPONSES),
        (BARE, "anthropic", Dialect.MESSAGES),  # the bare short form is nobody's
        (BARE, "openai", Dialect.RESPONSES),
        (ANTHROPIC_DATED, None, Dialect.MESSAGES),  # provider unknown
        (None, "anthropic", Dialect.MESSAGES),
    ],
)
def test_everything_else_is_not_natively_served(
    entry: dict[str, str] | None, provider: str | None, dialect: Dialect
) -> None:
    assert provider_runs_code_natively(entry, provider=provider, dialect=dialect) is False


def test_provider_name_is_matched_case_insensitively() -> None:
    assert provider_runs_code_natively(ANTHROPIC_DATED, provider="Anthropic", dialect=Dialect.MESSAGES) is True


@pytest.mark.parametrize(
    ("entry", "dialect"),
    [(BARE, Dialect.CHAT), (BARE, Dialect.MESSAGES), (ANTHROPIC_DATED, Dialect.MESSAGES)],
)
def test_gemini_runs_code_natively_on_chat_and_messages(entry: dict[str, str], dialect: Dialect) -> None:
    assert provider_runs_code_natively(entry, provider="gemini", dialect=dialect) is True


def test_vertex_is_not_assumed_to_run_code_natively() -> None:
    """Its provider serves Claude and Mistral models too, and the answer is per provider."""
    assert provider_runs_code_natively(BARE, provider="vertexai", dialect=Dialect.CHAT) is False
    assert provider_runs_code_natively(ANTHROPIC_DATED, provider="vertexai", dialect=Dialect.MESSAGES) is False
    assert with_native_code_execution_tool([BARE], provider="vertexai") == [BARE]


@pytest.mark.parametrize(
    ("entry", "dialect"),
    [
        (ANTHROPIC_DATED, Dialect.CHAT),
        (OPENAI_INTERPRETER, Dialect.CHAT),
        (BARE, Dialect.RESPONSES),
        (OPENAI_INTERPRETER, Dialect.RESPONSES),
    ],
)
def test_gemini_does_not_serve_other_pairings(entry: dict[str, str], dialect: Dialect) -> None:
    assert provider_runs_code_natively(entry, provider="gemini", dialect=dialect) is False


def test_gemini_attempt_gets_the_keyword_in_geminis_own_form() -> None:
    function: dict[str, Any] = {"type": "function", "function": {"name": "lookup", "parameters": {}}}
    tools: list[dict[str, Any]] = [function, ANTHROPIC_DATED, BARE]

    assert with_native_code_execution_tool(tools, provider="gemini") == [function, {"code_execution": {}}]
    assert tools == [function, ANTHROPIC_DATED, BARE]


def test_non_gemini_attempt_keeps_the_keyword_as_written() -> None:
    tools = [ANTHROPIC_DATED]

    assert with_native_code_execution_tool(tools, provider="anthropic") is tools


def test_provider_attempt_kwargs_reads_the_provider_from_the_selector() -> None:
    kwargs = {"model": "gemini:gemini-2.5-flash", "tools": [BARE]}

    assert provider_attempt_kwargs(kwargs)["tools"] == [{"code_execution": {}}]
    assert provider_attempt_kwargs(provider_attempt_kwargs(kwargs)) == provider_attempt_kwargs(kwargs)


@pytest.mark.parametrize("model", ["openai:gpt-5", "not-a-provider:x", ""])
def test_provider_attempt_kwargs_leaves_other_selectors_alone(model: str) -> None:
    kwargs = {"model": model, "tools": [BARE]}

    assert provider_attempt_kwargs(kwargs) is kwargs


def test_geminis_own_declaration_is_admitted_as_the_bare_keyword() -> None:
    """So a workspace pin, or a fallback with no native code execution, decides it like any keyword."""
    function: dict[str, Any] = {"type": "function", "function": {"name": "lookup", "parameters": {}}}
    google_search: dict[str, Any] = {"google_search": {}}

    assert with_typed_code_execution_tool([{"code_execution": {}}, function, google_search]) == [
        BARE,
        function,
        google_search,
    ]
    tools = [function, google_search]
    assert with_typed_code_execution_tool(tools) is tools
    assert with_typed_code_execution_tool(None) is None


def test_geminis_own_declaration_is_claimed_where_the_executor_says_otari() -> None:
    typed = with_typed_code_execution_tool([{"code_execution": {}}])

    claimed, remaining = extract_code_execution_tool(typed, intercept=True)

    assert claimed == BARE
    assert remaining is None


# --- which native result shape a caller expects back -----------------------------------


def test_dated_anthropic_keyword_expects_messages_blocks() -> None:
    assert native_code_execution_dialect(ANTHROPIC_DATED) == "messages"


def test_openai_interpreter_expects_a_responses_item() -> None:
    assert native_code_execution_dialect(OPENAI_INTERPRETER) == "responses"


@pytest.mark.parametrize("entry", [BARE, {"type": "otari_code_execution"}, None, {}])
def test_other_declarations_expect_the_plain_result(entry: dict[str, str] | None) -> None:
    assert native_code_execution_dialect(entry) is None


# --- finding and claiming the keyword --------------------------------------------------


def test_the_first_provider_keyword_is_found_without_being_removed() -> None:
    tools: list[dict[str, Any]] = [{"type": "function", "function": {"name": "f"}}, OPENAI_INTERPRETER, BARE]
    assert first_provider_code_execution_tool(tools) is OPENAI_INTERPRETER
    assert len(tools) == 3


def test_a_function_named_code_execution_is_the_callers_own() -> None:
    assert first_provider_code_execution_tool([{"type": "function", "function": {"name": "code_execution"}}]) is None


def test_intercept_claims_the_provider_keyword_and_leaves_the_rest() -> None:
    user_tool = {"type": "function", "function": {"name": "get_weather"}}
    entry, remaining = extract_code_execution_tool([user_tool, ANTHROPIC_DATED], intercept=True)
    assert entry == ANTHROPIC_DATED
    assert remaining == [user_tool]


def test_intercept_off_still_leaves_the_provider_keyword_alone() -> None:
    entry, remaining = extract_code_execution_tool([ANTHROPIC_DATED])
    assert entry is None
    assert remaining == [ANTHROPIC_DATED]


# --- the deployment setting ----------------------------------------------------------


def test_unset_means_auto() -> None:
    assert GatewayConfig().effective_code_executor() is CodeExecutor.AUTO


def test_the_config_field_is_normalized_and_validated() -> None:
    assert GatewayConfig(code_execution_executor="Provider").effective_code_executor() is CodeExecutor.PROVIDER
    with pytest.raises(ValueError, match="code_execution_executor"):
        GatewayConfig(code_execution_executor="anthropic")


def test_the_env_var_fills_in_when_the_override_is_cleared(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTARI_CODE_EXECUTION_EXECUTOR", "otari")
    config = GatewayConfig()
    config.code_execution_executor = None
    assert config.effective_code_executor() is CodeExecutor.OTARI


def test_the_dashboard_setting_is_a_closed_vocabulary() -> None:
    assert get_field_options("code_execution_executor") == ["auto", "otari", "provider"]
    assert get_field_options("sandbox_url") is None
    assert validate_value("code_execution_executor", " OTARI ") == "otari"
    assert validate_value("code_execution_executor", "") is None
    with pytest.raises(ValueError, match="must be one of"):
        validate_value("code_execution_executor", "anthropic")


def test_the_workspace_policy_reads_the_same_vocabulary_the_same_way() -> None:
    padded = WorkspaceCodeExecutionPolicyUpdate.model_validate({"enabled": True, "executor": " OTARI "})
    assert padded.executor is CodeExecutor.OTARI
    assert WorkspaceCodeExecutionPolicyUpdate(enabled=True).executor is None
    with pytest.raises(ValidationError, match="executor"):
        WorkspaceCodeExecutionPolicyUpdate.model_validate({"enabled": True, "executor": "anthropic"})


def test_a_blank_executor_means_no_pin_as_a_blank_image_means_no_image() -> None:
    for blank in ("", "   "):
        policy = WorkspaceCodeExecutionPolicyUpdate.model_validate({"enabled": True, "executor": blank})
        assert policy.executor is None


def test_declaration_forms_include_the_provider_keywords_unless_the_provider_owns_them() -> None:
    assert code_execution_declaration_forms(GatewayConfig()) == [
        "otari_code_execution",
        "code_execution",
        "code_interpreter",
        "code_execution_<date>",
    ]
    assert code_execution_declaration_forms(GatewayConfig(code_execution_executor="provider")) == [
        "otari_code_execution"
    ]


# --- staging attachments follows the executor ---------------------------------------------


def _chain(provider: str | None, fallbacks: Sequence[str]) -> list[LLMProvider | None]:
    return [LLMProvider(provider) if provider else None, *(LLMProvider(name) for name in fallbacks)]


def _requested(
    tools: list[dict[str, Any]],
    *,
    provider: str | None,
    fallbacks: Sequence[str] = (),
    dialect: Dialect = Dialect.MESSAGES,
    header: str | None = None,
    pin: CodeExecutor | None = None,
    **config: Any,
) -> bool:
    return sandbox_requested(
        tools,
        config=GatewayConfig(sandbox_url="http://sandbox:8080", **config),
        providers=_chain(provider, fallbacks),
        dialect=dialect,
        code_execution_header=header,
        workspace_executor=pin,
    )


def test_the_explicit_type_always_stages() -> None:
    assert _requested([{"type": "otari_code_execution"}], provider="anthropic") is True


def test_a_natively_served_declaration_does_not_stage() -> None:
    assert _requested([ANTHROPIC_DATED], provider="anthropic") is False


def test_a_declaration_the_provider_cannot_run_stages() -> None:
    assert _requested([ANTHROPIC_DATED], provider="mistral") is True
    assert _requested([BARE], provider="anthropic") is True


def test_a_fallback_that_cannot_run_the_declaration_stages() -> None:
    # That fallback's attempt runs the code on the sandbox, whatever the head does.
    assert _requested([ANTHROPIC_DATED], provider="anthropic", fallbacks=["vertexai"]) is True
    assert _requested([ANTHROPIC_DATED], provider="anthropic", fallbacks=["anthropic"]) is False
    assert _requested([ANTHROPIC_DATED], provider="anthropic", fallbacks=["vertexai"], header="provider") is False


def test_the_deployment_default_decides_staging_too() -> None:
    assert _requested([ANTHROPIC_DATED], provider="anthropic", code_execution_executor="otari") is True
    assert _requested([BARE], provider="mistral", code_execution_executor="provider") is False


def test_a_workspace_pin_decides_staging_over_the_header_and_the_default() -> None:
    # The same three layers admission composes: a pin pulling a natively served
    # declaration here stages, and one pushing it to the provider does not.
    assert _requested([ANTHROPIC_DATED], provider="anthropic", pin=CodeExecutor.OTARI) is True
    assert _requested([ANTHROPIC_DATED], provider="mistral", pin=CodeExecutor.PROVIDER) is False
    assert _requested([BARE], provider="mistral", header="otari", pin=CodeExecutor.PROVIDER) is False


def test_no_sandbox_means_nothing_is_staged() -> None:
    assert (
        sandbox_requested(
            [BARE],
            config=GatewayConfig(),
            providers=[LLMProvider("mistral")],
            dialect=Dialect.MESSAGES,
            code_execution_header=None,
        )
        is False
    )


def _provider_runs(
    tools: list[dict[str, Any]],
    *,
    provider: str | None,
    fallbacks: Sequence[str] = (),
    header: str | None = None,
    pin: CodeExecutor | None = None,
    sandbox: bool = True,
    **config: Any,
) -> bool:
    return provider_container_requested(
        tools,
        config=GatewayConfig(sandbox_url="http://sandbox:8080" if sandbox else None, **config),
        providers=_chain(provider, fallbacks),
        dialect=Dialect.MESSAGES,
        code_execution_header=header,
        workspace_executor=pin,
    )


def test_a_natively_served_declaration_runs_in_the_providers_container() -> None:
    assert _provider_runs([ANTHROPIC_DATED], provider="anthropic") is True
    assert _provider_runs([ANTHROPIC_DATED], provider="anthropic", sandbox=False) is True


def test_the_explicit_type_never_runs_in_the_providers_container() -> None:
    assert _provider_runs([{"type": "otari_code_execution"}, ANTHROPIC_DATED], provider="anthropic") is False


def test_a_declaration_the_provider_cannot_run_is_not_its_container() -> None:
    assert _provider_runs([ANTHROPIC_DATED], provider="mistral") is False
    assert _provider_runs([BARE], provider="anthropic") is False
    assert _provider_runs([], provider="anthropic") is False


def test_any_candidate_that_runs_the_declaration_natively_uses_its_container() -> None:
    # Each native candidate's attempt runs the code in its own container, whoever is first.
    assert _provider_runs([ANTHROPIC_DATED], provider="anthropic", fallbacks=["vertexai"]) is True
    assert _provider_runs([ANTHROPIC_DATED], provider="vertexai", fallbacks=["anthropic"]) is True
    assert _provider_runs([ANTHROPIC_DATED], provider="anthropic", fallbacks=["anthropic"]) is True
    assert _provider_runs([ANTHROPIC_DATED], provider="anthropic", fallbacks=["vertexai"], sandbox=False) is True
    # An executor asked for decides every candidate as it decides the head.
    assert _provider_runs([ANTHROPIC_DATED], provider="mistral", fallbacks=["anthropic"], header="provider") is False
    assert _provider_runs([ANTHROPIC_DATED], provider="anthropic", fallbacks=["vertexai"], header="otari") is False


def test_the_header_the_pin_and_the_default_can_each_bring_the_code_to_the_sandbox() -> None:
    assert _provider_runs([ANTHROPIC_DATED], provider="anthropic", header="otari") is False
    assert _provider_runs([ANTHROPIC_DATED], provider="anthropic", pin=CodeExecutor.OTARI) is False
    assert _provider_runs([ANTHROPIC_DATED], provider="anthropic", code_execution_executor="otari") is False


def test_a_header_outside_the_vocabulary_decides_nothing() -> None:
    assert _provider_runs([ANTHROPIC_DATED], provider="anthropic", header="somewhere-else") is False


# --- admission, per candidate ------------------------------------------------------------------


async def _declare(
    tools: list[dict[str, Any]],
    *,
    policy: ResolvedCodeExecutionPolicy | None = None,
    container_id: object = None,
    sandbox: bool = True,
    header: str | None = None,
) -> DeclaredCodeExecution:
    async def _policy() -> ResolvedCodeExecutionPolicy | None:
        return policy

    return await declare_code_execution(
        tools,
        container_id=container_id,
        code_execution_header=header,
        config=GatewayConfig(sandbox_url="http://sandbox:8080" if sandbox else None),
        resolve_policy=_policy,
        container_registry=None,
    )


def _claims(declared: DeclaredCodeExecution, providers: Sequence[str | None]) -> list[bool]:
    declaration = declared.provider_declaration()
    if declaration is None:
        return [False for _ in providers]
    decided = decide_candidate_tools([declaration], providers=providers, dialect=Dialect.MESSAGES)
    return [CODE_EXECUTION_TOOL_NAME in candidate.claimed for candidate in decided]


def _disabled() -> ResolvedCodeExecutionPolicy:
    return ResolvedCodeExecutionPolicy(
        enabled=False, default_purpose_hint=None, max_iterations=None, exec_timeout_s=None, image=None, tools=None
    )


@pytest.mark.asyncio
async def test_each_way_of_running_the_keyword_is_admitted_on_its_own() -> None:
    tools = [dict(ANTHROPIC_DATED)]
    declared = await _declare(tools)
    assert _claims(declared, ["anthropic", "vertexai"]) == [False, True]

    native = await declared.admit(claimed=False, beside_sandbox=True)
    sandboxed = await declared.admit(claimed=True, beside_sandbox=True)

    assert native.executor is CodeExecutor.PROVIDER
    assert not native.use_sandbox
    assert native.tools_after_sandbox == tools
    assert sandboxed.use_sandbox
    assert sandboxed.tools_after_sandbox is None
    # The native attempt forwards the caller's own entry, so the sandbox's is a copy of it.
    assert sandboxed.tool_entry == ANTHROPIC_DATED
    assert sandboxed.tool_entry is not tools[0]


@pytest.mark.asyncio
async def test_a_sandboxed_attempt_forwards_no_second_keyword() -> None:
    user_tool = {"type": "function", "function": {"name": "get_weather"}}
    declared = await _declare([dict(ANTHROPIC_DATED), user_tool, dict(BARE)])

    sandboxed = await declared.admit(claimed=True, beside_sandbox=True)

    assert sandboxed.use_sandbox
    # Left in place, the second keyword would reach a Gemini attempt as its native tool.
    assert sandboxed.tools_after_sandbox == [user_tool]


@pytest.mark.asyncio
async def test_a_refusal_of_one_way_leaves_the_other_admitted() -> None:
    declared = await _declare([ANTHROPIC_DATED], policy=_disabled())

    native = await declared.admit(claimed=False, beside_sandbox=True)
    assert native.executor is CodeExecutor.PROVIDER
    with pytest.raises(CodeExecutionRefusedError):
        await declared.admit(claimed=True, beside_sandbox=True)


@pytest.mark.asyncio
async def test_otaris_auto_container_is_left_out_beside_the_sandbox_and_refused_without_it() -> None:
    declared = await _declare([ANTHROPIC_DATED], container_id="auto")

    assert not (await declared.admit(claimed=False, beside_sandbox=True)).use_sandbox
    with pytest.raises(CodeExecutionDeclarationError):
        await declared.admit(claimed=False, beside_sandbox=False)


@pytest.mark.asyncio
async def test_beside_the_explicit_type_every_candidate_runs_alike() -> None:
    explicit = await _declare([{"type": "otari_code_execution"}, ANTHROPIC_DATED])
    assert _claims(explicit, ["anthropic", "vertexai"]) == [True, True]
    assert (await explicit.admit(claimed=True, beside_sandbox=True)).use_sandbox


@pytest.mark.asyncio
async def test_candidates_that_agree_are_decided_alike() -> None:
    declared = await _declare([ANTHROPIC_DATED])

    assert _claims(declared, ["anthropic", "anthropic"]) == [False, False]
    assert _claims(declared, ["vertexai", "bedrock"]) == [True, True]


@pytest.mark.asyncio
async def test_without_a_sandbox_nothing_is_claimed_and_nothing_runs_here() -> None:
    declared = await _declare([ANTHROPIC_DATED], sandbox=False)

    assert _claims(declared, ["anthropic", "vertexai"]) == [False, False]
    admitted = await declared.admit(claimed=False, beside_sandbox=False)
    assert admitted.executor is None
    assert not admitted.use_sandbox

    with pytest.raises(CodeExecutionDeclarationError):
        await _declare([ANTHROPIC_DATED], sandbox=False, header="otari")


@pytest.mark.asyncio
@pytest.mark.parametrize("header", [None, "auto"])
async def test_a_held_sandbox_resumes_under_an_auto_pin(header: str | None) -> None:
    policy = ResolvedCodeExecutionPolicy(
        enabled=True,
        default_purpose_hint=None,
        max_iterations=None,
        exec_timeout_s=None,
        image=None,
        tools=None,
        executor=CodeExecutor.AUTO,
    )

    declared = await _declare([dict(ANTHROPIC_DATED)], policy=policy, container_id="otari_cntr_1", header=header)

    assert _claims(declared, ["anthropic"]) == [True]


@pytest.mark.parametrize("header", [None, "auto"])
@pytest.mark.parametrize("pin", [None, CodeExecutor.AUTO])
def test_a_held_sandbox_is_staged_for_as_it_is_admitted(header: str | None, pin: CodeExecutor | None) -> None:
    held = "otari_cntr_1"
    for tools, container_id in (([ANTHROPIC_DATED], held), ([{**ANTHROPIC_DATED, "container": held}], None)):
        config = GatewayConfig(sandbox_url="http://sandbox:8080")
        providers = _chain("anthropic", ())
        assert sandbox_requested(
            tools,
            config=config,
            providers=providers,
            dialect=Dialect.MESSAGES,
            code_execution_header=header,
            workspace_executor=pin,
            container_id=container_id,
        )
        assert not provider_container_requested(
            tools,
            config=config,
            providers=providers,
            dialect=Dialect.MESSAGES,
            code_execution_header=header,
            workspace_executor=pin,
            container_id=container_id,
        )


@pytest.mark.asyncio
async def test_a_held_sandbox_does_not_override_a_provider_pin_or_a_switched_off_policy() -> None:
    with pytest.raises(CodeExecutionRefusedError):
        await _declare(
            [dict(ANTHROPIC_DATED)],
            policy=replace(_disabled(), enabled=True, executor=CodeExecutor.PROVIDER),
            container_id="otari_cntr_1",
        )

    declared = await _declare([dict(ANTHROPIC_DATED)], policy=_disabled(), container_id="otari_cntr_1")
    with pytest.raises(CodeExecutionRefusedError):
        await declared.admit(claimed=True, beside_sandbox=False)
