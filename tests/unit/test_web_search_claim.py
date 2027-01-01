"""Who runs a provider-named web-search declaration: the provider or the gateway."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from gateway.core.config import GatewayConfig
from gateway.exceptions.tools_exceptions import (
    WebSearchInterceptedError,
    WebToolDeclarationError,
    WebToolExecutorPinnedError,
)
from gateway.models.tools import CodeExecutor
from gateway.services.tools import (
    WEB_FETCH_TOOL_NAME,
    WEB_SEARCH_TOOL_NAME,
    Dialect,
    WebClaims,
    decide_candidate_tools,
    extract_web_tools,
    read_web_declarations,
    responses_search_defaults,
)
from gateway.services.tools._web_declarations import (
    extract_web_search_tool,
    first_provider_web_search_tool,
    parse_web_search_header,
    provider_runs_web_search_natively,
    web_search_header_conflicts,
)

ANTHROPIC_DATED = {"type": "web_search_20250305", "name": "web_search"}
OPENAI_BARE = {"type": "web_search"}
# A search tool the deployment runs, so Otari can run a search itself.
SEARCH_TOOLS = {"searxng": {"provider": "searxng", "api_base": "http://search.invalid"}}


@pytest.mark.parametrize(
    ("entry", "provider", "dialect", "native"),
    [
        (ANTHROPIC_DATED, "anthropic", Dialect.MESSAGES, True),
        (OPENAI_BARE, "openai", Dialect.RESPONSES, True),
        ({"type": "web_search_preview"}, "openai", Dialect.RESPONSES, True),
        ({"type": "web_search_preview_2025_03_11"}, "openai", Dialect.RESPONSES, True),
        (ANTHROPIC_DATED, "openai", Dialect.RESPONSES, False),
        (OPENAI_BARE, "anthropic", Dialect.MESSAGES, False),
        ({"type": "web_search_preview"}, "anthropic", Dialect.MESSAGES, False),
        (ANTHROPIC_DATED, "bedrock", Dialect.MESSAGES, False),
        (ANTHROPIC_DATED, "openai", Dialect.MESSAGES, False),
        (ANTHROPIC_DATED, "anthropic", Dialect.CHAT, False),
        (ANTHROPIC_DATED, "anthropic", Dialect.RESPONSES, False),
        ({"type": "web_search_20260209", "name": "web_search"}, "Anthropic", Dialect.MESSAGES, True),
        (OPENAI_BARE, "anthropic", Dialect.CHAT, False),
        (OPENAI_BARE, "anthropic", Dialect.RESPONSES, False),
        ({"type": "web_search_preview"}, "anthropic", Dialect.RESPONSES, False),
        ({"type": "web_search_20250305_extra"}, "anthropic", Dialect.RESPONSES, False),
        (ANTHROPIC_DATED, "mistral", Dialect.CHAT, False),
        (ANTHROPIC_DATED, "bedrock", Dialect.RESPONSES, False),
        (ANTHROPIC_DATED, None, Dialect.MESSAGES, False),
        ({"type": "otari_web_search"}, "anthropic", Dialect.MESSAGES, False),
    ],
)
def test_native_only_in_the_providers_own_wire_format(
    entry: dict[str, str], provider: str | None, dialect: Dialect, native: bool
) -> None:
    assert provider_runs_web_search_natively(entry, provider=provider, dialect=dialect) is native


@pytest.mark.parametrize(
    ("entry", "dialect", "model", "native"),
    [
        (ANTHROPIC_DATED, Dialect.MESSAGES, "deepseek-flash", True),
        (ANTHROPIC_DATED, Dialect.MESSAGES, "deepseek-v4-pro", True),
        (ANTHROPIC_DATED, Dialect.MESSAGES, None, True),
        (OPENAI_BARE, Dialect.RESPONSES, "deepseek-v4-pro", True),
        # deepseek-flash ignores the keyword on Responses and answers without searching.
        (OPENAI_BARE, Dialect.RESPONSES, "deepseek-flash", False),
        (OPENAI_BARE, Dialect.RESPONSES, None, False),
        ({"type": "web_search_preview"}, Dialect.RESPONSES, "deepseek-v4-pro", False),
        (ANTHROPIC_DATED, Dialect.RESPONSES, "deepseek-v4-pro", False),
        (OPENAI_BARE, Dialect.MESSAGES, "deepseek-v4-pro", False),
        (ANTHROPIC_DATED, Dialect.CHAT, "deepseek-v4-pro", False),
    ],
)
def test_deepseek_runs_both_keywords_on_the_matching_api_and_responses_on_v4_pro_only(
    entry: dict[str, str], dialect: Dialect, model: str | None, native: bool
) -> None:
    assert provider_runs_web_search_natively(entry, provider="deepseek", dialect=dialect, model=model) is native


def test_auto_decides_each_deepseek_candidate_by_its_model() -> None:
    config = GatewayConfig(search_tools=SEARCH_TOOLS)
    declarations = asyncio.run(
        read_web_declarations([OPENAI_BARE], web_search_header="auto", config=config, uniform=False)
    )
    decided = decide_candidate_tools(
        declarations,
        providers=["deepseek", "deepseek"],
        models=["deepseek-v4-pro", "deepseek-flash"],
        dialect=Dialect.RESPONSES,
    )
    assert [WEB_SEARCH_TOOL_NAME in candidate.native for candidate in decided] == [True, False]
    assert [WEB_SEARCH_TOOL_NAME in candidate.claimed for candidate in decided] == [False, True]


def test_without_models_no_candidate_runs_a_search_only_some_models_run() -> None:
    config = GatewayConfig(search_tools=SEARCH_TOOLS)
    declarations = asyncio.run(
        read_web_declarations([OPENAI_BARE], web_search_header="auto", config=config, uniform=False)
    )
    (decided,) = decide_candidate_tools(declarations, providers=["deepseek"], dialect=Dialect.RESPONSES)
    assert WEB_SEARCH_TOOL_NAME in decided.claimed


@pytest.fixture(autouse=True)
def _no_search_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OTARI_WEB_SEARCH_INTERCEPT", raising=False)


def _claimed(
    *,
    requested: CodeExecutor | None,
    intercept: bool = False,
    backend_configured: bool = True,
    providers: list[str | None],
    entry: dict[str, Any] | None = ANTHROPIC_DATED,
    uniform: bool = False,
    dialect: Dialect = Dialect.MESSAGES,
) -> list[bool]:
    """Whether Otari runs the search on each candidate in ``providers``, head first."""
    config = GatewayConfig(search_tools=SEARCH_TOOLS if backend_configured else {}, web_search_intercept=intercept)
    declarations = asyncio.run(
        read_web_declarations(
            [entry] if entry is not None else [],
            web_search_header=requested.value if requested is not None else None,
            config=config,
            uniform=uniform,
        )
    )
    decided = decide_candidate_tools(declarations, providers=providers, dialect=dialect)
    return [WEB_SEARCH_TOOL_NAME in candidate.claimed for candidate in decided]


def _claims(*, provider: str | None = "bedrock", **kwargs: Any) -> bool:
    return _claimed(providers=[provider], **kwargs)[0]


@pytest.mark.parametrize("provider", ["anthropic", "bedrock"])
def test_without_the_header_or_interception_nothing_is_claimed(provider: str) -> None:
    assert not _claims(requested=None, provider=provider)


@pytest.mark.parametrize("provider", ["anthropic", "bedrock"])
def test_without_the_header_interception_claims_everything(provider: str) -> None:
    assert _claims(requested=None, intercept=True, provider=provider)


def test_auto_keeps_a_providers_own_search() -> None:
    assert not _claims(requested=CodeExecutor.AUTO, provider="anthropic")


def test_auto_claims_a_search_the_provider_cannot_run() -> None:
    assert _claims(requested=CodeExecutor.AUTO, provider="bedrock")


@pytest.mark.parametrize(
    ("providers", "claimed"),
    [
        (["anthropic", "anthropic"], [False, False]),
        (["anthropic", "bedrock"], [False, True]),
        (["bedrock", "anthropic"], [True, False]),
        (["anthropic", None], [False, True]),
    ],
    ids=["all-native", "non-native-fallback", "non-native-head", "unknown-fallback"],
)
def test_auto_decides_each_candidate_on_its_own(providers: list[str | None], claimed: list[bool]) -> None:
    assert _claimed(requested=CodeExecutor.AUTO, providers=providers) == claimed


@pytest.mark.parametrize("dialect", [Dialect.CHAT, Dialect.RESPONSES])
def test_auto_claims_anthropic_search_outside_messages(dialect: Dialect) -> None:
    # Off Messages, any-llm keeps Anthropic's search results out of the reply and the trace,
    # so the gateway's own search is the one that returns citations.
    assert _claimed(requested=CodeExecutor.AUTO, providers=["anthropic"], dialect=dialect) == [True]


def test_a_uniform_auto_claims_for_every_candidate_unless_all_run_the_search() -> None:
    assert _claimed(requested=CodeExecutor.AUTO, providers=["anthropic", "bedrock"], uniform=True) == [True, True]
    assert _claimed(requested=CodeExecutor.AUTO, providers=["anthropic", "anthropic"], uniform=True) == [False, False]


@pytest.mark.parametrize("requested", [None, CodeExecutor.AUTO, CodeExecutor.OTARI])
@pytest.mark.parametrize("dialect", list(Dialect))
def test_interception_claims_whatever_else_the_header_asks(requested: CodeExecutor | None, dialect: Dialect) -> None:
    assert _claims(requested=requested, intercept=True, provider="anthropic", dialect=dialect)


def test_the_header_cannot_undo_interception() -> None:
    with pytest.raises(WebSearchInterceptedError):
        _claims(requested=CodeExecutor.PROVIDER, intercept=True, provider="anthropic")


@pytest.mark.parametrize("dialect", list(Dialect))
def test_otari_claims_even_a_native_search(dialect: Dialect) -> None:
    assert _claims(requested=CodeExecutor.OTARI, provider="anthropic", dialect=dialect)


@pytest.mark.parametrize("intercept", [False, True])
def test_explicit_otari_web_search_is_always_extracted(intercept: bool) -> None:
    explicit = {"type": "otari_web_search"}
    assert extract_web_search_tool([explicit], intercept=intercept) == (explicit, None)


@pytest.mark.parametrize(
    ("requested", "intercept", "conflicts"),
    [
        (CodeExecutor.PROVIDER, True, True),
        (CodeExecutor.AUTO, True, False),
        (CodeExecutor.OTARI, True, False),
        (None, True, False),
        (CodeExecutor.PROVIDER, False, False),
    ],
)
def test_only_provider_under_interception_conflicts(
    requested: CodeExecutor | None, intercept: bool, conflicts: bool
) -> None:
    assert web_search_header_conflicts(requested, intercept=intercept) is conflicts


@pytest.mark.parametrize("requested", [None, *CodeExecutor])
def test_nothing_is_claimed_without_a_backend(requested: CodeExecutor | None) -> None:
    assert not _claims(requested=requested, intercept=True, backend_configured=False)


def test_nothing_is_claimed_without_a_provider_keyword() -> None:
    assert not _claims(requested=CodeExecutor.OTARI, intercept=True, entry=None)


def test_a_function_named_web_search_is_not_a_keyword() -> None:
    tools: list[dict[str, Any]] = [{"type": "function", "function": {"name": "web_search"}}, ANTHROPIC_DATED]
    assert first_provider_web_search_tool(tools) is ANTHROPIC_DATED


@pytest.mark.parametrize(("value", "expected"), [(None, None), ("  ", None), (" AUTO ", CodeExecutor.AUTO)])
def test_header_parses_case_insensitively(value: str | None, expected: CodeExecutor | None) -> None:
    assert parse_web_search_header(value) is expected


def test_an_unknown_header_value_is_an_error() -> None:
    with pytest.raises(ValueError, match="Otari-Web-Search"):
        parse_web_search_header("gateway")


# --- workspace pins ---------------------------------------------------------------


def _pinned_claims(
    tools: list[dict[str, Any]],
    *,
    search_pin: CodeExecutor | None = None,
    fetch_pin: CodeExecutor | None = None,
    search_header: str | None = None,
    fetch_header: str | None = None,
    intercept: bool = False,
    provider: str = "anthropic",
    default_search_auto: bool = False,
) -> set[str]:
    """What Otari runs on one candidate, with the workspace pins given."""

    async def executors() -> tuple[CodeExecutor | None, CodeExecutor | None]:
        return search_pin, fetch_pin

    config = GatewayConfig(search_tools=SEARCH_TOOLS, web_search_intercept=intercept, web_fetch_enabled=True)
    declarations = asyncio.run(
        read_web_declarations(
            tools,
            web_search_header=search_header,
            web_fetch_header=fetch_header,
            config=config,
            uniform=False,
            resolve_executors=executors,
            default_search_auto=default_search_auto,
        )
    )
    (decided,) = decide_candidate_tools(declarations, providers=[provider], dialect=Dialect.MESSAGES)
    return set(decided.claimed)


_ANTHROPIC_FETCH = {"type": "web_fetch_20250910", "name": "web_fetch"}


def test_a_workspace_pin_claims_anthropics_own_keywords_without_any_header() -> None:
    claimed = _pinned_claims(
        [ANTHROPIC_DATED, _ANTHROPIC_FETCH], search_pin=CodeExecutor.OTARI, fetch_pin=CodeExecutor.OTARI
    )
    assert claimed == {WEB_SEARCH_TOOL_NAME, WEB_FETCH_TOOL_NAME}


def test_each_tool_has_its_own_pin() -> None:
    claimed = _pinned_claims([ANTHROPIC_DATED, _ANTHROPIC_FETCH], search_pin=CodeExecutor.OTARI)
    assert claimed == {WEB_SEARCH_TOOL_NAME}


def test_a_provider_pin_forwards_what_the_header_would_have_claimed() -> None:
    claimed = _pinned_claims(
        [ANTHROPIC_DATED], search_pin=CodeExecutor.PROVIDER, provider="mistral", default_search_auto=True
    )
    assert claimed == set()


@pytest.mark.parametrize(
    ("pin", "header", "fetch"),
    [
        (CodeExecutor.PROVIDER, "otari", False),
        (CodeExecutor.OTARI, "provider", False),
        (CodeExecutor.OTARI, "auto", True),
    ],
)
def test_a_header_that_disagrees_with_the_pin_is_refused(pin: CodeExecutor, header: str, fetch: bool) -> None:
    with pytest.raises(WebToolExecutorPinnedError):
        if fetch:
            _pinned_claims([_ANTHROPIC_FETCH], fetch_pin=pin, fetch_header=header)
        else:
            _pinned_claims([ANTHROPIC_DATED], search_pin=pin, search_header=header)


def test_a_header_that_agrees_with_the_pin_is_fine() -> None:
    claimed = _pinned_claims([ANTHROPIC_DATED], search_pin=CodeExecutor.OTARI, search_header="OTARI")
    assert claimed == {WEB_SEARCH_TOOL_NAME}


def test_interception_claims_a_search_the_workspace_pinned_to_the_provider() -> None:
    claimed = _pinned_claims([ANTHROPIC_DATED], search_pin=CodeExecutor.PROVIDER, intercept=True)
    assert claimed == {WEB_SEARCH_TOOL_NAME}


def test_the_pins_are_read_only_for_a_provider_keyword_the_deployment_could_run() -> None:
    read = 0

    async def executors() -> tuple[CodeExecutor | None, CodeExecutor | None]:
        nonlocal read
        read += 1
        return CodeExecutor.OTARI, CodeExecutor.OTARI

    for tools, config in (
        ([{"type": "otari_web_search"}], GatewayConfig(search_tools=SEARCH_TOOLS)),
        ([ANTHROPIC_DATED], GatewayConfig()),
    ):
        asyncio.run(
            read_web_declarations(
                tools, web_search_header=None, config=config, uniform=False, resolve_executors=executors
            )
        )
    assert read == 0


@pytest.mark.parametrize(
    ("backend", "intercept", "expected"),
    [(False, False, [False, False]), (True, False, [False, True]), (True, True, [True, True])],
)
def test_search_auto_default_needs_a_backend_and_respects_interception(
    backend: bool, intercept: bool, expected: list[bool]
) -> None:
    config = GatewayConfig(search_tools=SEARCH_TOOLS if backend else {}, web_search_intercept=intercept)
    declarations = asyncio.run(
        read_web_declarations(
            [OPENAI_BARE], web_search_header=None, default_search_auto=True, config=config, uniform=False
        )
    )
    decisions = decide_candidate_tools(declarations, providers=["openai", "deepinfra"], dialect=Dialect.RESPONSES)
    assert [WEB_SEARCH_TOOL_NAME in decision.claimed for decision in decisions] == expected


@pytest.mark.parametrize("kind", ["web_search", "web_search_preview", "web_search_2025_08_26"])
def test_claimed_search_preserves_responses_domain_restrictions_without_mutating_the_native_tool(kind: str) -> None:
    entry = {"type": kind, "filters": {"allowed_domains": ["EXAMPLE.COM"]}}
    web = extract_web_tools([entry], config=GatewayConfig(), claims=WebClaims(search=True))
    assert web.search_tool_entry is not None
    assert web.search_tool_entry["allowed_domains"] == ["example.com"]
    assert "allowed_domains" not in entry


@pytest.mark.parametrize(
    "options",
    [
        {"external_web_access": False},
        {"external_web_access": "false"},
        {"filters": {"allowed_domains": "bad"}},
        {"filters": {"unsupported": True}},
        {"allowed_domains": ["example.com"], "filters": {"allowed_domains": ["example.org"]}},
    ],
)
def test_claimed_search_refuses_unsupported_restrictions(options: dict[str, Any]) -> None:
    with pytest.raises(WebToolDeclarationError):
        extract_web_tools([{**OPENAI_BARE, **options}], config=GatewayConfig(), claims=WebClaims(search=True))


def test_codex_does_not_treat_an_empty_allowlist_as_permission_to_drop_required_search() -> None:
    choice = {"type": "allowed_tools", "mode": "required", "tools": []}
    search = {**OPENAI_BARE, "external_web_access": False}
    defaults = responses_search_defaults({"originator": "codex_exec"}, [search], choice)
    assert defaults.auto
    assert not defaults.omit_if_claimed
