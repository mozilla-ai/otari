"""The resolver: which provider, key and options a web search or fetch runs with (design G).

Table-driven over both orders, with the libraries' ``fake`` and ``exa`` metadata.
"""

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import pytest

import any_fetch
import any_search
from gateway.core.config import GatewayConfig
from gateway.core.settings.tools import ToolKind
from gateway.exceptions.tools_exceptions import (
    SearchToolMisconfiguredError,
    SearchToolNotFoundError,
    WebSearchCredentialRefusedError,
    WebSearchOptionRefusedError,
)
from gateway.models.tools import (
    ResolvedWebSearchConfig,
    WebFetchCredential,
    WebSearchCredential,
    WebToolCredentialSource,
)
from gateway.services.tools import (
    ResolvedFetch,
    ResolvedSearch,
    resolve_fetch,
    resolve_in_loop_search,
    resolve_search,
    search_resolves,
)
from gateway.services.tools._web_search import _resolve, _tenant_options
from gateway.services.tools._web_search._tenant_options import charged_per_result, tenant_options
from gateway.services.web_retrieval_network import NETWORK_DEADLINE_SECONDS
from gateway.types.tool_charges import ORGANIZATION_KEY_LABEL_PREFIX, InstanceRateKey

_ORG = WebToolCredentialSource.ORG
_EXA = {"provider": "exa", "api_key": "exa-instance-key"}
_FAKE = {"provider": "fake"}
_SEARXNG = {"provider": "searxng", "api_base": "http://searxng:8080"}
# The settings read OTARI_ variables, so a developer's own must not leak in.
pytestmark = pytest.mark.usefixtures("no_otari_env")


@pytest.fixture(autouse=True)
def _warnings_due_again() -> Iterator[None]:
    """The resolver warns once per problem, so each test starts with none warned yet."""
    _resolve._warn_once.cache_clear()
    yield
    _resolve._warn_once.cache_clear()


def _policy(
    *,
    credential: WebSearchCredential | None = None,
    fetch_credential: WebFetchCredential | None = None,
    provider_options: dict[str, Any] | None = None,
) -> ResolvedWebSearchConfig:
    return ResolvedWebSearchConfig(
        enabled=True,
        max_results=None,
        purpose_hint=None,
        allowed_domains=None,
        blocked_domains=None,
        provider_options=provider_options,
        authorized_tools=None,
        credential=credential,
        fetch_credential=fetch_credential,
    )


def _warnings(caplog: pytest.LogCaptureFixture) -> str:
    return "\n".join(record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING)


# --------------------------------------------------------------------------- #
# Search, in order: the direct endpoint's pick, the policy's credential, the
# in-loop default, nothing
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _SearchCase:
    id: str
    config: dict[str, Any]
    expected: dict[str, Any] | None
    policy: ResolvedWebSearchConfig | None = None
    requested: str | None = None
    direct_credential: WebSearchCredential | None = None
    # Only the fields a case is about are compared; the options, when given, in full.
    options: dict[str, Any] | None = None


_SEARCH_CASES = [
    # The in-loop default, design E, rule 6.
    _SearchCase(
        "the named default",
        {"search_tools": {"exa": _EXA, "other": _FAKE}, "web_search_default_tool": "exa"},
        {
            "name": "exa",
            "provider": "exa",
            "api_key": "exa-instance-key",
            "api_base": "https://api.exa.ai",
            "label": "exa:exa",
            "rate_keys": (InstanceRateKey("search", "exa", "exa:exa"),),
            "timeout": 15.0,
        },
    ),
    _SearchCase(
        "the named default over the legacy settings",
        {"search_tools": {"test": _FAKE}, "web_search_default_tool": "test", "web_search_url": "http://searxng:8080"},
        {"name": "test", "provider": "fake", "api_base": "", "label": "fake:test"},
    ),
    _SearchCase(
        "'none' turns in-loop search off", {"search_tools": {"test": _FAKE}, "web_search_default_tool": "none"}, None
    ),
    _SearchCase(
        "a default naming no instance is unset",
        {"search_tools": {"test": _FAKE}, "web_search_default_tool": "gone"},
        {"name": "test"},
    ),
    _SearchCase(
        "the legacy provider pair",
        {
            "search_tools": {"test": _FAKE},
            "web_search_provider": "tavily",
            "web_search_provider_api_key": "tvly-deploy",
        },
        {
            "name": "tavily",
            "provider": "tavily",
            "api_key": "tvly-deploy",
            "api_base": "",
            "label": "otari:web_search",
            "rate_keys": ("otari:web_search",),
            "timeout": 15.0,
        },
        options={"include_raw_content": True},
    ),
    _SearchCase(
        "the legacy URL, with the four engines",
        {"web_search_url": "http://searxng:8080"},
        {
            "name": "searxng",
            "provider": "searxng",
            "api_base": "http://searxng:8080",
            "label": "otari:web_search",
            "rate_keys": ("otari:web_search",),
        },
        options={"engines": "duckduckgo,mojeek,qwant,wikipedia"},
    ),
    _SearchCase(
        "the legacy URL with its engines",
        {"web_search_url": "http://searxng:8080", "web_search_engines": "brave, wikipedia"},
        {"provider": "searxng"},
        options={"engines": "brave,wikipedia"},
    ),
    _SearchCase("the one instance", {"search_tools": {"test": _FAKE}}, {"name": "test"}),
    _SearchCase("the one instance, on SearXNG", {"search_tools": {"local": _SEARXNG}}, {"name": "local"}),
    _SearchCase("several instances and no default", {"search_tools": {"exa": _EXA, "test": _FAKE}}, None),
    _SearchCase("nothing configured", {}, None),
    # The policy's credential wins over the in-loop default.
    _SearchCase(
        "the organization's key",
        {"search_tools": {"test": _FAKE}},
        {
            "name": None,
            "provider": "exa",
            "api_key": "exa-org-key",
            "api_base": "https://api.exa.ai",
            "label": "org:exa",
            "rate_keys": ("otari:web_search",),
            "timeout": 15.0,
        },
        policy=_policy(credential=WebSearchCredential(provider="exa", source=_ORG, api_key="exa-org-key")),
    ),
    _SearchCase(
        "a credential's own endpoint",
        {},
        {"api_base": "https://exa.example"},
        policy=_policy(
            credential=WebSearchCredential(
                provider="exa", source=_ORG, api_key="exa-org-key", api_base="https://exa.example"
            )
        ),
    ),
    _SearchCase(
        "a credential serves with in-loop search off",
        {"search_tools": {"test": _FAKE}, "web_search_default_tool": "none"},
        {"provider": "fake", "label": "org:fake"},
        policy=_policy(credential=WebSearchCredential(provider="fake", source=_ORG)),
    ),
    _SearchCase(
        "an organization's Tavily key, with Tavily's own defaults",
        {"search_tools": {"test": _FAKE}},
        {
            "provider": "tavily",
            "api_key": "tvly-org",
            "api_base": "https://api.tavily.com",
            "label": "org:tavily",
            "rate_keys": ("otari:web_search",),
        },
        policy=_policy(credential=WebSearchCredential(provider="tavily", source=_ORG, api_key="tvly-org")),
        options={},
    ),
    _SearchCase(
        "a SearXNG key on its own endpoint, never the deployment's",
        {"web_search_url": "http://deployment-searxng:8080", "web_search_engines": "brave"},
        {"provider": "searxng", "api_key": "", "api_base": "https://org-searxng.example"},
        policy=_policy(
            credential=WebSearchCredential(provider="searxng", source=_ORG, api_base="https://org-searxng.example")
        ),
        options={},
    ),
    # The direct endpoint's pick, named or not.
    _SearchCase(
        "a named call on its instance's own key",
        {"search_tools": {"exa": _EXA}},
        {
            "name": "exa",
            "provider": "exa",
            "api_key": "exa-instance-key",
            "label": "exa:exa",
            "rate_keys": (InstanceRateKey("search", "exa", "exa:exa"),),
            "timeout": 30.0,
        },
        policy=_policy(credential=WebSearchCredential(provider="fake", source=_ORG)),
        requested="exa",
    ),
    _SearchCase(
        "a named call's own timeout",
        {"search_tools": {"exa": {**_EXA, "timeout": 7}}},
        {"timeout": 7.0},
        requested="exa",
    ),
    _SearchCase(
        "an unnamed call on the organization's key",
        {"search_tools": {"exa": {**_EXA, "timeout": 7, "options": {"type": "fast"}}}},
        {
            "name": "exa",
            "provider": "fake",
            "api_key": "",
            "api_base": "",
            "label": "org:fake",
            "rate_keys": ("otari:web_search",),
            "timeout": 7.0,
        },
        requested="exa",
        direct_credential=WebSearchCredential(provider="fake", source=_ORG, options={"cost": 0.5}),
        options={"cost": 0.5},
    ),
    _SearchCase(
        "an unnamed call on a Tavily key",
        {"search_tools": {"exa": _EXA}},
        {
            "name": "exa",
            "provider": "tavily",
            "api_key": "tvly-org",
            "timeout": 30.0,
            "label": "org:tavily",
            "rate_keys": ("otari:web_search",),
        },
        requested="exa",
        direct_credential=WebSearchCredential(provider="tavily", source=_ORG, api_key="tvly-org"),
    ),
    _SearchCase(
        "a SearXNG instance inherits the deployment's URL and engines",
        {
            "search_tools": {"local": {"provider": "searxng"}},
            "web_search_url": "http://searxng:8080",
            "web_search_engines": "brave",
        },
        {
            "name": "local",
            "provider": "searxng",
            "api_base": "http://searxng:8080",
            "label": "searxng:local",
        },
        requested="local",
        options={"engines": "brave"},
    ),
    _SearchCase(
        "a SearXNG instance's own engines",
        {"search_tools": {"local": {**_SEARXNG, "options": {"engines": "qwant"}}}, "web_search_engines": "brave"},
        {"api_base": "http://searxng:8080"},
        requested="local",
        options={"engines": "qwant"},
    ),
    _SearchCase(
        "a SearXNG instance that sends its searches by POST",
        {"search_tools": {"local": {**_SEARXNG, "options": {"method": "post"}}}},
        {"name": "local", "provider": "searxng"},
        requested="local",
        options={"method": "post"},
    ),
]


@pytest.mark.parametrize("case", _SEARCH_CASES, ids=lambda case: case.id)
def test_the_search_order(case: _SearchCase) -> None:
    resolved = resolve_search(
        GatewayConfig(**case.config),
        case.policy,
        requested=case.requested,
        request_options=None,
        direct_credential=case.direct_credential,
    )

    if case.expected is None:
        assert resolved is None
        return
    assert resolved is not None
    assert {key: getattr(resolved, key) for key in case.expected} == case.expected
    if case.options is not None:
        assert dict(resolved.options) == case.options


def test_an_organization_keys_label_carries_the_prefix_pricing_reads() -> None:
    """Pricing keeps the organization's own overrides for an ``org:<provider>`` call, so the label must say so."""
    policy = _policy(credential=WebSearchCredential(provider="exa", source=_ORG, api_key="exa-org-key"))
    resolved = resolve_search(GatewayConfig(search_tools={"test": _FAKE}), policy, requested=None, request_options=None)

    assert resolved is not None
    assert resolved.label is not None
    assert resolved.label.startswith(ORGANIZATION_KEY_LABEL_PREFIX)


def test_an_instance_is_priced_by_its_own_row_alone_in_the_loop_and_direct() -> None:
    config = GatewayConfig(search_tools={"test": _FAKE})
    in_loop = resolve_search(config, None, requested=None, request_options=None)
    direct = resolve_search(config, None, requested="test", request_options=None)
    fetch = resolve_fetch(GatewayConfig(), None, requested=None, for_search=None)

    assert in_loop is not None
    assert direct is not None
    assert in_loop.rate_keys == direct.rate_keys == (InstanceRateKey("search", "test", "fake:test"),)
    assert fetch.rate_keys == (InstanceRateKey("fetch", "builtin_fetch", "builtin:builtin_fetch"),)


def test_a_name_no_search_instance_has_is_not_found() -> None:
    with pytest.raises(SearchToolNotFoundError):
        resolve_search(GatewayConfig(search_tools={"exa": _EXA}), None, requested="gone", request_options=None)


def test_an_instance_on_a_provider_the_library_does_not_serve_is_misconfigured() -> None:
    """The provider's metadata has no answer to give, so the refusal comes before it is asked."""
    config = GatewayConfig(search_tools={"mine": {"provider": "nonesuch"}})

    with pytest.raises(SearchToolMisconfiguredError) as refused:
        resolve_search(config, None, requested="mine", request_options=None)
    assert refused.value.status_code == 400
    assert refused.value.message == "Search tool 'mine' is not configured correctly."


def test_a_searxng_instance_with_no_address_to_search_is_misconfigured() -> None:
    config = GatewayConfig(search_tools={"local": {"provider": "searxng"}})

    with pytest.raises(SearchToolMisconfiguredError) as refused:
        resolve_search(config, None, requested="local", request_options=None)
    assert refused.value.status_code == 400
    assert refused.value.message == "Search tool 'local' is not configured correctly."


def test_a_key_never_goes_to_an_inherited_plain_http_endpoint() -> None:
    config = GatewayConfig(
        search_tools={"local": {"provider": "searxng", "api_key": "searxng-key"}}, web_search_url="http://plain:8080"
    )

    with pytest.raises(SearchToolMisconfiguredError) as refused:
        resolve_search(config, None, requested="local", request_options=None)
    assert "https" in refused.value.message
    assert "searxng-key" not in refused.value.message


def test_a_base_url_is_passed_without_blanks_or_a_trailing_slash() -> None:
    config = GatewayConfig(search_tools={"local": {"provider": "searxng", "api_base": " http://searxng:8080/ "}})

    resolved = resolve_search(config, None, requested="local", request_options=None)

    assert resolved is not None
    assert resolved.api_base == "http://searxng:8080"


def _named(config: GatewayConfig, name: str) -> ResolvedSearch:
    resolved = resolve_search(config, None, requested=name, request_options=None)
    assert resolved is not None
    return resolved


def test_a_library_instance_takes_its_providers_endpoint_and_its_name_as_its_provider() -> None:
    resolved = _named(GatewayConfig(search_tools={"exa": {"api_key": "k"}}), "exa")
    assert (resolved.provider, resolved.api_base) == ("exa", "https://api.exa.ai")


@pytest.mark.parametrize(
    "entry",
    [
        {"provider": "exa", "api_key": "secret", "api_base": "http://exa.internal"},
        {"provider": "searxng", "api_key": "secret", "api_base": "http://searxng:8080"},
    ],
)
def test_a_key_never_goes_to_an_instances_own_plain_http_endpoint(entry: dict[str, Any]) -> None:
    with pytest.raises(SearchToolMisconfiguredError, match="api_base must use https when api_key is set"):
        _named(GatewayConfig(search_tools={"search": entry}), "search")


def test_a_searxng_instance_needs_no_key() -> None:
    resolved = _named(
        GatewayConfig(search_tools={"local": {"provider": "searxng", "api_base": "http://searxng:8080/"}}), "local"
    )
    assert (resolved.api_key, resolved.api_base) == ("", "http://searxng:8080")


@pytest.mark.parametrize(
    ("entry", "api_base"),
    [
        pytest.param({"provider": "searxng"}, "http://searxng:8080", id="inherits-web-search-url"),
        pytest.param(
            {"provider": "searxng", "api_base": "http://adapter:9000"}, "http://adapter:9000", id="its-own-wins"
        ),
    ],
)
def test_a_searxng_instances_endpoint(entry: dict[str, Any], api_base: str) -> None:
    """Contract C8: the in-loop backend's URL is the default, so one config line is enough."""
    config = GatewayConfig(search_tools={"local": entry}, web_search_url="http://searxng:8080/")
    assert _named(config, "local").api_base == api_base


@pytest.mark.parametrize(
    ("entry", "engines"),
    [
        pytest.param({"provider": "searxng"}, "duckduckgo,mojeek", id="inherits-web-search-engines"),
        pytest.param({"provider": "searxng", "options": {"engines": "wikipedia"}}, "wikipedia", id="its-own-wins"),
    ],
)
def test_a_searxng_instances_engines(entry: dict[str, Any], engines: str) -> None:
    """Contract C8: both doors query the same engines on the same backend."""
    config = GatewayConfig(
        search_tools={"local": entry}, web_search_url="http://searxng:8080", web_search_engines="duckduckgo,mojeek"
    )
    assert _named(config, "local").options["engines"] == engines


def test_the_deployments_engines_never_reach_another_provider() -> None:
    config = GatewayConfig(search_tools={"exa": {"api_key": "k"}}, web_search_engines="duckduckgo,mojeek")
    assert "engines" not in _named(config, "exa").options


def test_a_result_says_whether_a_credential_or_an_instance_serves_it() -> None:
    config = GatewayConfig(search_tools={"fake": _FAKE})
    key = WebSearchCredential(provider="fake", source=_ORG, api_key="org-key")

    on_key = resolve_search(config, None, requested="fake", request_options=None, direct_credential=key)
    on_instance = _named(config, "fake")

    assert on_key is not None and on_key.on_credential
    assert not on_instance.on_credential


@pytest.mark.parametrize(("api_base", "tenant_endpoint"), [(None, False), ("  ", False), ("https://1.1.1.1/v1", True)])
def test_a_result_says_whether_a_credential_names_its_own_endpoint(api_base: str | None, tenant_endpoint: bool) -> None:
    config = GatewayConfig(search_tools={"exa": {"api_key": "k", "api_base": "https://1.1.1.1/exa"}})
    search = WebSearchCredential(provider="exa", source=_ORG, api_key="org-key", api_base=api_base)
    fetch = WebFetchCredential(provider="tabstack", source=_ORG, api_key="org-key", api_base=api_base)

    on_search = resolve_search(config, None, requested="exa", request_options=None, direct_credential=search)
    on_fetch = _resolve._fetch_on_credential(fetch)

    assert on_search is not None and on_search.on_credential and on_search.tenant_endpoint is tenant_endpoint
    assert on_fetch is not None and on_fetch.tenant_endpoint is tenant_endpoint
    assert not _named(config, "exa").tenant_endpoint


def test_a_credential_for_a_provider_this_gateway_cannot_call_is_ignored(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="gateway")
    credential = WebSearchCredential(provider="unheard-of", source=_ORG, api_key="key-of-the-org")

    resolved = resolve_search(
        GatewayConfig(search_tools={"test": _FAKE}),
        _policy(credential=credential),
        requested=None,
        request_options=None,
    )

    assert resolved is not None
    assert resolved.name == "test"
    assert "unheard-of" in _warnings(caplog)
    assert "key-of-the-org" not in _warnings(caplog)


@pytest.mark.parametrize(
    "credential",
    [
        WebSearchCredential(provider="exa", source=_ORG),
        WebSearchCredential(provider="exa", source=_ORG, api_key=""),
        WebSearchCredential(provider="tavily", source=_ORG),
        WebSearchCredential(provider="searxng", source=_ORG),
        WebSearchCredential(provider="searxng", source=_ORG, api_base=" / "),
    ],
    ids=[
        "exa-without-key",
        "exa-with-an-empty-key",
        "tavily-without-key",
        "searxng-without-endpoint",
        "searxng-with-a-blank-endpoint",
    ],
)
def test_a_credential_its_provider_cannot_be_called_with_is_refused(
    credential: WebSearchCredential, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Never handed on: the server's own key or endpoint would serve the tenant, or the key would go elsewhere."""
    monkeypatch.setenv("EXA_API_KEY", "the-servers-own-key")
    config = GatewayConfig(search_tools={"exa": _EXA}, web_search_url="http://searxng:8080")

    with pytest.raises(WebSearchCredentialRefusedError) as refused:
        resolve_search(config, _policy(credential=credential), requested=None, request_options=None)
    with pytest.raises(WebSearchCredentialRefusedError):
        resolve_search(config, None, requested="exa", request_options=None, direct_credential=credential)
    assert credential.provider in refused.value.message


def test_a_resolved_search_never_prints_its_key_endpoint_or_options() -> None:
    config = GatewayConfig(
        search_tools={
            "test": {
                "provider": "fake",
                "api_key": "the-instance-key",
                "api_base": "https://user:pass@search.internal",
                "options": {"error": "secret-option"},
            }
        }
    )
    resolved = resolve_search(config, None, requested=None, request_options=None)

    assert resolved is not None
    for printed in (repr(resolved), str(resolved)):
        assert "the-instance-key" not in printed
        assert "search.internal" not in printed
        assert "secret-option" not in printed


# --------------------------------------------------------------------------- #
# Option layering
# --------------------------------------------------------------------------- #


def _in_loop(
    config: GatewayConfig,
    *,
    credential: WebSearchCredential | None = None,
    workspace: dict[str, Any] | None = None,
    request: dict[str, Any] | None = None,
) -> ResolvedSearch:
    resolved = resolve_search(
        config,
        _policy(credential=credential, provider_options=workspace),
        requested=None,
        request_options=request,
    )
    assert resolved is not None
    return resolved


def test_layers_apply_lowest_first() -> None:
    config = GatewayConfig(
        search_tools={"test": {"provider": "fake", "options": {"cost": 1, "delay": 0.1, "error": "a"}}}
    )

    resolved = _in_loop(config, workspace={"delay": 0.2, "error": "b"}, request={"error": "c"})

    assert dict(resolved.options) == {"cost": 1, "delay": 0.2, "error": "c"}


def test_the_legacy_settings_options_sit_below_every_layer() -> None:
    """Only the legacy pair sends ``include_raw_content``; an organization's Tavily key sends Tavily's own defaults."""
    legacy = GatewayConfig(web_search_provider="tavily", web_search_provider_api_key="tvly")
    credential = WebSearchCredential(provider="tavily", source=_ORG, api_key="k", options={"topic": "news"})

    layered = _in_loop(legacy, workspace={"topic": "finance"}, request={"include_raw_content": False})
    assert dict(layered.options) == {"include_raw_content": False, "topic": "finance"}
    assert dict(_in_loop(GatewayConfig(), credential=credential).options) == {"topic": "news"}


def test_the_count_is_taken_out_of_the_options() -> None:
    config = GatewayConfig(search_tools={"test": _FAKE})

    assert _in_loop(config).max_results is None
    resolved = _in_loop(config, request={"max_results": 100, "time_range": "week"})
    assert (resolved.max_results, resolved.ceiling) == (100, None)
    assert dict(resolved.options) == {"time_range": "week"}


def test_an_instances_own_count_is_the_most_a_later_layer_gets() -> None:
    config = GatewayConfig(search_tools={"test": {"provider": "fake", "options": {"max_results": 3}}})

    resolved = _in_loop(config)
    assert (resolved.max_results, resolved.ceiling) == (3, 3)
    assert _in_loop(config, request={"max_results": 2}).max_results == 2
    assert _in_loop(config, workspace={"max_results": 2}).max_results == 2
    assert _in_loop(config, request={"max_results": 100}).max_results == 3
    assert _in_loop(config, workspace={"max_results": 100}).max_results == 3
    assert _in_loop(config, request={"max_results": None}).max_results == 3
    assert _named(config, "test").ceiling == 3


def test_an_organization_keys_own_count_is_the_most_a_later_layer_gets() -> None:
    credential = WebSearchCredential(provider="fake", source=_ORG, options={"max_results": 4})

    resolved = _in_loop(GatewayConfig(), credential=credential, request={"max_results": 50})
    assert (resolved.max_results, resolved.ceiling) == (4, 4)
    assert _in_loop(GatewayConfig(), credential=credential, request={"max_results": 1}).max_results == 1
    config = GatewayConfig(search_tools={"test": {"provider": "fake", "options": {"max_results": 9}}})
    on_key = resolve_search(config, None, requested="test", request_options=None, direct_credential=credential)
    assert on_key is not None
    assert (on_key.max_results, on_key.ceiling) == (4, 4)


@pytest.mark.parametrize("count", [0, "10", 2.5, True], ids=["zero", "text", "fraction", "boolean"])
def test_a_search_tool_whose_own_count_is_refused_does_not_run(count: Any, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="gateway")
    config = GatewayConfig(search_tools={"test": {"provider": "fake", "options": {"max_results": count}}})

    with pytest.raises(SearchToolMisconfiguredError) as refused:
        resolve_search(config, None, requested="test", request_options={"max_results": 7})
    assert refused.value.message == "Search tool 'test' is not configured correctly."
    assert "Dropping an option" not in _warnings(caplog)
    assert resolve_search(config, _policy(), requested=None, request_options=None) is None


def test_a_workspace_count_the_library_refuses_leaves_the_instances_count(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="gateway")
    config = GatewayConfig(search_tools={"test": {"provider": "fake", "options": {"max_results": 3}}})

    resolved = _in_loop(config, workspace={"max_results": "10"})

    assert resolved.max_results == 3
    assert "'max_results'" in _warnings(caplog)


@pytest.mark.parametrize(
    ("option", "problem"),
    [
        ({"nope": 1}, "is not one the provider knows"),
        ({"max_chars": 1}, "is not one the provider knows"),
        ({"account": "a"}, "is set only by the deployment"),
        ({"time_range": "decade"}, "has a value the provider refuses"),
        ({"max_results": 0}, "has a value the provider refuses"),
        ({"max_results": "5"}, "has a value the provider refuses"),
    ],
    ids=["unknown", "fetchs-shared-parameter", "operator-only", "time-range", "count-zero", "count-text"],
)
def test_a_request_option_the_provider_does_not_take_from_a_request_is_refused(
    option: dict[str, Any], problem: str
) -> None:
    config = GatewayConfig(search_tools={"test": _FAKE})
    (key,) = option

    for requested in (None, "test"):
        with pytest.raises(WebSearchOptionRefusedError) as refused:
            resolve_search(config, None, requested=requested, request_options=option)
        assert refused.value.status_code == 400
        assert refused.value.key == key
        assert f"option '{key}' {problem}" in refused.value.message


def test_a_dropped_option_is_warned_about_once(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="gateway")
    config = GatewayConfig(search_tools={"test": _FAKE})

    for _ in range(3):
        _in_loop(config, workspace={"nope": 1})

    assert _warnings(caplog).count("'nope'") == 1


def test_the_workspace_layer_drops_what_it_may_not_set_with_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="gateway")

    resolved = _in_loop(
        GatewayConfig(search_tools={"test": _FAKE}),
        workspace={"nope": "secret-value", "account": "secret-account", "time_range": "decade", "cost": 2},
    )

    assert dict(resolved.options) == {"cost": 2}
    warnings = _warnings(caplog)
    assert "'nope'" in warnings
    assert "'account'" in warnings
    assert "'time_range'" in warnings
    assert "decade" not in warnings
    assert "workspace" in warnings
    assert "secret-value" not in warnings
    assert "secret-account" not in warnings


def test_a_credentials_options_the_provider_refuses_are_dropped_and_its_operator_only_ones_kept(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="gateway")
    credential = WebSearchCredential(
        provider="fake",
        source=_ORG,
        options={"nope": "secret-value", "max_results": 0, "account": "the-orgs-account"},
    )

    resolved = _in_loop(GatewayConfig(), credential=credential)

    assert dict(resolved.options) == {"account": "the-orgs-account"}
    assert "'nope'" in _warnings(caplog)
    assert "'max_results'" in _warnings(caplog)
    assert "organization's key" in _warnings(caplog)
    assert "secret-value" not in _warnings(caplog)


def test_an_instances_options_that_broke_the_rules_at_load_are_dropped(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="gateway")
    options = {"type": "neural", "typo": "secret-value", "numResults": 3}
    config = GatewayConfig(search_tools={"exa": {**_EXA, "options": options}})

    resolved = _in_loop(config)

    assert dict(resolved.options) == {"numResults": 3}
    assert "'type'" in _warnings(caplog)
    assert "'typo'" in _warnings(caplog)
    assert "search instance 'exa'" in _warnings(caplog)
    assert "secret-value" not in _warnings(caplog)


def test_a_workspace_cannot_choose_searxngs_engines_or_method(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="gateway")

    resolved = _in_loop(
        GatewayConfig(search_tools={"local": {**_SEARXNG, "options": {"engines": "wikinews"}}}),
        workspace={"engines": "google", "method": "post", "language": "de"},
    )

    assert dict(resolved.options) == {"engines": "wikinews", "language": "de"}
    assert "'engines'" in _warnings(caplog)
    assert "'method'" in _warnings(caplog)
    assert "google" not in _warnings(caplog)


def test_an_instance_sets_an_operator_only_option() -> None:
    config = GatewayConfig(search_tools={"test": {"provider": "fake", "options": {"account": "a"}}})

    assert dict(_in_loop(config).options) == {"account": "a"}


@pytest.mark.parametrize("requested", ["fc", None], ids=["direct", "in-loop"])
def test_firecrawl_scraping_is_set_only_by_the_tools_configuration(requested: str | None) -> None:
    configured = {"formats": ["markdown"], "parsers": [{"type": "pdf", "maxPages": 20}]}
    config = GatewayConfig(
        search_tools={"fc": {"provider": "firecrawl", "api_key": "fc-key", "options": {"scrapeOptions": configured}}}
    )

    with pytest.raises(WebSearchOptionRefusedError) as refused:
        resolve_search(config, None, requested=requested, request_options={"scrapeOptions": {"redactPII": True}})
    assert refused.value.key == "scrapeOptions"

    resolved = resolve_search(config, None, requested=requested, request_options=None)
    assert resolved is not None
    assert resolved.options["scrapeOptions"] == configured


def test_firecrawl_pdf_parsers_are_set_only_by_the_tools_configuration() -> None:
    configured = [{"type": "pdf", "maxPages": 20}, "image"]
    config = GatewayConfig(
        fetch_tools={"fc-fetch": {"provider": "firecrawl", "api_key": "fc-key", "options": {"parsers": configured}}}
    )

    with pytest.raises(WebSearchOptionRefusedError) as refused:
        resolve_fetch(
            config,
            None,
            requested="fc-fetch",
            for_search=None,
            request_options={"parsers": [{"type": "pdf"}]},
        )
    assert refused.value.key == "parsers"

    resolved = resolve_fetch(config, None, requested="fc-fetch", for_search=None)
    assert resolved.options["parsers"] == configured


def test_a_deployment_paid_tool_refuses_an_option_that_changes_an_unreported_cost() -> None:
    config = GatewayConfig(search_tools={"you": {"provider": "youdotcom", "api_key": "ydc-key"}})
    extraction = {"extraction_mode": "full_page"}

    with pytest.raises(WebSearchOptionRefusedError) as refused:
        _in_loop(config, request={"extraction": extraction})
    assert refused.value.key == "extraction"
    assert "not allowed on a deployment-paid tool" in refused.value.message
    assert "extraction" not in _in_loop(config, workspace={"extraction": extraction}).options

    credential = WebSearchCredential(provider="youdotcom", source=_ORG, api_key="org-ydc-key")
    resolved = _in_loop(GatewayConfig(), credential=credential, request={"extraction": extraction})
    assert resolved.options["extraction"] == extraction


@pytest.mark.parametrize("kind", ["search", "fetch"])
def test_tenant_allowlists_name_only_options_the_provider_has(kind: ToolKind) -> None:
    providers = (
        any_search.AnySearch.get_supported_providers()
        if kind == "search"
        else any_fetch.AnyFetch.get_supported_providers()
    )
    for provider in providers:
        metadata = _resolve._metadata(kind, provider)
        allowed = tenant_options(kind, provider, reports_cost=metadata.reports_cost)
        if metadata.reports_cost:
            assert allowed is None
        else:
            assert allowed is not None
            assert allowed <= {option.name for option in metadata.options}, provider


@pytest.mark.parametrize("kind", ["search", "fetch"])
def test_an_option_is_left_off_the_tenant_allowlist_only_for_a_charge_the_gateway_names(kind: ToolKind) -> None:
    providers = (any_search.AnySearch if kind == "search" else any_fetch.AnyFetch).get_supported_providers()
    assert set(_tenant_options._CHARGED_PER_RESULT) <= set(any_search.AnySearch.get_supported_providers())
    for provider in providers:
        metadata = _resolve._metadata(kind, provider)
        charged = charged_per_result(provider) if kind == "search" else frozenset()
        allowed = tenant_options(kind, provider, reports_cost=metadata.reports_cost)
        if allowed is None:
            assert not charged, provider
            continue
        names = {option.name for option in metadata.options}
        assert charged <= names - allowed, provider
        assert names - allowed - _resolve.configuration_only_options(metadata) <= charged, provider


def test_a_new_native_option_is_refused_until_it_is_allowlisted(monkeypatch: pytest.MonkeyPatch) -> None:
    metadata = any_search.AnySearch.get_provider_metadata("fake")
    with_new_option = metadata.model_copy(
        update={"options": [*metadata.options, any_search.OptionSpec(name="new_option", type="number")]}
    )
    real = any_search.AnySearch.get_provider_metadata
    monkeypatch.setattr(
        any_search.AnySearch,
        "get_provider_metadata",
        lambda provider: with_new_option if provider == "fake" else real(provider),
    )
    config = GatewayConfig(search_tools={"test": _FAKE})

    with pytest.raises(WebSearchOptionRefusedError) as refused:
        _in_loop(config, request={"new_option": 1})
    assert refused.value.key == "new_option"
    assert "not allowed on a deployment-paid tool" in refused.value.message


def test_a_cost_tier_is_set_only_by_the_tools_configuration_where_the_provider_reports_no_cost(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="gateway")
    config = GatewayConfig(search_tools={"test": {"provider": "fake", "options": {"depth": "basic"}}})

    with pytest.raises(WebSearchOptionRefusedError) as refused:
        _in_loop(config, request={"depth": "advanced"})
    assert refused.value.key == "depth"
    assert "option 'depth' is set only by the deployment" in refused.value.message

    assert dict(_in_loop(config, workspace={"depth": "advanced"}).options) == {"depth": "basic"}
    assert "'depth'" in _warnings(caplog)


def test_an_organization_key_sets_its_own_cost_tier() -> None:
    credential = WebSearchCredential(provider="fake", source=_ORG, options={"depth": "advanced"})

    assert dict(_in_loop(GatewayConfig(), credential=credential).options) == {"depth": "advanced"}
    with pytest.raises(WebSearchOptionRefusedError):
        _in_loop(GatewayConfig(), credential=credential, request={"depth": "basic"})


def test_a_fetch_tools_cost_tier_is_set_only_by_its_configuration() -> None:
    config = GatewayConfig(fetch_tools={"reader": {"provider": "fake", "options": {"depth": "advanced"}}})

    assert dict(resolve_fetch(config, None, requested="reader", for_search=None).options) == {"depth": "advanced"}
    with pytest.raises(WebSearchOptionRefusedError):
        resolve_fetch(config, None, requested="reader", for_search=None, request_options={"depth": "basic"})


def test_a_search_tool_whose_cost_tier_the_provider_refuses_does_not_run(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="gateway")
    config = GatewayConfig(search_tools={"test": {"provider": "fake", "options": {"depth": "Basic"}}})

    with pytest.raises(SearchToolMisconfiguredError) as refused:
        resolve_search(config, None, requested="test", request_options=None)
    assert refused.value.message == "Search tool 'test' is not configured correctly."
    assert "Dropping an option" not in _warnings(caplog)
    # Nor is it the in-loop default, so in-loop search is off.
    assert resolve_search(config, _policy(), requested=None, request_options=None) is None


def test_a_fetch_tool_whose_cost_tier_the_provider_refuses_names_nothing(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="gateway")
    config = GatewayConfig(
        fetch_tools={"reader": {"provider": "fake", "options": {"depth": "deep"}}}, web_fetch_default_tool="reader"
    )

    assert resolve_fetch(config, None, requested=None, for_search=None).name == "builtin_fetch"
    assert "Fetch instance 'reader' is left out: fake does not take the value of its option 'depth'" in _warnings(
        caplog
    )
    assert "deep" not in _warnings(caplog)
    with pytest.raises(SearchToolNotFoundError):
        resolve_fetch(config, None, requested="reader", for_search=None)


def test_a_cost_tier_stays_open_where_the_provider_reports_the_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    reporting = any_search.AnySearch.get_provider_metadata("fake").model_copy(update={"reports_cost": True})
    real = any_search.AnySearch.get_provider_metadata
    monkeypatch.setattr(
        any_search.AnySearch,
        "get_provider_metadata",
        lambda provider: reporting if provider == "fake" else real(provider),
    )

    assert _resolve.configuration_only_options(reporting) == {"account"}
    config = GatewayConfig(search_tools={"test": _FAKE})
    assert dict(_in_loop(config, request={"depth": "advanced"}).options) == {"depth": "advanced"}


def test_the_direct_endpoint_leaves_the_workspace_layer_out() -> None:
    resolved = resolve_search(
        GatewayConfig(search_tools={"test": _FAKE}),
        _policy(provider_options={"cost": 2}),
        requested="test",
        request_options={"delay": 0.1},
    )

    assert resolved is not None
    assert dict(resolved.options) == {"delay": 0.1}


# --------------------------------------------------------------------------- #
# Fetch, in order: a named instance, the search instance's fetch_tool, the
# policy's fetch credential, the fetch default, builtin_fetch
# --------------------------------------------------------------------------- #

_EXA_FETCH = {"provider": "exa", "api_key": "exa-fetch-key"}
_ORG_FETCH = WebFetchCredential(provider="fake", source=_ORG, options={"title": "T"})


@dataclass(frozen=True)
class _FetchCase:
    id: str
    config: dict[str, Any]
    expected: dict[str, Any]
    policy: ResolvedWebSearchConfig | None = None
    requested: str | None = None
    # The search instance whose results are enriched; None for the fetch tool.
    enriching: str | None = None


_FETCH_CASES = [
    _FetchCase(
        "builtin_fetch",
        {},
        {
            "name": "builtin_fetch",
            "provider": "builtin",
            "api_key": "",
            "api_base": "",
            "label": "builtin:builtin_fetch",
            "rate_keys": (InstanceRateKey("fetch", "builtin_fetch", "builtin:builtin_fetch"),),
            # The built-in fetcher's own deadline.
            "timeout": 5.0,
        },
    ),
    _FetchCase(
        "the fetch default",
        {"fetch_tools": {"exa-fetch": _EXA_FETCH}, "web_fetch_default_tool": "exa-fetch"},
        {
            "name": "exa-fetch",
            "provider": "exa",
            "api_key": "exa-fetch-key",
            "api_base": "https://api.exa.ai",
            "label": "exa:exa-fetch",
            "rate_keys": (InstanceRateKey("fetch", "exa-fetch", "exa:exa-fetch"),),
            "timeout": 15.0,
        },
    ),
    _FetchCase(
        "a fetch default naming no instance falls back to builtin_fetch",
        {"web_fetch_default_tool": "gone"},
        {"name": "builtin_fetch"},
    ),
    _FetchCase(
        "the organization's fetch key over the fetch default",
        {"fetch_tools": {"exa-fetch": _EXA_FETCH}, "web_fetch_default_tool": "exa-fetch"},
        {"name": None, "provider": "fake", "label": "org:fake", "rate_keys": ("otari:web_fetch",), "timeout": 15.0},
        policy=_policy(fetch_credential=_ORG_FETCH),
    ),
    _FetchCase(
        "a search instance's fetch_tool over the fetch key, for enrichment",
        {"search_tools": {"test": {**_FAKE, "fetch_tool": "exa-fetch"}}, "fetch_tools": {"exa-fetch": _EXA_FETCH}},
        {"name": "exa-fetch", "label": "exa:exa-fetch"},
        policy=_policy(fetch_credential=_ORG_FETCH),
        enriching="test",
    ),
    _FetchCase(
        "the fetch tool ignores a search instance's fetch_tool",
        {"search_tools": {"test": {**_FAKE, "fetch_tool": "exa-fetch"}}, "fetch_tools": {"exa-fetch": _EXA_FETCH}},
        {"name": "builtin_fetch"},
    ),
    _FetchCase(
        "a fetch_tool naming no instance is unset",
        {"search_tools": {"test": {**_FAKE, "fetch_tool": "gone"}}},
        {"name": None, "label": "org:fake"},
        policy=_policy(fetch_credential=_ORG_FETCH),
        enriching="test",
    ),
    _FetchCase(
        "a named fetch instance on its own key",
        {"fetch_tools": {"exa-fetch": {**_EXA_FETCH, "timeout": 4}}},
        {"name": "exa-fetch", "api_key": "exa-fetch-key", "timeout": 4.0},
        policy=_policy(fetch_credential=_ORG_FETCH),
        requested="exa-fetch",
    ),
    _FetchCase(
        "a fetch key on builtin is ignored",
        {},
        {"name": "builtin_fetch"},
        policy=_policy(fetch_credential=WebFetchCredential(provider="builtin", source=_ORG)),
    ),
]


@pytest.mark.parametrize("case", _FETCH_CASES, ids=lambda case: case.id)
def test_the_fetch_order(case: _FetchCase) -> None:
    config = GatewayConfig(**case.config)
    for_search = None
    if case.enriching is not None:
        for_search = resolve_search(config, None, requested=case.enriching, request_options=None)

    resolved = resolve_fetch(config, case.policy, requested=case.requested, for_search=for_search)

    assert isinstance(resolved, ResolvedFetch)
    assert {key: getattr(resolved, key) for key in case.expected} == case.expected


def test_a_name_no_fetch_instance_has_is_not_found() -> None:
    with pytest.raises(SearchToolNotFoundError):
        resolve_fetch(GatewayConfig(), None, requested="gone", for_search=None)


def test_a_fetch_instance_any_fetch_no_longer_serves_names_nothing(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="gateway")
    config = GatewayConfig(fetch_tools={"gone-fetch": {"provider": "retired"}}, web_fetch_default_tool="gone-fetch")

    assert resolve_fetch(config, None, requested=None, for_search=None).name == "builtin_fetch"
    assert "'gone-fetch'" in _warnings(caplog)
    with pytest.raises(SearchToolNotFoundError):
        resolve_fetch(config, None, requested="gone-fetch", for_search=None)


def test_a_fetch_key_without_the_key_its_provider_needs_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EXA_API_KEY", "the-servers-own-key")
    credential = WebFetchCredential(provider="exa", source=_ORG)

    with pytest.raises(WebSearchCredentialRefusedError):
        resolve_fetch(GatewayConfig(), _policy(fetch_credential=credential), requested=None, for_search=None)


@pytest.mark.parametrize("spelling", ["none", "None", " NONE "])
def test_a_search_instance_whose_fetch_tool_is_none_reads_no_page(
    spelling: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not even through the organization's fetch key, which is then not checked either."""
    monkeypatch.setenv("EXA_API_KEY", "the-servers-own-key")
    unusable = _policy(fetch_credential=WebFetchCredential(provider="exa", source=_ORG))
    config = GatewayConfig(search_tools={"test": {**_FAKE, "fetch_tool": spelling}})

    in_loop = resolve_in_loop_search(config, unusable)

    assert in_loop is not None
    assert (in_loop.search.fetch_tool, in_loop.enrichment) == ("none", None)
    assert search_resolves(config, unusable)


def test_an_organization_search_key_whose_fetch_tool_is_none_reads_no_page() -> None:
    key = WebSearchCredential(provider="fake", source=_ORG, reads_pages=False)
    config = GatewayConfig(search_tools={"test": {**_FAKE, "fetch_tool": "builtin_fetch"}})

    in_loop = resolve_in_loop_search(config, _policy(credential=key, fetch_credential=_ORG_FETCH))

    assert in_loop is not None
    assert (in_loop.search.label, in_loop.enrichment) == ("org:fake", None)


def _with_an_optional_key(monkeypatch: pytest.MonkeyPatch, provider: type[Any]) -> None:
    """Make a provider at a public address of its own take a key without requiring one."""
    monkeypatch.setattr(provider, "METADATA", provider.METADATA.model_copy(update={"requires_api_key": False}))


@pytest.mark.parametrize(("provider", "needs_key"), [("exa", True), ("searxng", False), ("fake", False)])
def test_an_organization_key_brings_an_api_key_or_its_own_server(provider: str, needs_key: bool) -> None:
    assert _resolve.credential_needs_api_key(any_search.AnySearch.get_provider_metadata(provider)) is needs_key


def test_a_provider_with_a_default_address_takes_the_account_whatever_it_requires() -> None:
    """A required address with a default runs on the default, so the key still brings the account."""
    metadata = any_search.AnySearch.get_provider_metadata("brave")
    keyless = metadata.model_copy(update={"requires_api_key": False, "requires_api_base": True})
    assert _resolve.credential_needs_api_key(keyless) is True
    assert _resolve.credential_needs_api_key(keyless.model_copy(update={"default_api_base": ""})) is False


def test_a_key_on_a_public_address_needs_an_api_key_its_provider_does_not_require(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Never run on the deployment's address, under the allowance the provider gives it."""
    _with_an_optional_key(monkeypatch, any_search.AnySearch.get_provider_class("brave"))
    _with_an_optional_key(monkeypatch, any_fetch.AnyFetch.get_provider_class("exa"))
    search = WebSearchCredential(provider="brave", source=_ORG)
    fetch = WebFetchCredential(provider="exa", source=_ORG)

    with pytest.raises(WebSearchCredentialRefusedError, match="carries no API key"):
        resolve_search(GatewayConfig(), _policy(credential=search), requested=None, request_options=None)
    with pytest.raises(WebSearchCredentialRefusedError, match="carries no API key"):
        resolve_fetch(GatewayConfig(), _policy(fetch_credential=fetch), requested=None, for_search=None)


def test_fetch_options_layer_the_instances_and_take_out_the_count(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="gateway")
    options = {"title": "T", "max_chars": 500, "max_results": 3, "account": "a"}
    config = GatewayConfig(fetch_tools={"test-fetch": {"provider": "fake", "options": options}})

    resolved = resolve_fetch(config, None, requested="test-fetch", for_search=None)

    assert resolved.max_chars == 500
    assert dict(resolved.options) == {"title": "T", "account": "a"}
    assert "'max_results'" in _warnings(caplog)


def test_a_direct_fetch_takes_the_request_layer_checked() -> None:
    config = GatewayConfig(fetch_tools={"test-fetch": {"provider": "fake", "options": {"title": "T"}}})

    resolved = resolve_fetch(config, None, requested="test-fetch", for_search=None, request_options={"title": "R"})

    assert dict(resolved.options) == {"title": "R"}
    for refused in ({"nope": 1}, {"account": "ours"}):
        with pytest.raises(WebSearchOptionRefusedError):
            resolve_fetch(config, None, requested="test-fetch", for_search=None, request_options=refused)


def test_a_direct_fetch_on_a_credential_keeps_the_instances_name_and_timeout() -> None:
    config = GatewayConfig(fetch_tools={"test-fetch": {"provider": "fake", "timeout": 4}})
    credential = WebFetchCredential(provider="exa", source=_ORG, api_key="org-fetch-key")

    resolved = resolve_fetch(config, None, requested="test-fetch", for_search=None, direct_credential=credential)

    assert (resolved.name, resolved.provider, resolved.api_key, resolved.timeout) == (
        "test-fetch",
        "exa",
        "org-fetch-key",
        4.0,
    )
    assert (resolved.label, resolved.rate_keys, resolved.on_credential) == ("org:exa", ("otari:web_fetch",), True)


def test_a_direct_fetch_on_an_instance_without_a_timeout_gets_the_direct_one() -> None:
    config = GatewayConfig(fetch_tools={"test-fetch": {"provider": "fake"}})

    assert resolve_fetch(config, None, requested="test-fetch", for_search=None).timeout == 30.0
    assert resolve_fetch(config, None, requested="builtin_fetch", for_search=None).timeout == NETWORK_DEADLINE_SECONDS


def test_fetch_takes_no_workspace_layer() -> None:
    policy = _policy(provider_options={"title": "from the workspace"}, fetch_credential=_ORG_FETCH)

    resolved = resolve_fetch(GatewayConfig(), policy, requested=None, for_search=None)

    assert dict(resolved.options) == {"title": "T"}
