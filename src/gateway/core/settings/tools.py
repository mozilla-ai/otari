"""The legacy in-loop settings describe one more search backend, the synthesized instance, which
serves the in-loop tool only and is in neither map.
"""

import copy
import ipaddress
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, PrivateAttr, field_validator

import any_fetch
import any_search
from gateway.core.env import otari_env
from gateway.core.settings_view import OMITTED, SECRET, SettingsGroup, Shown
from gateway.log_config import logger

WEB_SEARCH_PROVIDERS = ("tavily", "brave")
# Search tools of these providers inherit the legacy SearXNG settings: web_search_url with no
# api_base, web_search_engines with no engines.
SEARCH_PROVIDERS_REQUIRING_API_BASE = ("searxng",)

PrivateHostEntry = tuple[str, int | None]


def canonical_host(host: str) -> str:
    host = host.strip().rstrip(".").lower()
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        return host


def parse_mcp_private_hosts(value: str | None) -> frozenset[PrivateHostEntry]:
    """Wildcards, CIDR ranges and URLs are refused rather than read as something narrower, since the
    setting offers no range.
    """
    entries: set[PrivateHostEntry] = set()
    for raw in (value or "").split(","):
        entry = raw.strip()
        if not entry:
            continue
        if any(marker in entry for marker in ("*", "/", "@", " ")) or entry.startswith("."):
            raise ValueError(f"mcp_private_hosts entry {entry!r} is not an exact host: no wildcards, ranges or URLs")
        host, port = _split_host_and_port(entry)
        if not host:
            raise ValueError(f"mcp_private_hosts entry {entry!r} names no host")
        entries.add((canonical_host(host), port))
    return frozenset(entries)


def _split_host_and_port(entry: str) -> tuple[str, int | None]:
    if entry.startswith("["):
        host, _, rest = entry[1:].partition("]")
        if rest and not rest.startswith(":"):
            raise ValueError(f"mcp_private_hosts entry {entry!r} is not an exact host")
        return host, _port(entry, rest[1:]) if rest else None
    if entry.count(":") > 1:
        # An IPv6 literal with no port; one with a port has to be bracketed.
        return entry, None
    host, colon, port = entry.partition(":")
    return host, _port(entry, port) if colon else None


def _port(entry: str, port: str) -> int:
    if not port.isdigit() or not 1 <= int(port) <= 65535:
        raise ValueError(f"mcp_private_hosts entry {entry!r} has a port that is not a number from 1 to 65535")
    return int(port)


BUILTIN_FETCH = "builtin_fetch"
BUILTIN_FETCH_PROVIDER = "builtin"
# YAML reads ``None`` as a string, so ``none`` in any case turns the in-loop search off.
NO_SEARCH_DEFAULT = "none"
NO_FETCH_TOOL = "none"
ALL_SEARCH_TOOLS = "*"
MAX_LIST_SEARCH_TOOLS = 1_000
# Each already means something to a default setting, a ``fetch_tool`` or an access list.
RESERVED_INSTANCE_NAMES = frozenset({BUILTIN_FETCH, NO_SEARCH_DEFAULT, ALL_SEARCH_TOOLS})

DEFAULT_WEB_SEARCH_MAX_CALLS = 10
DEFAULT_SEARXNG_ENGINES = ("duckduckgo", "mojeek", "qwant", "wikipedia")
LEGACY_SETTINGS_OPTIONS: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {
        "tavily": MappingProxyType({"include_raw_content": True}),
    }
)
_NO_OPTIONS: Mapping[str, Any] = MappingProxyType({})

ToolKind = Literal["search", "fetch"]


def supported_search_providers() -> tuple[str, ...]:
    return tuple(any_search.AnySearch.get_supported_providers())


def supported_fetch_providers() -> tuple[str, ...]:
    return tuple(
        provider for provider in any_fetch.AnyFetch.get_supported_providers() if provider != BUILTIN_FETCH_PROVIDER
    )


def is_test_tier(kind: ToolKind, provider: str) -> bool:
    if kind == "fetch":
        return any_fetch.AnyFetch.get_provider_metadata(provider).tier == "test"
    return any_search.AnySearch.get_provider_metadata(provider).tier == "test"


def _requires_api_key(kind: ToolKind, provider: str) -> bool:
    if kind == "fetch":
        return any_fetch.AnyFetch.get_provider_metadata(provider).requires_api_key
    return any_search.AnySearch.get_provider_metadata(provider).requires_api_key


def _option_enums(kind: ToolKind, provider: str) -> dict[str, list[str] | None] | None:
    if kind == "fetch":
        if provider not in any_fetch.AnyFetch.get_supported_providers():
            return None
        return {spec.name: spec.enum for spec in any_fetch.AnyFetch.get_provider_metadata(provider).options}
    if provider not in any_search.AnySearch.get_supported_providers():
        return None
    return {spec.name: spec.enum for spec in any_search.AnySearch.get_provider_metadata(provider).options}


def shared_parameters(kind: ToolKind) -> tuple[str, ...]:
    return any_search.SHARED_PARAMETERS if kind == "search" else any_fetch.SHARED_PARAMETERS


def _shared_parameter_problems(kind: ToolKind, options: Mapping[str, Any]) -> dict[str, str]:
    if kind == "search":
        return any_search.shared_parameter_problems(options)
    return any_fetch.shared_parameter_problems(options)


def option_problems(kind: ToolKind, provider: str, options: Mapping[str, Any]) -> dict[str, str]:
    """Only names and fixed value lists are checked, not types, since some providers take more than
    the schema's type says.
    """
    enums = _option_enums(kind, provider)
    if enums is None:
        return {}
    shared = shared_parameters(kind)
    refused_shared = _shared_parameter_problems(kind, options)
    problems: dict[str, str] = {}
    for key, value in options.items():
        if key in shared:
            if key in refused_shared:
                problems[key] = f"option '{key}' has a value the provider refuses"
            continue
        if key not in enums:
            problems[key] = f"option '{key}' is not one the provider knows"
        elif (allowed := enums[key]) is not None and value not in allowed:
            problems[key] = f"option '{key}' has a value the provider refuses"
    return problems


def instance_name_problems(name: str) -> list[str]:
    """``<provider>:<instance>`` is a pricing key so a name has no colon; it is a path segment of
    /api/v1/search/{tool} so no slash.
    """
    problems: list[str] = []
    if ":" in name:
        problems.append("its name contains ':'")
    if name.lower() in RESERVED_INSTANCE_NAMES:
        problems.append(f"its name is reserved ({', '.join(sorted(RESERVED_INSTANCE_NAMES))})")
    return problems


def _validate_transport(section: str, name: str, api_base: Any, api_key: Any) -> None:
    if not api_key or not str(api_base or "").strip():
        return
    try:
        scheme = urlsplit(str(api_base).strip()).scheme.lower()
    except ValueError:
        scheme = ""
    if scheme != "https":
        msg = f"{section}.{name}.api_base must use https when api_key is set."
        raise ValueError(msg)


def validate_search_tool_transport(name: str, api_base: Any, api_key: Any) -> None:
    _validate_transport("search_tools", name, api_base, api_key)


def _validate_tool_entry(kind: ToolKind, name: str, entry: Any) -> str:
    section = "search_tools" if kind == "search" else "fetch_tools"
    if not name:
        msg = f"{kind} tool name must not be empty."
        raise ValueError(msg)
    if "/" in name:
        msg = f"{kind} tool name '{name}' must not contain '/' (it is used as a URL path segment)."
        raise ValueError(msg)
    if not isinstance(entry, dict):
        msg = f"{section}.{name} must be a mapping."
        raise ValueError(msg)
    provider = str(entry.get("provider") or name)
    supported = supported_search_providers() if kind == "search" else supported_fetch_providers()
    if provider not in supported:
        listed = sorted(candidate for candidate in supported if not is_test_tier(kind, candidate))
        msg = (
            f"{section}.{name}.provider '{provider}' is not a supported {kind} provider (one of: {', '.join(listed)})."
        )
        raise ValueError(msg)
    if _requires_api_key(kind, provider) and not entry.get("api_key"):
        msg = f"{section}.{name}.api_key is required for provider '{provider}'."
        raise ValueError(msg)
    _validate_transport(section, name, entry.get("api_base"), entry.get("api_key"))
    timeout = entry.get("timeout")
    if timeout is not None:
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            msg = f"{section}.{name}.timeout must be a number of seconds."
            raise ValueError(msg)
        # A zero timeout is silently swapped for the default at resolution and a negative one fails
        # in httpx at request time.
        if timeout <= 0:
            msg = f"{section}.{name}.timeout must be greater than 0 seconds, got {timeout}."
            raise ValueError(msg)
    options = entry.get("options")
    if options is not None and not isinstance(options, dict):
        msg = f"{section}.{name}.options must be a mapping."
        raise ValueError(msg)
    price = entry.get("price_per_call")
    if price is not None and (
        isinstance(price, bool) or not isinstance(price, (int, float)) or not math.isfinite(price) or price < 0
    ):
        msg = f"{section}.{name}.price_per_call must be a finite, non-negative number of USD."
        raise ValueError(msg)
    return provider


def validate_search_tool_entry(name: str, entry: Any) -> None:
    """An empty name, a name with ``/`` or a non-mapping entry raises; a missing backend URL and the
    other name and option rules only warn at startup.
    """
    _validate_tool_entry("search", name, entry)
    fetch_tool = entry.get("fetch_tool")
    if fetch_tool is not None and not (isinstance(fetch_tool, str) and fetch_tool.strip()):
        msg = f"search_tools.{name}.fetch_tool must name a fetch instance, or be {NO_FETCH_TOOL}."
        raise ValueError(msg)


def validate_fetch_tool_entry(name: str, entry: Any) -> None:
    """The map is new, so unlike a search entry's, the name rules are enforced here."""
    _validate_tool_entry("fetch", name, entry)
    if problems := instance_name_problems(name):
        msg = f"fetch_tools.{name} is refused: {'; '.join(problems)}."
        raise ValueError(msg)


@dataclass(frozen=True)
class ToolInstance:
    """``options`` is a read-only copy left out of the hash; ``dropped_options`` load with a warning
    and the resolver leaves them out of a call.
    """

    name: str
    kind: ToolKind
    provider: str
    library_backed: bool
    api_key: str | None = field(default=None, repr=False)
    api_base: str | None = field(default=None, repr=False)
    timeout: float | None = None
    options: Mapping[str, Any] = field(default=_NO_OPTIONS, repr=False, hash=False)
    dropped_options: frozenset[str] = frozenset()
    fetch_tool: str | None = None


BUILTIN_FETCH_INSTANCE = ToolInstance(
    name=BUILTIN_FETCH, kind="fetch", provider=BUILTIN_FETCH_PROVIDER, library_backed=True
)


@dataclass(frozen=True)
class SynthesizedSearchInstance:
    """Its name is its provider's, so a search instance of that name can later replace it unnoticed."""

    provider: str
    api_key: str | None = field(default=None, repr=False)
    api_base: str | None = field(default=None, repr=False)
    engines: tuple[str, ...] = ()
    options: Mapping[str, Any] = field(default=_NO_OPTIONS, hash=False)

    @property
    def name(self) -> str:
        return self.provider


class ToolSettings(BaseModel):
    """The tools domain's settings, mixed into ``GatewayConfig``. So far only the web tools' have moved here.

    For web search and fetch: the named instances, the legacy in-loop settings,
    the defaults and the call limit.
    """

    search_tools: Annotated[dict[str, dict[str, Any]], OMITTED] = Field(
        default_factory=dict,
        description=(
            "Named search instances, for both POST /api/v1/search (by name, in 'search_tool_name' or "
            "the /api/v1/search/{tool} path) and the in-loop otari_web_search tool (see "
            "web_search_default_tool). Each entry may declare a 'provider' (defaults to the name; "
            "GET /api/v1/search-tools/providers lists them), an 'api_key' where the provider needs "
            "one, an 'api_base' (a searxng entry without one inherits web_search_url), a 'timeout' "
            "in seconds, an 'options' mapping of provider-native defaults, a 'fetch_tool' naming "
            "the fetch instance that enriches its results ('none' reads no page), and a "
            "'price_per_call' in USD, the rate a search with no reported cost is billed at."
        ),
    )
    fetch_tools: Annotated[dict[str, dict[str, Any]], OMITTED] = Field(
        default_factory=dict,
        description=(
            "Named fetch instances, for the otari_web_fetch tool and for enriching search results. "
            "Each entry may declare a 'provider' (defaults to the name), an 'api_key' where the "
            "provider needs one, an 'api_base', a 'timeout' in seconds, an 'options' mapping and a "
            "'price_per_call' in USD. 'builtin_fetch', the built-in fetcher, always exists and cannot be "
            "declared. A name is unique across search_tools and fetch_tools."
        ),
    )
    web_fetch_enabled: Annotated[bool, Shown(SettingsGroup.TOOLS)] = Field(
        default=False,
        description=(
            "Whether Otari fetches pages: the managed otari_web_fetch tool and POST /api/v1/fetch. Off by "
            "default because enabling it permits outbound requests to public web destinations, model-directed "
            "ones included."
        ),
    )
    web_search_url: Annotated[str | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        description=(
            "Deprecated, and removed by a coming breaking release: use a search tool with provider "
            "searxng and its own api_base. The SearXNG instance otari_web_search searches when no "
            "search tool is its default and no web_search_provider with its key is set, and the api_base of a searxng "
            "search tool that sets none. "
            "docker-compose sets it to the bundled SearXNG container unless OTARI_WEB_SEARCH_URL is "
            "set, even to an empty value."
        ),
    )
    web_search_provider: Annotated[str | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        description=(
            "Deprecated, and removed by a coming breaking release: use a search tool with provider tavily or "
            "brave and its own api_key, named in web_search_default_tool. The licensed search API "
            "('tavily' or 'brave') otari_web_search calls, with web_search_provider_api_key, when no search "
            "tool is its default. When both are set, web_search_url is not needed."
        ),
    )
    web_search_provider_api_key: Annotated[str | None, SECRET] = Field(
        default=None,
        description="Deprecated with web_search_provider: the key it searches with.",
    )
    web_search_purpose_hint: Annotated[str | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        description=(
            "Default purpose hint for the web-search backend when an otari_web_search tool entry "
            "does not supply its own."
        ),
    )
    web_search_engines: Annotated[str | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        description=(
            "Deprecated, and removed with web_search_url: use a searxng search tool's engines option. "
            "Comma-separated SearXNG engines for web_search_url, and for a searxng search tool that "
            "sets no engines option. When unset, web_search_url searches duckduckgo, mojeek, qwant "
            "and wikipedia."
        ),
    )
    web_search_max_results: Annotated[int | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        ge=1,
        description=(
            "Default cap on the number of hits returned by the web-search backend (a per-tool "
            "max_results still overrides it)."
        ),
    )
    web_search_extract: Annotated[bool | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        description=(
            "Whether the web-search backend extracts page content in-process (True) or returns "
            "snippet-only results (False). When unset, the backend default (extraction on) applies."
        ),
    )
    web_search_intercept: Annotated[bool | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        description=(
            "Whether a provider-named web-search declaration (bare 'web_search', Anthropic-native "
            "'web_search_<date>') is run against the gateway's own backend instead of being forwarded "
            "to the provider. Off when unset: the explicit otari_web_search type is always run by the "
            "gateway, and every other keyword reaches the provider untouched. Requires a search backend."
        ),
    )
    web_search_workspace_default: Annotated[bool, Shown(SettingsGroup.TOOLS)] = Field(
        default=True,
        description=(
            "Whether a workspace with no web-access policy of its own may use otari_web_search, "
            "otari_web_fetch and POST /api/v1/search. False makes web access something a workspace "
            "admin turns on."
        ),
    )
    mcp_private_hosts: Annotated[str | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        description=(
            "Exact hosts an MCP server URL may name although they resolve to a loopback or private address, "
            "comma-separated, each a name or an IP literal with an optional :port (an IPv6 literal in brackets "
            "when a port follows). No wildcards or ranges. Every tenant who can name an MCP server can reach a "
            "listed host, so this is for a single-tenant or trusted deployment. Link-local and metadata "
            "addresses are refused even for a listed host. Empty by default. Not settable at runtime."
        ),
    )
    web_search_allow_private_hosts: Annotated[bool, Shown(SettingsGroup.TOOLS)] = Field(
        default=False,
        description=(
            "SSRF gate: allow the web-search backend to fetch private/loopback/reserved hosts. "
            "Off by default. Only enable for unusual setups such as a private search index."
        ),
    )
    web_retrieval_trust_env_proxy: Annotated[bool, Shown(SettingsGroup.TOOLS)] = Field(
        default=False,
        description=(
            "Trust HTTP_PROXY, HTTPS_PROXY, and ALL_PROXY for web retrieval. The proxy must enforce "
            "address safety when resolving and connecting to destinations. Local URL, domain, and "
            "address checks remain enabled; direct requests, including NO_PROXY matches, remain IP-pinned. "
            "Off by default. Only enable for an operator-controlled SSRF-filtering proxy."
        ),
    )
    web_search_default_tool: Annotated[str | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        description=(
            "The search instance the in-loop otari_web_search tool uses when no organization key "
            "applies, and the one an unnamed POST /api/v1/search call uses. One whose provider "
            "any-search serves, or 'none' to turn off the deployment's own in-loop search, which an "
            "organization key still serves. When unset: the instance the "
            "legacy web_search_provider or web_search_url settings describe, else the only search "
            "instance, if there is exactly one and any-search serves its provider."
        ),
    )
    web_fetch_default_tool: Annotated[str | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        description=(
            "The fetch instance for the otari_web_fetch tool and for enriching search results, "
            "unless a search instance names its own fetch_tool. When unset: builtin_fetch, the "
            "built-in fetcher."
        ),
    )
    web_search_max_calls: Annotated[int | None, Shown(SettingsGroup.TOOLS)] = Field(
        default=None,
        ge=1,
        description=(
            "How many search and fetch tool calls one request may make, together. Once reached, "
            "later rounds no longer offer either tool, and a call past it gets a tool error the "
            "model can recover from. When unset: 10."
        ),
    )
    file_search_call_timeout: Annotated[float, Shown(SettingsGroup.TOOLS)] = Field(
        default=60.0,
        gt=0,
        le=600,
        description=(
            "How many seconds one file search tool call may take over all the vector stores it "
            "searches. When it runs out, the model gets what the stores already searched found."
        ),
    )
    file_search_max_calls: Annotated[int, Shown(SettingsGroup.TOOLS)] = Field(
        default=10,
        ge=1,
        description=(
            "How many file search tool calls one request may make, counted apart from "
            "web_search_max_calls. Once reached, later rounds no longer offer the tool, and a call "
            "past it gets a tool error the model can recover from."
        ),
    )

    _search_tool_baseline: dict[str, dict[str, Any]] | None = PrivateAttr(default=None)
    _fetch_tool_baseline: dict[str, dict[str, Any]] | None = PrivateAttr(default=None)

    def web_search_provider_configured(self) -> bool:
        """Both halves are needed: a provider with no key cannot authenticate and a key with no
        provider names nothing to send it to.
        """
        return bool(self.web_search_provider) and bool(self.web_search_provider_api_key)

    def search_tool_providers(self) -> set[str]:
        return {str(entry.get("provider") or name) for name, entry in self.search_tools.items()}

    def legacy_search_tool_keys(self) -> set[str]:
        """Matched whole, never by prefix: a search provider can share its name with a model
        provider, as DeepSeek does.
        """
        return {
            f"{entry.get('provider') or name}:{name}"
            for name, entry in self.search_tools.items()
            if not instance_name_problems(name)
        }

    def legacy_fetch_tool_keys(self) -> set[str]:
        return {f"{instance.provider}:{name}" for name, instance in effective_fetch_instances(self).items()}

    def search_tools_without_backend_url(self) -> list[str]:
        """Not raised at load because ``web_search_url`` can come from a dashboard override applied
        after load; the resolver refuses per request instead.
        """
        if self.web_search_url:
            return []
        return [
            name
            for name, entry in self.search_tools.items()
            if isinstance(entry, dict) and inherits_web_search_url(name, entry)
        ]

    def warn_about_half_configured_web_search(self) -> None:
        """A provider named without a key falls through to ``web_search_url``; with no usable backend
        left, every otari_web_search answers a silent not-configured 400.
        """
        if bool(self.web_search_provider) == bool(self.web_search_provider_api_key):
            return
        missing, present = (
            ("web_search_provider_api_key", f"web_search_provider is {self.web_search_provider!r}")
            if self.web_search_provider
            else ("web_search_provider", "web_search_provider_api_key is set")
        )
        logger.warning(
            "Web search through a licensed provider is configured but will not run: %s, and %s is not set. "
            "Set both, or neither and add a search tool under search_tools instead.",
            present,
            missing,
        )

    def validate_search_tools(self) -> None:
        for name, entry in self.search_tools.items():
            validate_search_tool_entry(name, entry)
            if isinstance(entry, dict) and inherits_web_search_url(name, entry):
                validate_search_tool_transport(name, self.web_search_url, entry.get("api_key"))

    def validate_fetch_tools(self) -> None:
        """Run before stored search tools are overlaid, so a fetch entry named like a configured
        search entry stops startup here.
        """
        for name, entry in self.fetch_tools.items():
            validate_fetch_tool_entry(name, entry)
            if name in self.search_tools:
                msg = (
                    f"fetch_tools.{name} is refused: search_tools has an instance of the same name, and "
                    "names are unique across the two maps."
                )
                raise ValueError(msg)

    @field_validator("web_search_workspace_default", mode="before")
    @classmethod
    def _null_web_search_workspace_default_is_on(cls, value: object) -> object:
        # An earlier release accepted null here, so a config still carrying it keeps the default.
        return True if value is None else value

    @field_validator("mcp_private_hosts", mode="before")
    @classmethod
    def _validate_mcp_private_hosts(cls, value: object) -> object:
        # A config file may write a list; the environment writes the comma-separated form it becomes.
        if isinstance(value, list | tuple):
            value = ",".join(str(item) for item in value)
        if isinstance(value, str):
            parse_mcp_private_hosts(value)
        return value

    @field_validator("web_search_provider")
    @classmethod
    def _validate_web_search_provider(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip().lower()
        if not normalized:
            return None
        if normalized not in WEB_SEARCH_PROVIDERS:
            msg = f"web_search_provider must be one of {sorted(WEB_SEARCH_PROVIDERS)}, got '{value}'"
            raise ValueError(msg)
        return normalized


def inherits_web_search_url(name: str, entry: Mapping[str, Any]) -> bool:
    return (
        str(entry.get("provider") or name) in SEARCH_PROVIDERS_REQUIRING_API_BASE
        and not str(entry.get("api_base") or "").strip()
    )


def inherits_web_search_engines(provider: str, options: Mapping[str, Any]) -> bool:
    return provider in SEARCH_PROVIDERS_REQUIRING_API_BASE and "engines" not in options


def default_api_base(settings: ToolSettings, provider: str) -> str | None:
    """Public because the dashboard's add-a-search-tool form shows the same value as the placeholder
    for an omitted api_base.
    """
    if provider in SEARCH_PROVIDERS_REQUIRING_API_BASE:
        return (settings.web_search_url or "").strip() or None
    if provider not in any_search.AnySearch.get_supported_providers():
        return None
    return any_search.AnySearch.get_provider_metadata(provider).default_api_base


def _instance(kind: ToolKind, name: str, entry: Mapping[str, Any], *, library_backed: bool) -> ToolInstance:
    provider = str(entry.get("provider") or name)
    options = entry.get("options")
    options = options if isinstance(options, dict) else {}
    timeout = entry.get("timeout")
    fetch_tool = entry.get("fetch_tool") if kind == "search" else None
    return ToolInstance(
        name=name,
        kind=kind,
        provider=provider,
        library_backed=library_backed,
        api_key=entry.get("api_key") or None,
        api_base=str(entry.get("api_base") or "").strip() or None,
        timeout=float(timeout) if isinstance(timeout, (int, float)) and not isinstance(timeout, bool) else None,
        options=MappingProxyType(copy.deepcopy(options)),
        dropped_options=frozenset(option_problems(kind, provider, options)),
        fetch_tool=(normalized_fetch_tool(fetch_tool) or None) if isinstance(fetch_tool, str) else None,
    )


def normalized_fetch_tool(value: str) -> str:
    stripped = value.strip()
    return NO_FETCH_TOOL if stripped.lower() == NO_FETCH_TOOL else stripped


def effective_search_instances(settings: ToolSettings) -> dict[str, ToolInstance]:
    """``search_tools`` already holds the stored rows overlaid on the config file's entries, a
    stored row winning.
    """
    served = set(any_search.AnySearch.get_supported_providers())
    return {
        name: _instance("search", name, entry, library_backed=str(entry.get("provider") or name) in served)
        for name, entry in settings.search_tools.items()
        if isinstance(entry, dict)
    }


def effective_fetch_instances(settings: ToolSettings) -> dict[str, ToolInstance]:
    instances = {BUILTIN_FETCH: BUILTIN_FETCH_INSTANCE}
    for name, entry in settings.fetch_tools.items():
        if isinstance(entry, dict) and name not in settings.search_tools and not instance_name_problems(name):
            instances[name] = _instance("fetch", name, entry, library_backed=True)
    return instances


def instance_from_entry(kind: ToolKind, name: str, entry: Mapping[str, Any]) -> ToolInstance:
    provider = str(entry.get("provider") or name)
    library_backed = kind == "fetch" or provider in any_search.AnySearch.get_supported_providers()
    return _instance(kind, name, entry, library_backed=library_backed)


def _runtime_or_env(settings: ToolSettings, key: str) -> Any:
    """Clearing a runtime value sets the field to None, and the value the config file set lives on
    in the environment, where load bridged it.
    """
    value = getattr(settings, key)
    if value is None:
        value = otari_env(key.upper())
    if isinstance(value, str):
        value = value.strip() or None
    return value


def configured_search_default(settings: ToolSettings) -> str | None:
    value = _runtime_or_env(settings, "web_search_default_tool")
    if value is None:
        return None
    return NO_SEARCH_DEFAULT if str(value).lower() == NO_SEARCH_DEFAULT else str(value)


def configured_fetch_default(settings: ToolSettings) -> str:
    value = _runtime_or_env(settings, "web_fetch_default_tool")
    return str(value) if value is not None else BUILTIN_FETCH


def enrichment_enabled(settings: ToolSettings) -> bool:
    value = _runtime_or_env(settings, "web_search_extract")
    if isinstance(value, bool):
        return value
    return value is None or str(value).lower() not in {"0", "false", "no", "off"}


def effective_web_search_max_calls(settings: ToolSettings) -> int:
    value = _runtime_or_env(settings, "web_search_max_calls")
    try:
        calls = int(value) if value is not None else DEFAULT_WEB_SEARCH_MAX_CALLS
    except ValueError:
        return DEFAULT_WEB_SEARCH_MAX_CALLS
    return calls if calls >= 1 else DEFAULT_WEB_SEARCH_MAX_CALLS


def synthesized_search_instance(settings: ToolSettings) -> SynthesizedSearchInstance | None:
    # The second test only narrows the type: a configured pair has a provider.
    if settings.web_search_provider_configured() and settings.web_search_provider:
        provider = settings.web_search_provider
        return SynthesizedSearchInstance(
            provider=provider,
            # A key read from a file can end in a newline, which no HTTP header takes.
            api_key=(settings.web_search_provider_api_key or "").strip() or None,
            options=LEGACY_SETTINGS_OPTIONS.get(provider, _NO_OPTIONS),
        )
    url = (settings.web_search_url or otari_env("WEB_SEARCH_URL") or "").strip()
    if not url:
        return None
    engines_setting = settings.web_search_engines or otari_env("WEB_SEARCH_ENGINES") or ""
    engines = tuple(engine.strip() for engine in engines_setting.split(",") if engine.strip())
    return SynthesizedSearchInstance(
        provider="searxng",
        api_base=url,
        engines=engines or DEFAULT_SEARXNG_ENGINES,
    )


def _warn_about_entry(section: str, name: str, problems: list[str]) -> None:
    if problems:
        logger.warning(
            "%s.%s breaks the instance rules and loads anyway: %s. Fix it before a later release refuses it.",
            section,
            name,
            "; ".join(problems),
        )


def warn_about_instances(settings: ToolSettings, search_names: Iterable[str], fetch_names: Iterable[str]) -> None:
    """Names and problems only, never a key, an option's value or a URL."""
    search = effective_search_instances(settings)
    fetch = effective_fetch_instances(settings)
    for name in search_names:
        if (instance := search.get(name)) is None:
            continue
        problems = instance_name_problems(name)
        problems += list(option_problems("search", instance.provider, instance.options).values())
        _warn_about_entry("search_tools", name, problems)
    for name in fetch_names:
        if name not in settings.fetch_tools:
            continue
        if name in fetch:
            instance = fetch[name]
            problems = list(option_problems("fetch", instance.provider, instance.options).values())
            _warn_about_entry("fetch_tools", name, problems)
        elif name in search:
            logger.error(
                "fetch_tools.%s is left out: a search instance has the same name, and names are unique "
                "across search and fetch instances. Rename one of them.",
                name,
            )
        elif problems := instance_name_problems(name):
            # Only a stored row gets here: a configured one stopped startup.
            logger.error(
                "fetch_tools.%s is left out: %s. Delete it and create it under another name.",
                name,
                "; ".join(problems),
            )


def dangling_reference_warnings(settings: ToolSettings) -> dict[str, tuple[str, str]]:
    """The stored-row refresh logs a dangling reference only when the value is new, so it is
    reported once rather than on every refresh.
    """
    search = effective_search_instances(settings)
    fetch = effective_fetch_instances(settings)
    warnings: dict[str, tuple[str, str]] = {}
    for name, instance in search.items():
        if instance.fetch_tool not in (None, NO_FETCH_TOOL) and instance.fetch_tool not in fetch:
            warnings[f"search_tools.{name}.fetch_tool"] = (
                instance.fetch_tool,
                f"search_tools.{name.replace('%', '%%')}.fetch_tool names no fetch instance (%s), so the fetch "
                "default enriches its results.",
            )
    named = configured_search_default(settings)
    if named is not None and named != NO_SEARCH_DEFAULT:
        if named not in search:
            warnings["web_search_default_tool"] = (
                named,
                "web_search_default_tool names no search instance (%s), so it is treated as unset.",
            )
        elif not search[named].library_backed:
            warnings["web_search_default_tool"] = (
                named,
                "web_search_default_tool names a search instance (%s) whose provider Otari cannot search "
                "with, so it is treated as unset.",
            )
    fetch_named = configured_fetch_default(settings)
    if fetch_named not in fetch:
        warnings["web_fetch_default_tool"] = (
            fetch_named,
            "web_fetch_default_tool names no fetch instance (%s), so builtin_fetch is the fetch default.",
        )
    return warnings


def validate_default_tool(settings: ToolSettings, key: str, value: object) -> None:
    """Checked only on write: at load and read a dangling default is treated as unset with a
    warning, since the named instance may have gone.
    """
    if not isinstance(value, str) or not (value := value.strip()):
        return
    if key == "web_search_default_tool":
        if value.lower() == NO_SEARCH_DEFAULT:
            return
        instance = effective_search_instances(settings).get(value)
        if instance is None:
            msg = f"web_search_default_tool must name a search instance, or be 'none'; there is no '{value}'."
            raise ValueError(msg)
        if not instance.library_backed:
            msg = (
                f"web_search_default_tool cannot name '{value}': Otari cannot search with "
                f"provider '{instance.provider}'."
            )
            raise ValueError(msg)
    elif key == "web_fetch_default_tool" and value not in effective_fetch_instances(settings):
        msg = f"web_fetch_default_tool must name a fetch instance, or be '{BUILTIN_FETCH}'; there is no '{value}'."
        raise ValueError(msg)
