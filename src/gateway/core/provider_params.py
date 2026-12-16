"""Provider-call parameters a caller, a default standing in for one, or a tenant's stored key may never set."""

import re
from collections.abc import Mapping
from typing import Any

# any-llm's ``*Params`` are provider-call models, so a future any-llm version
# could add a credential / transport / provider-selection field or a raw-body
# extension. Derivation picks up new fields automatically (the point for benign
# params), but exposing one of these as a client-settable request field would let
# a caller override an operator-controlled value: the provider-call merge spreads
# request fields last (e.g. ``{**get_provider_kwargs(...), **request_fields}``),
# so a client value would win. The gateway resolves these itself (from
# ``config``), so they must never be derived onto a public request
# schema, and they are also stripped before forwarding (see
# ``_tools._strip_gateway_fields``) to cover schemas that allow extra fields
# (the Responses request uses ``extra="allow"``).
SENSITIVE_PARAM_FIELDS: frozenset[str] = frozenset(
    {
        "api_key",
        "api_base",
        "base_url",
        "provider",
        "organization",
        "api_version",
        "client",
        "credentials",
        "extra_body",
        # any-llm hands these to the provider SDK as per-request transport
        # options, so a caller could add headers or query parameters to an
        # upstream call made with the operator's credential.
        "extra_headers",
        "extra_query",
        "aws_access_key_id",
        "aws_secret_access_key",
        # any-llm's acompletion()/aresponses() forward this dict straight to
        # the provider's client constructor, so a caller-supplied client_args
        # smuggled in through a schema that allows extra fields would otherwise
        # reach the provider call unfiltered.
        "client_args",
    }
)

# What an owned endpoint may not carry as a default request field: the fields
# above, and the ones that shape the request itself, because a default travels
# in the body over the value the gateway set.
FORBIDDEN_ENDPOINT_DEFAULTS: frozenset[str] = SENSITIVE_PARAM_FIELDS | {"model", "messages", "input", "stream"}

# The fields the chat completion request declares beyond any-llm's
# ``CompletionParams``. The route parses each one, so none is ever an extra a
# provider instance's ``request_fields`` could forward.
CHAT_GATEWAY_FIELDS: frozenset[str] = frozenset(
    {
        "guardrails",
        "max_tool_iterations",
        "mcp_server_ids",
        "mcp_servers",
        "metadata",
        "model",
        "safety_identifier",
        "session_label",
        "tools_header",
    }
)


# Providers whose SDK clients take an injected HTTP client, so an endpoint a
# tenant chose can be dialed only through the pinned, public-only client
# (``services/providers/_owned_endpoint_network.py``). A provider missing here
# cannot be given a tenant's ``api_base``: its SDK would dial the address itself.
# The first set takes an httpx2 client (the Anthropic SDK, alone or beside
# OpenAI's), the rest an httpx one. ``tests/unit/test_tenant_provider_endpoints.py``
# builds each provider and checks every SDK client it holds uses the one injected.
TENANT_ENDPOINT_HTTPX2_PROVIDERS: frozenset[str] = frozenset({"anthropic", "azureanthropic", "deepseek", "meta"})
TENANT_ENDPOINT_PROVIDERS: frozenset[str] = TENANT_ENDPOINT_HTTPX2_PROVIDERS | {
    "atlascloud",
    "azureopenai",
    "cascadia",
    "cerebras",
    "dashscope",
    "databricks",
    "deepinfra",
    "edenai",
    "fireworks",
    "github",
    "gmi",
    "groq",
    "inception",
    "kenari",
    "llama",
    "llamacpp",
    "llamafile",
    "minimax",
    "moonshot",
    "mzai",
    "nebius",
    "neosantara",
    "openai",
    "openrouter",
    "perplexity",
    "portkey",
    "qiniu",
    "requesty",
    "sambanova",
    "telnyx",
    "together",
    "verda",
    "vllm",
    "zai",
}

# Providers whose SDK authenticates only with Google Application Default
# Credentials, which are the deployment's, and never with a key. Nothing an
# organization's key stores reaches them, so its key for one is not served:
# it would call whatever project it names as the deployment.
TENANT_UNSERVABLE_PROVIDERS: frozenset[str] = frozenset({"vertexai", "vertexaianthropic"})

# The ``client_args`` an organization's provider key may carry. They reach the
# provider SDK's client constructor, where other names choose the destination
# (``base_url``, ``endpoint_url``, ``server_url``, ``host``, ``http_options``),
# the transport (``http_client``), the headers (``default_headers``) or one of
# the deployment's own credentials (``profile_name``), so a tenant may set only
# the names its provider needs and none of those.
TENANT_CLIENT_ARGS_ANY_PROVIDER: frozenset[str] = frozenset({"timeout", "max_retries"})
TENANT_CLIENT_ARGS: dict[str, frozenset[str]] = {
    "azureanthropic": frozenset({"resource"}),
    "azureopenai": frozenset({"api_version"}),
    "bedrock": frozenset({"region_name", "aws_access_key_id", "aws_secret_access_key", "aws_session_token"}),
    "huggingface": frozenset({"bill_to"}),
    "openai": frozenset({"organization", "project"}),
    "vertexai": frozenset({"project", "location"}),
    "vertexaianthropic": frozenset({"project_id", "region"}),
}

# The ``client_args`` whose value a provider's SDK turns into the address it
# calls: Vertex AI and Vertex Anthropic build ``https://{place}-aiplatform.googleapis.com``
# from a location or region, Azure Anthropic builds its base URL from a resource
# name, and Bedrock's region reaches boto3's endpoint template. Those calls carry
# the deployment's own credential for Vertex, so a value holding ``/``, a space
# or any other separator would dial a host the tenant chose. Each is held to the
# labels a Google place, an Azure resource or an AWS region is made of.
_PLACE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
# A GCP project id starts with a lowercase letter and is 6 to 30 characters of
# lowercase letters, digits and hyphens. A domain-scoped project is
# ``example.com:my-project``, and a project number is a decimal integer.
_GCP_PROJECT_ID = r"[a-z][a-z0-9-]{4,28}[a-z0-9]"
_GCP_PROJECT_NUMBER = r"[1-9][0-9]{0,19}"
_GCP_PROJECT_DOMAIN = r"(?:[a-z0-9-]+\.)+[a-z]{2,}:"
_GCP_PROJECT = re.compile(rf"(?:{_GCP_PROJECT_DOMAIN})?{_GCP_PROJECT_ID}|{_GCP_PROJECT_NUMBER}")

TENANT_CLIENT_ARG_PATTERNS: dict[str, re.Pattern[str]] = {
    "location": _PLACE,
    "region": _PLACE,
    "project_id": _GCP_PROJECT,
    "region_name": _PLACE,
    "resource": re.compile(r"[A-Za-z0-9._-]+"),
}

# ``project`` is the one name two providers share, and each expects its own id
# there: OpenAI's is ``proj_`` and the key's own alphabet, Vertex's is a GCP
# project id or number. The provider decides which, so a key saved for one is
# not refused under the other's shape.
TENANT_CLIENT_ARG_PROVIDER_PATTERNS: dict[tuple[str, str], re.Pattern[str]] = {
    ("openai", "project"): re.compile(r"proj_[A-Za-z0-9]+"),
    ("vertexai", "project"): _GCP_PROJECT,
}


def tenant_client_args_allowed(provider: str) -> frozenset[str]:
    """The ``client_args`` names an organization's key for ``provider`` may carry."""
    return TENANT_CLIENT_ARGS_ANY_PROVIDER | TENANT_CLIENT_ARGS.get(provider, frozenset())


def tenant_client_args(provider: str, client_args: Mapping[str, Any] | None) -> dict[str, Any]:
    """``client_args`` with every name ``provider``'s key may not carry dropped."""
    allowed = tenant_client_args_allowed(provider)
    return {name: value for name, value in (client_args or {}).items() if name in allowed}


def _client_arg_pattern(provider: str, name: str) -> re.Pattern[str] | None:
    """The shape ``provider`` expects of the place name ``name``, if the SDK puts it in an address."""
    return TENANT_CLIENT_ARG_PROVIDER_PATTERNS.get((provider, name), TENANT_CLIENT_ARG_PATTERNS.get(name))


def tenant_client_arg_shape(provider: str, name: str) -> str:
    """What a place name the SDK concatenates into a URL is made of, in this provider's terms."""
    if (provider, name) == ("openai", "project"):
        return "an OpenAI project id, 'proj_' followed by letters and digits"
    if name in {"project", "project_id"}:
        return (
            "a GCP project id of 6 to 30 lowercase letters, digits and hyphens starting with a letter, "
            "optionally prefixed by a lowercase DNS domain and ':', or a project number of digits"
        )
    if name == "resource":
        return "letters, digits, '_' '.' and '-'"
    return "letters and digits separated by single '-'"


def unshaped_client_args(provider: str, client_args: Mapping[str, Any] | None) -> list[str]:
    """The place names in ``client_args`` whose value the SDK would put somewhere other than a label."""
    allowed = tenant_client_args_allowed(provider)
    return sorted(
        name
        for name, value in (client_args or {}).items()
        if name in allowed
        and (pattern := _client_arg_pattern(provider, name)) is not None
        and not (isinstance(value, str) and pattern.fullmatch(value))
    )


__all__ = [
    "CHAT_GATEWAY_FIELDS",
    "FORBIDDEN_ENDPOINT_DEFAULTS",
    "SENSITIVE_PARAM_FIELDS",
    "TENANT_CLIENT_ARG_PATTERNS",
    "TENANT_CLIENT_ARG_PROVIDER_PATTERNS",
    "TENANT_CLIENT_ARGS",
    "TENANT_CLIENT_ARGS_ANY_PROVIDER",
    "TENANT_ENDPOINT_HTTPX2_PROVIDERS",
    "TENANT_ENDPOINT_PROVIDERS",
    "tenant_client_arg_shape",
    "tenant_client_args",
    "tenant_client_args_allowed",
    "unshaped_client_args",
]
