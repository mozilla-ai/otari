import re
from collections.abc import Mapping
from typing import Any

# Never derive these onto a public request schema: request fields are spread last in the provider-
# call merge, so a client value would win.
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
        # A caller could otherwise add headers or query parameters to an upstream call made with the
        # operator's credential.
        "extra_headers",
        "extra_query",
        "aws_access_key_id",
        "aws_secret_access_key",
        # any-llm forwards client_args straight to the provider's client constructor, so a caller
        # value via an extra-allowing schema would reach it.
        "client_args",
    }
)

# A default travels in the body over the value the gateway set, so request-shaping fields are
# forbidden too.
FORBIDDEN_ENDPOINT_DEFAULTS: frozenset[str] = SENSITIVE_PARAM_FIELDS | {"model", "messages", "input", "stream"}

# The route parses each of these, so none could be an extra a provider instance's request_fields
# forwards.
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


# A provider missing here cannot take a tenant's api_base: its SDK would dial the address itself,
# bypassing the pinned public-only client.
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

# These SDKs use only the deployment's Google ADC, so an organization's key would call whatever
# project it names as the deployment.
TENANT_UNSERVABLE_PROVIDERS: frozenset[str] = frozenset({"vertexai", "vertexaianthropic"})

# Other client_args names choose the destination, transport, headers or a deployment credential, so
# a tenant may set only these.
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

# These values build the SDK's address, and Vertex carries the deployment's credential, so a
# separator would dial a host the tenant chose.
_PLACE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
# A domain-scoped project is ``example.com:my-project``, and a project number is a decimal integer.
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

# ``project`` is shared by two providers with different id shapes, so the pattern is keyed by
# provider.
TENANT_CLIENT_ARG_PROVIDER_PATTERNS: dict[tuple[str, str], re.Pattern[str]] = {
    ("openai", "project"): re.compile(r"proj_[A-Za-z0-9]+"),
    ("vertexai", "project"): _GCP_PROJECT,
}


def tenant_client_args_allowed(provider: str) -> frozenset[str]:
    return TENANT_CLIENT_ARGS_ANY_PROVIDER | TENANT_CLIENT_ARGS.get(provider, frozenset())


def tenant_client_args(provider: str, client_args: Mapping[str, Any] | None) -> dict[str, Any]:
    allowed = tenant_client_args_allowed(provider)
    return {name: value for name, value in (client_args or {}).items() if name in allowed}


def _client_arg_pattern(provider: str, name: str) -> re.Pattern[str] | None:
    return TENANT_CLIENT_ARG_PROVIDER_PATTERNS.get((provider, name), TENANT_CLIENT_ARG_PATTERNS.get(name))


def tenant_client_arg_shape(provider: str, name: str) -> str:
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
