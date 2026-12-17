"""One label's successful calls of a gateway-run tool, and the keys that name what served them.

The tally in ``services/tool_usage`` builds the calls, the web search resolver
names the labels and rate keys, and pricing prices them. They live here, not
beside any of those, so the tools and pricing domains share them without
importing each other.
"""

from dataclasses import dataclass
from decimal import Decimal
from typing import Literal, NamedTuple

__all__ = [
    "GATEWAY_TOOL_PRICING_PROVIDER",
    "ORGANIZATION_KEY_LABEL_PREFIX",
    "PROVIDER_CODE_EXECUTION_TOOL",
    "PROVIDER_WEB_SEARCH_TOOL",
    "InstanceRateKey",
    "LabelCalls",
    "RateKey",
    "describe_rate_key",
    "gateway_tool_pricing_key",
    "instance_rate_key",
    "provider_code_execution_label",
    "provider_web_search_label",
]

GATEWAY_TOOL_PRICING_PROVIDER = "otari"

# The label of a call a workspace's organization key served starts with this,
# then names the provider (``org:tavily``). It is never a pricing row: the
# resolver writes it, and pricing reads it only to tell a call on the
# organization's own key from one the deployment pays for, so both take it from
# here.
ORGANIZATION_KEY_LABEL_PREFIX = "org:"


# The tool a provider-run search is counted under, beside the gateway's own searches.
PROVIDER_WEB_SEARCH_TOOL = "web_search"


def provider_web_search_label(provider: str) -> str:
    """The label, and the rate key, of searches a model's provider ran itself (``anthropic:web_search``)."""
    return f"{provider}:{PROVIDER_WEB_SEARCH_TOOL}"


# The tool a provider-run code execution is counted under, beside the gateway's own sandbox runs.
PROVIDER_CODE_EXECUTION_TOOL = "code_execution"


def provider_code_execution_label(provider: str) -> str:
    """The label, and rate key, of sessions a model's provider ran code in (``anthropic:code_execution``)."""
    return f"{provider}:{PROVIDER_CODE_EXECUTION_TOOL}"


def is_provider_web_search_key(rate_key: "RateKey") -> bool:
    """Whether ``rate_key`` is the row of searches a model's provider ran itself, never the gateway's own."""
    return (
        isinstance(rate_key, str)
        and rate_key.endswith(f":{PROVIDER_WEB_SEARCH_TOOL}")
        and not rate_key.startswith(f"{GATEWAY_TOOL_PRICING_PROVIDER}:")
    )


def is_provider_code_execution_key(rate_key: "RateKey") -> bool:
    """Whether ``rate_key`` is the row of code a model's provider ran in its own container, never the gateway's."""
    return (
        isinstance(rate_key, str)
        and rate_key.endswith(f":{PROVIDER_CODE_EXECUTION_TOOL}")
        and not rate_key.startswith(f"{GATEWAY_TOOL_PRICING_PROVIDER}:")
    )


def is_provider_run(label: str | None, rate_keys: "tuple[RateKey, ...] | None") -> bool:
    """Whether calls under ``label`` and ``rate_keys`` are a model's provider's own tool work, not the gateway's."""
    return (
        label is not None
        and rate_keys == (label,)
        and (is_provider_web_search_key(label) or is_provider_code_execution_key(label))
    )


def gateway_tool_pricing_key(tool: str) -> str:
    """The ``ModelPricing.model_key`` an operator prices a gateway-run tool under.

    ``model_key`` is a free-form ``provider:model`` string, so a tool the gateway
    runs itself is priced as ``otari:<tool>`` (for example ``otari:web_search``).
    A search or fetch on a configured tool, in the loop or direct, is priced under
    that tool's own row. This key prices a web tool's call that a workspace's
    organization key served, or one on the search the legacy settings describe.
    """
    return f"{GATEWAY_TOOL_PRICING_PROVIDER}:{tool}"


class InstanceRateKey(NamedTuple):
    """A search or fetch instance's own price row: its kind and its name (``search``, ``exa``).

    ``legacy_key`` is the model-kind ``<provider>:<instance>`` the instance was
    priced under before it had a kind, read as a second spelling of this key.
    """

    kind: Literal["search", "fetch"]
    name: str
    legacy_key: str | None = None


def instance_rate_key(kind: Literal["search", "fetch"], name: str, provider: str) -> InstanceRateKey:
    """An instance's rate key, with its old ``<provider>:<instance>`` key as a second spelling."""
    return InstanceRateKey(kind, name, f"{provider}:{name}")


# A rate key names one price row. An ``InstanceRateKey`` names an instance's own,
# and a string names a model-kind row: ``otari:<tool>`` or a provider-run search's
# ``<provider>:web_search``.
RateKey = str | InstanceRateKey


def describe_rate_key(rate_key: RateKey) -> str:
    """The price row an operator is told to add, as ``POST /api/v1/pricing`` takes it."""
    if isinstance(rate_key, InstanceRateKey):
        return f"kind '{rate_key.kind}' and model_key '{rate_key.name}'"
    return f"model_key '{rate_key}'"


@dataclass(frozen=True, slots=True)
class LabelCalls:
    """A request's successful calls of one tool under one label.

    ``label`` names what served the calls, and ``rate_keys`` the pricing rows
    that may price them, first match winning. ``None`` for either means the
    tool's own ``otari:<tool>`` row; an empty ``rate_keys`` prices nothing.
    ``reported_cost`` sums the costs providers reported, over ``calls`` minus
    ``unreported_calls``. ``deployment_paid`` says whose account ran the calls when the
    label cannot: ``None`` reads it off the label. ``per_request`` marks searches a
    provider bills once per request however many ran, which were counted as one.
    """

    tool: str
    label: str | None
    rate_keys: tuple[RateKey, ...] | None
    calls: int
    unreported_calls: int
    reported_cost: Decimal
    deployment_paid: bool | None = None
    per_request: bool = False
