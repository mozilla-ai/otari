"""A tool whose cost tier, or whose own result count, has a refused value does not run.

A provider's cost tier picks the price of each call, and a tool is priced for
the tier its configuration names. Load drops a value the provider refuses,
with a warning, so a call would run at the provider's default tier, at
another price than the tool's. A search tool's own ``max_results`` is the most
results a search on it returns, so a search on a tool whose count load dropped
would run with no ceiling.
"""

import any_fetch
import any_search
from gateway.core.settings.tools import ToolInstance


def refused_cost_tier(instance: ToolInstance) -> str | None:
    """The name of the instance's cost tier option when its provider refuses the value, else ``None``."""
    tier = _cost_tier(instance)
    return tier if tier in instance.dropped_options else None


def refused_count(instance: ToolInstance) -> bool:
    """Whether a search instance's own ``max_results`` has a value its library refuses."""
    return instance.kind == "search" and "max_results" in instance.dropped_options


def _cost_tier(instance: ToolInstance) -> str | None:
    """The provider's cost tier option, one at most; none for a provider the instance's library does not serve."""
    library = any_search.AnySearch if instance.kind == "search" else any_fetch.AnyFetch
    if instance.provider not in library.get_supported_providers():
        return None
    options = library.get_provider_metadata(instance.provider).options
    return next((option.name for option in options if option.cost_tier), None)
