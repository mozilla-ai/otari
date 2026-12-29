"""Load drops a value the provider refuses, so a call would run at the provider's default tier, and
a dropped ``max_results`` leaves no ceiling.
"""

import any_fetch
import any_search
from gateway.core.settings.tools import ToolInstance


def refused_cost_tier(instance: ToolInstance) -> str | None:
    tier = _cost_tier(instance)
    return tier if tier in instance.dropped_options else None


def refused_count(instance: ToolInstance) -> bool:
    return instance.kind == "search" and "max_results" in instance.dropped_options


def _cost_tier(instance: ToolInstance) -> str | None:
    library = any_search.AnySearch if instance.kind == "search" else any_fetch.AnyFetch
    if instance.provider not in library.get_supported_providers():
        return None
    options = library.get_provider_metadata(instance.provider).options
    return next((option.name for option in options if option.cost_tier), None)
