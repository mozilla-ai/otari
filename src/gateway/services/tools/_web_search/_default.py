import any_search
from gateway.core.settings.tools import (
    NO_SEARCH_DEFAULT,
    SynthesizedSearchInstance,
    ToolInstance,
    ToolSettings,
    configured_search_default,
    dangling_reference_warnings,
    default_api_base,
    effective_fetch_instances,
    effective_search_instances,
    synthesized_search_instance,
    warn_about_instances,
)
from gateway.log_config import logger
from gateway.services.tools._web_search._cost_tier import refused_cost_tier, refused_count
from gateway.services.tools._web_search._tenant_options import charged_per_result


def direct_search_fallback(settings: ToolSettings) -> SynthesizedSearchInstance | None:
    """None where a fetch instance has its name, which an ``allowed_tools`` entry would then grant
    both.
    """
    if effective_search_instances(settings):
        return None
    fallback = synthesized_search_instance(settings)
    if fallback is None or fallback.name in effective_fetch_instances(settings):
        return None
    return fallback


def in_loop_default(settings: ToolSettings) -> ToolInstance | SynthesizedSearchInstance | None:
    """A default naming no such instance is treated as unset."""
    instances = effective_search_instances(settings)
    named = configured_search_default(settings)
    if named == NO_SEARCH_DEFAULT:
        return None
    if named is not None and (instance := instances.get(named)) is not None and _runs(settings, instance):
        return instance
    if (synthesized := synthesized_search_instance(settings)) is not None:
        return synthesized
    if len(instances) == 1:
        (only,) = instances.values()
        return only if _runs(settings, only) else None
    return None


def _runs(settings: ToolSettings, instance: ToolInstance) -> bool:
    if not instance.library_backed or refused_cost_tier(instance) is not None or refused_count(instance):
        return False
    needs_address = any_search.AnySearch.get_provider_metadata(instance.provider).requires_api_base
    return not needs_address or bool(instance.api_base or default_api_base(settings, instance.provider))


def web_search_configured(settings: ToolSettings) -> bool:
    return in_loop_default(settings) is not None


def search_default_to_pin(settings: ToolSettings, new_name: str) -> ToolInstance | None:
    """Adding a second search instance would turn in-loop search off, so the write that adds it
    names the first as default.
    """
    instances = effective_search_instances(settings)
    if new_name in instances or len(instances) != 1:
        return None
    (only,) = instances.values()
    default = in_loop_default(settings)
    from_step_3 = configured_search_default(settings) != only.name
    return only if from_step_3 and isinstance(default, ToolInstance) and default.name == only.name else None


def warn_about_tool_instances(settings: ToolSettings) -> None:
    """Names and problems only, never a key, an option's value or a URL."""
    search = effective_search_instances(settings)
    warn_about_instances(settings, search, settings.fetch_tools)
    for instance in [*search.values(), *effective_fetch_instances(settings).values()]:
        if (tier := refused_cost_tier(instance)) is not None:
            logger.warning(
                "%s_tools.%s does not run: %s does not take the value of its option '%s', which sets the price "
                "of each call. Fix the value.",
                instance.kind,
                instance.name,
                instance.provider,
                tier,
            )
        if refused_count(instance):
            logger.warning(
                "search_tools.%s does not run: its option 'max_results', the most results a search on it returns, "
                "is not a whole number of at least 1. Fix the value.",
                instance.name,
            )
        if (charged := _charged_with_no_count(instance)) is not None:
            logger.warning(
                "search_tools.%s sets '%s', which can add a charge for each result, and no max_results, so a "
                "request chooses how many results a search on it reads. Set max_results in its options to the "
                "most its price covers.",
                instance.name,
                charged,
            )
    for value, message in dangling_reference_warnings(settings).values():
        logger.warning(message, value)
    named = configured_search_default(settings)
    if named != NO_SEARCH_DEFAULT and len(search) > 1 and in_loop_default(settings) is None:
        usable = sorted(name for name, instance in search.items() if _runs(settings, instance))
        logger.warning(
            "There are %d search instances and no usable web_search_default_tool, so the in-loop "
            "otari_web_search tool has no default to search with. %s",
            len(search),
            f"Set web_search_default_tool to one of {', '.join(usable)}, or to 'none' to keep in-loop search off."
            if usable
            else "None of them can run, as the warnings above say; set web_search_default_tool to 'none' to say "
            "in-loop search stays off.",
        )


def _charged_with_no_count(instance: ToolInstance) -> str | None:
    if instance.kind != "search" or instance.options.get("max_results") is not None:
        return None
    charged = sorted(charged_per_result(instance.provider) - instance.dropped_options)
    return next((name for name in charged if instance.options.get(name) is not None), None)
