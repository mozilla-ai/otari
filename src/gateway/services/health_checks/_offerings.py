from typing import Any

from gateway.core.config import DECISION_ONLY_PROVIDERS
from gateway.services.catalog import metadata_entry, offering_model_type
from gateway.services.health_checks._probe import HealthCheckOffering, is_chat_model
from gateway.services.model_catalog_service import cached_models_dev_catalog
from gateway.services.provider_kwargs import keyless_placeholder_api_key
from gateway.services.providers import HostedProviderService, ResolvedHostedProvider, hosted_implementation


def _call_kwargs(credential: ResolvedHostedProvider) -> dict[str, Any]:
    api_key = credential.api_key or keyless_placeholder_api_key(credential.api_base, None)
    kwargs: dict[str, Any] = {} if api_key is None else {"api_key": api_key}
    if credential.api_base is not None:
        kwargs["api_base"] = credential.api_base
    if credential.client_args:
        kwargs["client_args"] = dict(credential.client_args)
    return kwargs


async def list_hosted_offerings(hosted: HostedProviderService) -> list[HealthCheckOffering]:
    """Opens its own units of work, so call it before any probe."""
    catalog = cached_models_dev_catalog()
    offerings: list[HealthCheckOffering] = []
    for name, models in sorted((await hosted.serveable_models(organization_id=None)).items()):
        credential = await hosted.resolve(name, organization_id=None)
        if credential is None:
            continue
        implementation = credential.implementation or hosted_implementation(name) or name
        if implementation in DECISION_ONLY_PROVIDERS:
            continue
        kwargs = _call_kwargs(credential)
        for model in sorted(models):
            metadata = metadata_entry(catalog, implementation, model)
            offerings.append(
                HealthCheckOffering(
                    selector=f"{name}:{model}",
                    provider=name,
                    reasoning=bool(metadata and metadata.reasoning),
                    chat=is_chat_model(offering_model_type(catalog, name, implementation, model)),
                    implementation=implementation,
                    model=model,
                    call_kwargs=kwargs,
                )
            )
    return offerings
