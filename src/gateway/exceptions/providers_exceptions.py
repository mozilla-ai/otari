from collections.abc import Sequence

from gateway.core.provider_params import tenant_client_arg_shape
from gateway.exceptions import (
    TenancyConflictError,
    TenancyError,
    TenancyForbiddenError,
    TenancyNotFoundError,
    TenancyValidationError,
)


class OrgProviderKeyNotFoundError(TenancyNotFoundError):
    def __init__(self, key_id: object):
        super().__init__(f"Provider key {key_id} not found")


class OrgProviderKeyNameRequiredError(TenancyValidationError):
    """``OrgProviderKeyUpdateRequest`` types ``name`` nullable, and an explicit ``null`` would hit
    the NOT NULL column and be reported as a 409 naming a key called "None".
    """

    def __init__(self) -> None:
        super().__init__("A provider key name is required")


class OrgProviderKeyUnknownProviderError(TenancyValidationError):
    """``provider`` is matched against ``LLMProvider.value`` at dispatch, so an unaliased typo would
    201 and never resolve.
    """

    def __init__(self, provider: str) -> None:
        if not provider:
            super().__init__("A provider is required")
        else:
            super().__init__(f"'{provider}' is not a known provider implementation")


class OrgProviderKeyUnsafeApiBaseError(TenancyValidationError):
    """The message names no more than the host it refused."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


class OrgProviderKeyClientArgsRefusedError(TenancyValidationError):
    def __init__(self, provider: str, refused: list[str], allowed: list[str]) -> None:
        super().__init__(
            f"A {provider} key cannot set client_args {', '.join(refused)}; it may set {', '.join(allowed)}"
        )


class OrgProviderKeyClientArgsUnshapedError(TenancyValidationError):
    """Vertex builds its request host from the place, so a value holding a separator reaches an
    address the tenant chose with the deployment's own credential.
    """

    def __init__(self, provider: str, refused: list[str]) -> None:
        shapes = "; ".join(f"{name} is {tenant_client_arg_shape(provider, name)}" for name in refused)
        super().__init__(f"A {provider} key's client_args place names must be shaped like a place: {shapes}")


class OrgProviderKeyClientArgsUnreadableError(TenancyValidationError):
    """Taken literally, the mask would be stored as the value and sent to the provider."""

    def __init__(self) -> None:
        super().__init__(
            "A masked client argument keeps the stored value, and there is none that can be read back. "
            "Enter the client arguments in full."
        )


class OrgProviderKeyEndpointAuthRefusedError(TenancyValidationError):
    def __init__(self, reason: str) -> None:
        super().__init__(f"This key cannot carry {reason}")


class OrgProviderKeyCredentialRequiredError(TenancyValidationError):
    """The next call would send the stored credential to the new host and editors only see
    ``last4``, so the move must come from someone holding it.
    """

    def __init__(self, credentials: Sequence[str]) -> None:
        named = " and ".join(filter(None, (", ".join(credentials[:-1]), credentials[-1])))
        super().__init__(
            f"Changing a key's API base URL sends its credentials to the new host: send {named} "
            "again in the same request"
        )


class OrgProviderKeyAlreadyExistsError(TenancyConflictError):
    def __init__(self, provider: str, name: str):
        super().__init__(f"A '{provider}' key named '{name}' already exists in this organization")


class OrgProviderKeyInvalidSlugError(TenancyValidationError):
    def __init__(self, message: str) -> None:
        super().__init__(message)


class OrgProviderKeyModelPrefixedError(TenancyValidationError):
    def __init__(self, model: str, prefix: str) -> None:
        super().__init__(f"Name the model without the key's prefix: '{model.removeprefix(f'{prefix}:')}'")


class OrgProviderKeySlugTakenError(TenancyConflictError):
    def __init__(self, slug: str):
        super().__init__(f"Another key in this organization is already named '{slug}' in selectors")


class OrgProviderKeyArchivedError(TenancyValidationError):
    def __init__(self, key_id: object):
        super().__init__(f"Provider key {key_id} is archived; restore it before changing it")


class OrgProviderKeyNotArchivedError(TenancyValidationError):
    def __init__(self, key_id: object):
        super().__init__(f"Provider key {key_id} must be archived before it can be deleted")


class OrgDefaultProviderKeyConflictError(TenancyConflictError):
    """``uq_org_provider_keys_org_default`` is the arbiter; this is what the loser's
    ``IntegrityError`` is mapped to.
    """

    def __init__(self, provider: str) -> None:
        super().__init__(f"Another request just changed the default '{provider}' key; retry")


class OrgProviderKeyDisabledForWorkspaceError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("This provider key is disabled for the workspace; enable it before restricting its models")


class WorkspaceProviderKeyOverrideConflictError(TenancyValidationError):
    """Pinning re-enables a disabled key and disabling un-pins a pinned one, so sending both as true
    has no safe default.
    """

    def __init__(self) -> None:
        super().__init__("A provider key override cannot be both pinned as default and disabled")


class OrgProviderModelNotFoundError(TenancyNotFoundError):
    def __init__(self, model_id: object):
        super().__init__(f"Offered model {model_id} not found")


class OrgProviderModelNameRequiredError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("A model name is required")


class OrgProviderLastModelError(TenancyValidationError):
    """No offered rows means an unnarrowed key, so deleting the last row would widen the key to
    every model its provider serves.
    """

    def __init__(self) -> None:
        super().__init__(
            "This is the last model offered on the key, and removing it would return the key to serving every "
            "model its provider does. Switch the model off instead."
        )


class OrgProviderModelUnpricedError(TenancyValidationError):
    """The other half of the disabled-until-priced rule while ``require_pricing`` is on."""

    def __init__(self, model: str) -> None:
        super().__init__(
            f"Nothing prices '{model}' yet, so it cannot be served. Set a rate for it, or refresh pricing "
            "if the community data has since caught up."
        )


class OrgProviderModelAlreadyOfferedError(TenancyConflictError):
    def __init__(self, provider: str, model: str) -> None:
        super().__init__(f"'{model}' is already offered on this '{provider}' key")


class ProviderEndpointsDisabledError(TenancyForbiddenError):
    def __init__(self) -> None:
        super().__init__("Provider endpoints are not enabled on this deployment (provider_endpoints_enabled)")


class ProviderEndpointNotFoundError(TenancyNotFoundError):
    def __init__(self, endpoint_id: object):
        super().__init__(f"Provider endpoint {endpoint_id} not found")


class ProviderEndpointOwnerNotFoundError(TenancyNotFoundError): ...


class ProviderEndpointAlreadyExistsError(TenancyConflictError):
    def __init__(self, name: str) -> None:
        super().__init__(f"An endpoint named '{name}' already exists for this owner")


class ProviderEndpointInvalidError(TenancyValidationError): ...


class HostedCatalogPricesChangedError(TenancyConflictError):
    """Another update fetched or applied prices since the preview, so applying would apply something
    nobody looked at.
    """

    def __init__(self) -> None:
        super().__init__("The models.dev prices changed since they were previewed. Preview the update again.")


class HostedCatalogPricesUnsavedError(TenancyError):
    """The reviewed prices could not be applied. Its message is logged, never returned."""

    def __init__(self) -> None:
        super().__init__("Unable to apply the models.dev prices")


class HostedCatalogEmptyError(TenancyConflictError):
    """The sweep keeps what is offered and removes the rest, so with nothing offered the whole
    deployment price list would read as serving nothing.
    """

    def __init__(self) -> None:
        super().__init__(
            "No hosted provider offers a model yet, so there is nothing to reconcile the catalog against. "
            "Configure a provider and its models first."
        )


class HostedModelAlreadyOfferedError(TenancyConflictError):
    def __init__(self, provider: str, model: str | None) -> None:
        if model is None:
            super().__init__(f"A model being offered is already offered on the '{provider}' hosted provider")
        else:
            super().__init__(f"'{model}' is already offered on the '{provider}' hosted provider")


class HostedModelNameRequiredError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("A model name is required")


class HostedModelNotFoundError(TenancyNotFoundError):
    def __init__(self, model_id: object) -> None:
        super().__init__(f"Hosted model {model_id} not found")


class HostedVendorNotFoundError(TenancyNotFoundError):
    def __init__(self, provider: str, vendor: str) -> None:
        super().__init__(f"Hosted provider '{provider}' offers no model by '{vendor}'")


class HostedProviderAlreadyExistsError(TenancyConflictError):
    def __init__(self, name: str) -> None:
        super().__init__(f"A hosted provider named '{name}' is already configured")


class HostedProviderApiKeyMissingError(TenancyValidationError):
    """A keyless backend needs no key, and a custom endpoint is called with the placeholder key a
    keyless ``providers:`` instance takes.
    """

    def __init__(self, provider: str) -> None:
        super().__init__(f"'{provider}' needs an API key, unless it points at an endpoint of its own")


class HostedProviderApiBaseMaskedError(TenancyValidationError):
    """The API masks the userinfo password and query values of a stored ``api_base``; an edited one
    cannot be tied to a credential.
    """

    def __init__(self) -> None:
        super().__init__("The endpoint carries a masked credential. Enter the endpoint in full to change it.")


class HostedProviderClientArgsUnreadableError(TenancyValidationError):
    """Taken literally, the mask would be stored as the value and sent to the provider."""

    def __init__(self) -> None:
        super().__init__(
            "A masked client argument keeps the stored value, and there is none that can be read back. "
            "Enter the client arguments in full."
        )


class HostedProviderInvalidNameError(TenancyValidationError):
    def __init__(self, name: str, problem: str) -> None:
        super().__init__(f"The hosted provider name '{name}' {problem}")


class HostedProviderKeyRequiredError(TenancyValidationError):
    """Repointing alone would send the stored key to a caller-chosen endpoint unseen; the origin is
    scheme, host and port, so plain HTTP or another port is another endpoint.
    """

    def __init__(self) -> None:
        super().__init__("Pointing a hosted provider at another origin requires entering its key again")


class HostedProviderClientArgsRequiredError(TenancyValidationError):
    """The client arguments, not the key, are what a move would carry to the new origin."""

    def __init__(self) -> None:
        super().__init__(
            "Pointing a hosted provider at another origin requires entering the secret values in its client "
            "arguments again"
        )


class HostedProviderNotFoundError(TenancyNotFoundError):
    def __init__(self, provider: str) -> None:
        super().__init__(f"Hosted provider '{provider}' not found")


class HostedProviderRegionNotFoundError(TenancyNotFoundError):
    def __init__(self, provider: str, slug: str) -> None:
        super().__init__(f"Hosted provider '{provider}' has no region '{slug}'")


class HostedProviderRegionAlreadyExistsError(TenancyConflictError):
    def __init__(self, provider: str, slug: str) -> None:
        super().__init__(f"Hosted provider '{provider}' already has a region '{slug}'")


class HostedProviderInvalidRegionSlugError(TenancyValidationError):
    def __init__(self, slug: str, problem: str) -> None:
        super().__init__(f"The region id '{slug}' {problem}")


class HostedProviderRegionKeyRequiredError(TenancyValidationError):
    """A region with its own key following the provider's endpoint would carry it to the new
    endpoint, and the reverse.
    """

    def __init__(self, slug: str) -> None:
        super().__init__(
            f"Region '{slug}' would be sent a key for an endpoint it was not entered for; give the region its own "
            "endpoint and key before moving the provider's endpoint"
        )


class HostedProviderRegionClientArgsRequiredError(TenancyValidationError):
    """A region's client arguments, not its key, are what a move would carry to the new endpoint."""

    def __init__(self, slug: str) -> None:
        super().__init__(
            f"Region '{slug}' would be sent secret client arguments for an endpoint it was not entered for; "
            "enter the secret values in the region's client arguments again"
        )


class HostedProviderFollowingRegionClientArgsError(TenancyValidationError):
    """A region without an endpoint of its own, whose client arguments the provider's move would carry along."""

    def __init__(self, slug: str) -> None:
        super().__init__(
            f"Region '{slug}' would be sent secret client arguments for an endpoint it was not entered for; give the "
            "region its own endpoint and key, or clear its secret client arguments, before moving the provider's "
            "endpoint"
        )


class HostedProviderLastRegionError(TenancyValidationError):
    def __init__(self) -> None:
        super().__init__("A provider with regions keeps at least one switched on; switch the provider off instead")


class DeploymentProviderNotFoundError(TenancyNotFoundError):
    def __init__(self, instance: str) -> None:
        super().__init__(f"Deployment provider '{instance}' not found")


class HostedProviderReadOnlyError(TenancyConflictError):
    """Key, base, extras and switch belong to the configuration; models are administered as for a
    stored provider. A same-named stored provider may be created and wins.
    """

    def __init__(self, provider: str) -> None:
        super().__init__(
            f"Hosted provider '{provider}' is defined in config.yml; change it there, "
            "or create a stored provider of the same name to override it"
        )


class HostedProviderUnknownProviderError(TenancyValidationError):
    def __init__(self, provider: str) -> None:
        if not provider:
            super().__init__("A provider is required")
        else:
            super().__init__(f"'{provider}' is not a known provider implementation")


class HostedProviderUnknownOrganizationError(TenancyValidationError):
    def __init__(self, organization_id: object) -> None:
        super().__init__(f"No organization with id {organization_id} exists on this deployment")


class HostedProviderUnsafeApiBaseError(TenancyValidationError):
    def __init__(self, message: str) -> None:
        super().__init__(message)


class WorkspaceHostedProviderNotFoundError(TenancyNotFoundError):
    """One answer for a provider restricted to another organization and one never configured."""

    def __init__(self, provider: str) -> None:
        super().__init__(f"Hosted provider '{provider}' not found")


class WorkspaceHostedModelsInvalidError(TenancyValidationError): ...


class ProviderFilterChangedError(TenancyConflictError): ...


class WorkspaceProviderFilterInvalidError(TenancyValidationError): ...


__all__ = [
    "HostedCatalogEmptyError",
    "HostedModelAlreadyOfferedError",
    "HostedModelNameRequiredError",
    "HostedModelNotFoundError",
    "HostedProviderAlreadyExistsError",
    "HostedProviderApiBaseMaskedError",
    "HostedProviderApiKeyMissingError",
    "HostedProviderInvalidRegionSlugError",
    "HostedProviderLastRegionError",
    "HostedProviderRegionKeyRequiredError",
    "HostedProviderNotFoundError",
    "HostedProviderRegionAlreadyExistsError",
    "HostedProviderRegionNotFoundError",
    "HostedProviderClientArgsUnreadableError",
    "HostedProviderClientArgsRequiredError",
    "HostedProviderInvalidNameError",
    "HostedProviderKeyRequiredError",
    "HostedProviderFollowingRegionClientArgsError",
    "HostedProviderRegionClientArgsRequiredError",
    "HostedProviderUnknownOrganizationError",
    "HostedProviderUnknownProviderError",
    "HostedProviderUnsafeApiBaseError",
    "HostedVendorNotFoundError",
    "OrgDefaultProviderKeyConflictError",
    "OrgProviderKeyAlreadyExistsError",
    "OrgProviderKeyArchivedError",
    "OrgProviderKeyClientArgsRefusedError",
    "OrgProviderKeyClientArgsUnreadableError",
    "OrgProviderKeyClientArgsUnshapedError",
    "OrgProviderKeyDisabledForWorkspaceError",
    "OrgProviderKeyEndpointAuthRefusedError",
    "OrgProviderKeyNameRequiredError",
    "OrgProviderKeyNotArchivedError",
    "OrgProviderKeyNotFoundError",
    "OrgProviderKeyUnknownProviderError",
    "OrgProviderKeyUnsafeApiBaseError",
    "OrgProviderLastModelError",
    "OrgProviderModelAlreadyOfferedError",
    "OrgProviderModelNameRequiredError",
    "OrgProviderModelNotFoundError",
    "OrgProviderModelUnpricedError",
    "ProviderEndpointAlreadyExistsError",
    "ProviderEndpointInvalidError",
    "ProviderEndpointNotFoundError",
    "ProviderEndpointOwnerNotFoundError",
    "ProviderEndpointsDisabledError",
    "WorkspaceHostedModelsInvalidError",
    "WorkspaceProviderFilterInvalidError",
    "WorkspaceHostedProviderNotFoundError",
    "WorkspaceProviderKeyOverrideConflictError",
]


class PlatformUnreachableError(TenancyError):
    status_code = 503

    def __init__(self) -> None:
        super().__init__("otari.ai gave no usable answer to a connect request")
