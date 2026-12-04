"""Errors the provider-key and hosted-provider surfaces raise, and the HTTP status each carries."""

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
    """A key name that is absent, null, or blank once trimmed.

    ``OrgProviderKey.name`` is NOT NULL, and ``OrgProviderKeyUpdateRequest``
    types it as nullable so a client can send an explicit ``null``, the same
    shape ``WorkspaceNameRequiredError`` guards against for a workspace. Left
    unguarded, an explicit ``null`` reaches the database as a NOT NULL
    violation, which the surrounding duplicate-name handling then reports as a
    409 naming a key called "None" rather than the 400 this is.
    """

    def __init__(self) -> None:
        super().__init__("A provider key name is required")


class OrgProviderKeyUnknownProviderError(TenancyValidationError):
    """A ``provider`` that is blank, or does not resolve to a known any-llm implementation.

    ``OrgProviderKey.provider`` is stored verbatim and is exactly the string
    ``cached_org_provider_kwargs`` keys its cache on, matched against a
    resolved selector's ``LLMProvider.value`` at dispatch (see
    ``org_provider_key_service.refresh_org_provider_cache``). Left unguarded,
    a typo, unexpected casing, or an unaliased value (``"OpenAI"``,
    ``"azure-openai"``, trailing whitespace) is accepted with a 201 and then
    never resolves at dispatch, with no error at either point. Accepts
    ``PROVIDER_TYPE_ALIASES`` too, so an aliased name still resolves.
    """

    def __init__(self, provider: str) -> None:
        if not provider:
            super().__init__("A provider is required")
        else:
            super().__init__(f"'{provider}' is not a known provider implementation")


class OrgProviderKeyUnsafeApiBaseError(TenancyValidationError):
    """An ``api_base`` that does not reach public addresses alone, or that its provider cannot be pinned to.

    The message names no more than the host it refused.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)


class OrgProviderKeyClientArgsRefusedError(TenancyValidationError):
    """``client_args`` naming something a provider key may not set."""

    def __init__(self, provider: str, refused: list[str], allowed: list[str]) -> None:
        super().__init__(
            f"A {provider} key cannot set client_args {', '.join(refused)}; it may set {', '.join(allowed)}"
        )


class OrgProviderKeyClientArgsUnshapedError(TenancyValidationError):
    """A ``client_args`` place name the provider's SDK would put somewhere other than a name.

    Vertex builds its request host from the place, so a value holding a
    separator reaches an address the tenant chose with the deployment's own
    credential. Refused rather than dropped, because the key would silently call
    another place than the one it names.
    """

    def __init__(self, provider: str, refused: list[str]) -> None:
        shapes = "; ".join(f"{name} is {tenant_client_arg_shape(provider, name)}" for name in refused)
        super().__init__(f"A {provider} key's client_args place names must be shaped like a place: {shapes}")


class OrgProviderKeyClientArgsUnreadableError(TenancyValidationError):
    """A masked client argument was echoed back with nothing stored to keep under it.

    Taken literally, the mask would be stored as the value and sent to the
    provider. Refused so the admin enters the value in full, which is what a
    rotated secret key needs anyway.
    """

    def __init__(self) -> None:
        super().__init__(
            "A masked client argument keeps the stored value, and there is none that can be read back. "
            "Enter the client arguments in full."
        )


class OrgProviderKeyEndpointAuthRefusedError(TenancyValidationError):
    """An endpoint credential a key may not carry, named by what is wrong with it."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"This key cannot carry {reason}")


class OrgProviderKeyCredentialRequiredError(TenancyValidationError):
    """A new ``api_base`` on a key that holds a credential, sent without the credential.

    The next call would send the stored credential to the new host, and whoever
    can edit a key only ever reads its ``last4``, so the move has to come from
    someone who holds the credential.

    NOTE: Callers must name at least one credential. An empty sequence has
    nothing to report and raises rather than refusing the move.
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
    """A slug that cannot name a key: malformed, a provider's name, or sent without a custom base URL."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


class OrgProviderKeySlugTakenError(TenancyConflictError):
    def __init__(self, slug: str):
        super().__init__(f"Another key in this organization is already named '{slug}' in selectors")


class OrgProviderKeyArchivedError(TenancyValidationError):
    """The key is archived, which refuses every mutation except restore."""

    def __init__(self, key_id: object):
        super().__init__(f"Provider key {key_id} is archived; restore it before changing it")


class OrgProviderKeyNotArchivedError(TenancyValidationError):
    """Deletion requires archiving first, the same two-step every irreversible action here takes."""

    def __init__(self, key_id: object):
        super().__init__(f"Provider key {key_id} must be archived before it can be deleted")


class OrgDefaultProviderKeyConflictError(TenancyConflictError):
    """Two concurrent 'set default' calls raced for the same (organization, provider).

    The partial unique index (``uq_org_provider_keys_org_default``) is the
    actual arbiter; this is what the loser's ``IntegrityError`` is mapped to.
    """

    def __init__(self, provider: str) -> None:
        super().__init__(f"Another request just changed the default '{provider}' key; retry")


class OrgProviderKeyDisabledForWorkspaceError(TenancyValidationError):
    """A model restriction was requested for a key this workspace has disabled.

    Refused rather than stored: a restriction on a key the workspace cannot
    use anyway would resurface with a stale list if the key were re-enabled
    later, which `set_workspace_override_for_user` already deletes for the
    opposite transition (see the repository docstring on the cascade).
    """

    def __init__(self) -> None:
        super().__init__("This provider key is disabled for the workspace; enable it before restricting its models")


class WorkspaceProviderKeyOverrideConflictError(TenancyValidationError):
    """A caller asked to pin and disable the same key in the same request.

    Sending one flag lets the other auto-resolve (pinning re-enables a
    disabled key, disabling un-pins a pinned one); sending both explicitly
    true is a contradiction with no safe default to pick.
    """

    def __init__(self) -> None:
        super().__init__("A provider key override cannot be both pinned as default and disabled")


class OrgProviderModelNotFoundError(TenancyNotFoundError):
    def __init__(self, model_id: object):
        super().__init__(f"Offered model {model_id} not found")


class OrgProviderModelNameRequiredError(TenancyValidationError):
    """A model name that is blank once trimmed.

    The name is half of the pricing key, so a blank one would store a row
    nothing can ever price or dispatch.
    """

    def __init__(self) -> None:
        super().__init__("A model name is required")


class OrgProviderLastModelError(TenancyValidationError):
    """Removing the last offered model would widen the key rather than narrow it.

    No offered rows means a key is unnarrowed, which is what a key nobody has
    refreshed looks like. Deleting the last row therefore returns the key to
    reaching every model its provider serves, which is the opposite of what
    "stop offering" reads as. The switch is how a model stops being served.
    """

    def __init__(self) -> None:
        super().__init__(
            "This is the last model offered on the key, and removing it would return the key to serving every "
            "model its provider does. Switch the model off instead."
        )


class OrgProviderModelUnpricedError(TenancyValidationError):
    """Serving was asked for a model nothing prices.

    The other half of the disabled-until-priced rule, which holds while
    ``require_pricing`` is on. The offer path records such a model unserved so it
    cannot be billed at nothing; without this the switch would be a way straight
    past that, putting the model in the catalog and through the dispatch gate
    with no rate behind it.
    """

    def __init__(self, model: str) -> None:
        super().__init__(
            f"Nothing prices '{model}' yet, so it cannot be served. Set a rate for it, or refresh pricing "
            "if the community data has since caught up."
        )


class OrgProviderModelAlreadyOfferedError(TenancyConflictError):
    """The model is already offered on this key.

    The unique index (``uq_org_provider_key_models_key_model``) is the actual
    arbiter; this is what a racing insert's ``IntegrityError`` is mapped to, the
    same shape ``OrgProviderKeyAlreadyExistsError`` has.
    """

    def __init__(self, provider: str, model: str) -> None:
        super().__init__(f"'{model}' is already offered on this '{provider}' key")


class ProviderEndpointsDisabledError(TenancyForbiddenError):
    """The deployment has not turned owned provider endpoints on."""

    def __init__(self) -> None:
        super().__init__("Provider endpoints are not enabled on this deployment (provider_endpoints_enabled)")


class ProviderEndpointNotFoundError(TenancyNotFoundError):
    def __init__(self, endpoint_id: object):
        super().__init__(f"Provider endpoint {endpoint_id} not found")


class ProviderEndpointOwnerNotFoundError(TenancyNotFoundError):
    """The workspace or user named as the owner does not exist, or the user is deactivated."""


class ProviderEndpointAlreadyExistsError(TenancyConflictError):
    """The owner already has an endpoint of this name; the unique constraints are the arbiter."""

    def __init__(self, name: str) -> None:
        super().__init__(f"An endpoint named '{name}' already exists for this owner")


class ProviderEndpointInvalidError(TenancyValidationError):
    """A name, provider, base URL or default field the endpoint cannot be saved with."""


class HostedCatalogPricesChangedError(TenancyConflictError):
    """The prices an operator reviewed are no longer the pending ones, or are pending no more.

    Another update fetched or applied prices since the preview, so applying
    would apply something nobody looked at. Nothing changes; preview again.
    """

    def __init__(self) -> None:
        super().__init__("The models.dev prices changed since they were previewed. Preview the update again.")


class HostedCatalogPricesUnsavedError(TenancyError):
    """The reviewed prices could not be applied. Its message is logged, never returned."""

    def __init__(self) -> None:
        super().__init__("Unable to apply the models.dev prices")


class HostedCatalogEmptyError(TenancyConflictError):
    """A catalog sweep was asked for while no hosted provider offers a model.

    Refused rather than run: the sweep keeps what is offered and removes the
    rest, so with nothing offered the whole deployment price list would read as
    serving nothing. A deployment in that state is unconfigured, which is a
    different thing from one whose catalog has drifted.
    """

    def __init__(self) -> None:
        super().__init__(
            "No hosted provider offers a model yet, so there is nothing to reconcile the catalog against. "
            "Configure a provider and its models first."
        )


class HostedModelAlreadyOfferedError(TenancyConflictError):
    """The unique index is the arbiter; a racing insert's conflict is mapped to this."""

    def __init__(self, provider: str, model: str | None) -> None:
        if model is None:
            super().__init__(f"A model being offered is already offered on the '{provider}' hosted provider")
        else:
            super().__init__(f"'{model}' is already offered on the '{provider}' hosted provider")


class HostedModelNameRequiredError(TenancyValidationError):
    """A model name that is blank once trimmed: half of a pricing key nothing could price."""

    def __init__(self) -> None:
        super().__init__("A model name is required")


class HostedModelNotFoundError(TenancyNotFoundError):
    def __init__(self, model_id: object) -> None:
        super().__init__(f"Hosted model {model_id} not found")


class HostedVendorNotFoundError(TenancyNotFoundError):
    """A vendor none of a hosted provider's offered models is made by."""

    def __init__(self, provider: str, vendor: str) -> None:
        super().__init__(f"Hosted provider '{provider}' offers no model by '{vendor}'")


class HostedProviderAlreadyExistsError(TenancyConflictError):
    def __init__(self, name: str) -> None:
        super().__init__(f"A hosted provider named '{name}' is already configured")


class HostedProviderApiKeyMissingError(TenancyValidationError):
    """A provider that needs a key, created without one and without an endpoint of its own.

    A keyless backend needs no key, and a custom endpoint is called with the
    placeholder key a keyless ``providers:`` instance takes; anything else would
    be stored unable to serve.
    """

    def __init__(self, provider: str) -> None:
        super().__init__(f"'{provider}' needs an API key, unless it points at an endpoint of its own")


class HostedProviderApiBaseMaskedError(TenancyValidationError):
    """An endpoint carrying the credential mask that is not the stored endpoint echoed back.

    The API shows a stored ``api_base`` with the password in its userinfo and
    its query values masked. Echoed back unchanged it keeps the stored value;
    edited, there is no telling which credential the mask stood for, and
    taken literally the mask would be sent to the provider as one.
    """

    def __init__(self) -> None:
        super().__init__("The endpoint carries a masked credential. Enter the endpoint in full to change it.")


class HostedProviderClientArgsUnreadableError(TenancyValidationError):
    """A masked client argument was echoed back with nothing stored to keep under it.

    Taken literally, the mask would be stored as the value and sent to the
    provider. Refused so the operator enters the value in full, which is what
    a rotated secret key needs anyway.
    """

    def __init__(self) -> None:
        super().__init__(
            "A masked client argument keeps the stored value, and there is none that can be read back. "
            "Enter the client arguments in full."
        )


class HostedProviderInvalidNameError(TenancyValidationError):
    """A name a hosted provider cannot take: a selector could not address it, or it is taken by meaning."""

    def __init__(self, name: str, problem: str) -> None:
        super().__init__(f"The hosted provider name '{name}' {problem}")


class HostedProviderKeyRequiredError(TenancyValidationError):
    """The base was repointed at another origin without the key being entered again.

    Repointing alone would send the stored key to an endpoint the caller chose
    without the caller ever having to know the key. The origin is the scheme,
    the host and the port: the same host over plain HTTP or on another port is
    another endpoint.
    """

    def __init__(self) -> None:
        super().__init__("Pointing a hosted provider at another origin requires entering its key again")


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
    """A slug a region cannot take, because a selector could not pin it."""

    def __init__(self, slug: str, problem: str) -> None:
        super().__init__(f"The region id '{slug}' {problem}")


class HostedProviderRegionKeyRequiredError(TenancyValidationError):
    """Moving the provider's endpoint would send a region a key meant for another endpoint.

    A region with a key of its own that follows the provider's endpoint would
    carry it to the new one, and a region on an endpoint of its own using the
    provider's key would be sent the key for the new one.
    """

    def __init__(self, slug: str) -> None:
        super().__init__(
            f"Region '{slug}' would be sent a key for an endpoint it was not entered for; give the region its own "
            "endpoint and key before moving the provider's endpoint"
        )


class HostedProviderLastRegionError(TenancyValidationError):
    """A change would leave a provider with regions but none switched on."""

    def __init__(self) -> None:
        super().__init__("A provider with regions keeps at least one switched on; switch the provider off instead")


class DeploymentProviderNotFoundError(TenancyNotFoundError):
    def __init__(self, instance: str) -> None:
        super().__init__(f"Deployment provider '{instance}' not found")


class HostedProviderReadOnlyError(TenancyConflictError):
    """A change asked of a hosted provider defined in configuration, which has no row to change.

    Its key, base, extras and switch are the configuration's to change. Its
    models are not, and are administered as a stored provider's are. Creating
    a stored provider of the same name is allowed, and that row wins.
    """

    def __init__(self, provider: str) -> None:
        super().__init__(
            f"Hosted provider '{provider}' is defined in config.yml; change it there, "
            "or create a stored provider of the same name to override it"
        )


class HostedProviderUnknownProviderError(TenancyValidationError):
    """A ``provider`` that is blank, or names no any-llm implementation this build can dispatch to.

    Refused on the way in rather than discovered at dispatch, with the same
    alias folding ``OrgProviderKeyUnknownProviderError`` applies.
    """

    def __init__(self, provider: str) -> None:
        if not provider:
            super().__init__("A provider is required")
        else:
            super().__init__(f"'{provider}' is not a known provider implementation")


class HostedProviderUnknownOrganizationError(TenancyValidationError):
    """A restriction naming an organization this deployment does not hold."""

    def __init__(self, organization_id: object) -> None:
        super().__init__(f"No organization with id {organization_id} exists on this deployment")


class HostedProviderUnsafeApiBaseError(TenancyValidationError):
    """An ``api_base`` the SSRF gate refused; the message is that gate's own."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


class WorkspaceHostedProviderNotFoundError(TenancyNotFoundError):
    """A hosted provider the workspace's organization may not use, or that does not exist.

    The two are one answer, so a name restricted to another organization reads
    exactly like one that was never configured.
    """

    def __init__(self, provider: str) -> None:
        super().__init__(f"Hosted provider '{provider}' not found")


class WorkspaceHostedModelsInvalidError(TenancyValidationError):
    """A model list a workspace cannot store for a hosted provider: empty, or naming models it does not serve."""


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
    "HostedProviderInvalidNameError",
    "HostedProviderKeyRequiredError",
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
    "WorkspaceHostedProviderNotFoundError",
    "WorkspaceProviderKeyOverrideConflictError",
]


class PlatformUnreachableError(TenancyError):
    """otari.ai did not give a usable answer when asked to start a connection."""

    status_code = 503

    def __init__(self) -> None:
        super().__init__("otari.ai gave no usable answer to a connect request")
