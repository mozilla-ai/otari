"""Which providers the country a request comes from, and the country its account is in, may reach."""

from collections.abc import Collection

from gateway.core.config import PROVIDER_TYPE_ALIASES, GatewayConfig
from gateway.core.error_codes import COUNTRY_NOT_SUPPORTED, IP_CONSENT_REQUIRED
from gateway.ports.model_provider_port import HostedCredential
from gateway.services.providers._hosted_name_index import hosted_implementation
from gateway.types.country_gate import CountryGate


def provider_vendor(config: GatewayConfig, instance: str) -> str | None:
    """The provider type serving ``instance``, or None for a server that only speaks a vendor's protocol.

    An instance declared ``openai-compatible`` is a self-hosted vLLM or Ollama
    server, not OpenAI, so no vendor's list applies to it. An instance with no
    ``provider_type`` is named for its provider, as a bare provider name is.
    """
    entry = config.providers.get(instance)
    if isinstance(entry, dict):
        declared = entry.get("provider_type")
        if not isinstance(declared, str) or not declared:
            return instance
        return None if declared in PROVIDER_TYPE_ALIASES else declared
    return hosted_implementation(instance) or instance


def provider_countries(config: GatewayConfig, instance: str) -> Collection[str] | None:
    """The countries ``provider_supported_countries`` lets reach ``instance``, or None for every country."""
    vendor = provider_vendor(config, instance)
    return config.provider_supported_countries.get(vendor) if vendor is not None else None


def closed_provider(config: GatewayConfig, gate: CountryGate, instance: str) -> str | None:
    """What ``instance``'s provider type's list leaves out of this request, for an operator, or None when served."""
    return gate.closed_to(provider_countries(config, instance))


class CountryNotServedError(Exception):
    """The provider that would serve a request does not serve it, as ``gate`` reads it.

    Either the provider does not serve the request's country, or ``ip_consent`` says it needs the person making
    the request to agree to the deployment storing their IP address and they have not. ``closed`` names what
    decided, for an operator, as ``CountryGate.closed_to`` words it; a caller is answered with ``refusal_detail``.
    """

    def __init__(self, gate: CountryGate, closed: str, *, under: str, ip_consent: bool = False) -> None:
        super().__init__(f"{under} closes to {closed}")
        self.gate = gate
        self.closed = closed
        self.ip_consent = ip_consent

    @property
    def error_code(self) -> str:
        """The ``Otari-Error-Code`` a caller is answered with."""
        return IP_CONSENT_REQUIRED if self.ip_consent else COUNTRY_NOT_SUPPORTED

    def refusal_detail(self, selector: str, *, noun: str = "Model") -> str:
        """The caller-facing reason ``selector`` is refused; ``noun`` says what it names."""
        if self.ip_consent:
            return (
                f"{noun} '{selector}' needs your agreement that this deployment stores your IP address. "
                "You can agree on your account page."
            )
        return self.gate.refusal_detail(selector, noun=noun)


async def ensure_hosted_country(gate: CountryGate | None, credential: HostedCredential) -> HostedCredential:
    """The first of ``credential`` and its alternates whose own ``supported_countries`` admit the request.

    A provider with no regions has no alternates, so this refuses the request
    when the provider's own countries leave it out; None serves every country.
    The account's country, where the gate put its read off, is read at the
    first region with a list.

    Raises:
        CountryNotServedError: no region of the provider serves the request's country or its account's, or
            the provider needs IP consent the person making the request has not given.
    """
    if gate is None:
        return credential
    first_closed: str | None = None
    for candidate in credential.candidates():
        gate = await gate.for_list(candidate.supported_countries)
        closed = gate.closed_to(candidate.supported_countries)
        if closed is None:
            _ensure_ip_consent(
                gate, credential.upstream, under=f"ip_consent_providers for {credential.response_provider}"
            )
            return candidate
        first_closed = first_closed or closed
    assert first_closed is not None  # candidates() always yields the credential itself
    raise CountryNotServedError(gate, first_closed, under="the provider's supported_countries")


def _ensure_ip_consent(gate: CountryGate, provider_type: str, *, under: str) -> None:
    """Refuse ``provider_type`` where the gate closes it for the requester's missing IP consent.

    Checked after the countries, so a refusal for consent alone means consent is all the requester lacks.
    """
    if provider_type in gate.ip_consent_closes:
        raise CountryNotServedError(gate, "a requester without IP consent", under=under, ip_consent=True)


def ensure_provider_country(
    config: GatewayConfig,
    gate: CountryGate | None,
    instance: str,
    provider_type: str | None = None,
    *,
    type_decides: bool = False,
) -> None:
    """Refuse a request ``instance``'s provider type does not serve under ``provider_supported_countries``.

    Also refuse one whose requester has not given the IP consent ``ip_consent_providers`` needs for the type.

    ``provider_type`` is the type the selector resolved to. It decides for an instance ``providers`` does not
    declare, such as an organization key named by its slug, whose name ``provider_vendor`` would read as a type.
    ``type_decides`` makes it decide even for a name ``providers`` declares, as for a decision provider, whose
    names are a namespace of their own.

    Raises:
        CountryNotServedError: the type lists countries and the request's or its account's is not one of them,
            or the type needs IP consent the requester has not given.
    """
    if gate is None:
        return
    vendor = (
        provider_type
        if provider_type is not None and (type_decides or instance not in config.providers)
        else provider_vendor(config, instance)
    )
    closed = gate.closed_to(config.provider_supported_countries.get(vendor) if vendor is not None else None)
    if closed is not None:
        raise CountryNotServedError(gate, closed, under=f"provider_supported_countries for {instance}")
    if vendor is not None:
        _ensure_ip_consent(gate, vendor, under=f"ip_consent_providers for {instance}")
