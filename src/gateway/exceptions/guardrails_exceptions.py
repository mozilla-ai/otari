from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException, status

from gateway.core.error_codes import GUARDRAIL_VIOLATION, error_headers
from gateway.exceptions import TenancyConflictError, TenancyError, TenancyNotFoundError, TenancyValidationError

if TYPE_CHECKING:
    from any_llm.types.completion import CompletionUsage


class OrganizationGuardrailNotFoundError(TenancyNotFoundError):
    def __init__(self, guardrail_id: object):
        super().__init__(f"Organization guardrail {guardrail_id} not found")


class OrganizationGuardrailAlreadyExistsError(TenancyConflictError):
    """One row per profile, not per nickname: the effective guardrail set on the request path is
    keyed by profile, so a second row of the same profile could never run.
    """

    def __init__(self, profile: object):
        super().__init__(f"This organization already configures the guardrail profile '{profile}'")


class OrganizationGuardrailScopeConflictError(TenancyValidationError):
    """The flag wins at resolve time, so storing both keeps a list that never decides; an update can
    set only one half, so the rule lives here as well as in the create model.
    """

    def __init__(self) -> None:
        super().__init__("workspace_ids must be empty when applies_to_all_workspaces is true")


class OrganizationGuardrailCredentialNeedsUrlError(TenancyValidationError):
    """Without a ``url`` the credential goes to the deployment's ``guardrails_url``, which may be
    plain ``http://``.
    """

    def __init__(self) -> None:
        super().__init__(
            "A guardrail credential requires the entry to name its own https url; "
            "the deployment's guardrails_url is not necessarily encrypted"
        )


class OrganizationGuardrailArgumentsNotDeclaredError(TenancyValidationError):
    """A mandate with no endpoint of its own uses the operator's guardrails service, which holds
    provider keys, so it sends only catalog-declared arguments.
    """

    def __init__(self, profile: str, refused: list[str]) -> None:
        super().__init__(
            f"Guardrail '{profile}' goes to this deployment's guardrails service, which takes only the "
            "validate_kwargs its catalog declares for the profile, and never model_id or system_prompt: "
            f"{', '.join(refused)} cannot be sent. Name a url of your own to send anything else."
        )


class OrganizationGuardrailCredentialRequiredError(TenancyValidationError):
    """The credential is write-only, so an admin never shown it must not have it sent to an endpoint
    they chose; any other ``url`` counts as elsewhere.
    """

    def __init__(self) -> None:
        super().__init__(
            "This change sends the guardrail's checks somewhere else, or changes what its stored secrets "
            "are sent with, so they are not kept. Enter the credential or the secret arguments again, or "
            "remove them."
        )


class OrganizationGuardrailUnsafeUrlError(TenancyValidationError):
    """Carries the reason from `services.url_safety.UnsafeURLError` verbatim (host and range it
    resolved into), since this surface is management-gated, not caller-supplied.
    """

    def __init__(self, reason: str):
        super().__init__(reason)


class OrganizationGuardrailArgumentsUnreadableError(TenancyValidationError):
    """An edit never overwrites ciphertext it cannot read, since dropping it would lose it for good
    on a replica with a wrong secret key.
    """

    def __init__(self) -> None:
        super().__init__(
            "This guardrail's stored arguments cannot be read with this gateway's secret key, so it cannot be "
            "tested with them, or moved to another endpoint, definition or profile. Check the gateway's secret "
            "key, or delete the guardrail and add it again."
        )


class OrganizationGuardrailCredentialUnreadableError(TenancyValidationError):
    """A test without the stored credential would not be the check a request runs."""

    def __init__(self) -> None:
        super().__init__(
            "This guardrail's stored credential cannot be read with this gateway's secret key, so it cannot be "
            "tested. Check the gateway's secret key, or enter the credential again."
        )


class OrganizationGuardrailKwargsUnreadableError(TenancyValidationError):
    """Taken literally, the mask would be stored as the value and sent to the guardrail."""

    def __init__(self) -> None:
        super().__init__(
            "A masked guardrail argument keeps the stored value, and there is none that can be read back. "
            "Enter the arguments in full."
        )


class OrganizationGuardrailLimitReachedError(TenancyValidationError):
    """Every mandated guardrail in scope is one more sequential call before the provider on every
    request the workspace sends, so the limit bounds latency.
    """

    def __init__(self, limit: int):
        super().__init__(f"This organization already configures the maximum of {limit} guardrails")


class OrganizationGuardrailSingleBackendError(TenancyValidationError):
    """``credential`` counts as naming an endpoint; the DB constraint raises an ``IntegrityError``
    reported as a profile collision, so this gives the answer.
    """

    def __init__(self) -> None:
        super().__init__(
            "A guardrail mandate names either its own endpoint or a definition for Otari to "
            "build, not both; clear one of them"
        )


class OrganizationGuardrailTestsItsDefinitionError(TenancyConflictError):
    def __init__(self) -> None:
        super().__init__("This mandate runs a guardrail you configured; test that guardrail instead")


class OrganizationGuardrailNoEndpointError(TenancyConflictError):
    def __init__(self) -> None:
        super().__init__(
            "This guardrail names no endpoint and the deployment has no guardrails URL, so there is "
            "nothing to test against"
        )


class OrganizationGuardrailCheckFailedError(TenancyError):
    status_code = status.HTTP_502_BAD_GATEWAY

    def __init__(self) -> None:
        super().__init__("The guardrail could not be evaluated. The reason is in the gateway's log.")


class OrganizationGuardrailDefinitionNotFoundError(TenancyNotFoundError):
    def __init__(self, definition_id: object):
        super().__init__(f"Organization guardrail definition {definition_id} not found")


class OrganizationGuardrailDefinitionAlreadyExistsError(TenancyConflictError):
    def __init__(self, name: object):
        super().__init__(f"This organization already defines a guardrail named '{name}'")


class OrganizationGuardrailDefinitionLimitReachedError(TenancyValidationError):
    """A separate ceiling from the mandates': each enabled definition is a built vendor client held
    in memory by every worker.
    """

    def __init__(self, limit: int):
        super().__init__(f"This organization already defines the maximum of {limit} guardrails")


class OrganizationGuardrailNotBuildableError(TenancyValidationError):
    def __init__(self, guardrail_name: object):
        super().__init__(
            f"'{guardrail_name}' is not a guardrail this deployment can run itself; "
            "the built-in guardrail catalog lists the ones it can"
        )


class OrganizationGuardrailNotDefinableError(TenancyValidationError):
    """A guardrail that takes no credential of its own bills whatever the deployment's environment
    holds, outside the budget the request reserved.
    """

    def __init__(self, guardrail_name: object):
        super().__init__(
            f"'{guardrail_name}' cannot be defined by an organization, because it would run on the "
            "deployment's own credentials with nothing metering it"
        )


class OrganizationGuardrailDefinitionArgumentsError(TenancyValidationError):
    """Carries the reason verbatim: every reason names a parameter, and this surface is management-
    gated rather than caller-supplied.
    """

    def __init__(self, reason: str):
        super().__init__(reason)


class OrganizationGuardrailDefinitionCredentialRequiredError(TenancyValidationError):
    """The credentials are write-only, so an admin never shown them must not have them sent to an
    address they chose.
    """

    def __init__(self) -> None:
        super().__init__(
            "This change edits the guardrail or its arguments, so its stored credentials are not kept. "
            "Enter them again."
        )


class OrganizationGuardrailDefinitionUnsafeUrlError(TenancyValidationError):
    """The reason names the host and range, not the URL, because an endpoint can carry a credential
    in its userinfo.
    """

    def __init__(self, argument: str, reason: str):
        super().__init__(f"'{argument}' is not an address this gateway may dial: {reason}")


class OrganizationGuardrailDefinitionNotRunningError(TenancyConflictError):
    def __init__(self) -> None:
        super().__init__(
            "This guardrail is not running here, so it cannot be tested. Its status says why; fix that and try again."
        )


class OrganizationGuardrailDefinitionCheckFailedError(TenancyError):
    """The message names neither the vendor's error nor its type, because a vendor library may echo
    the credentials into it.
    """

    status_code = status.HTTP_502_BAD_GATEWAY

    def __init__(self) -> None:
        super().__init__("The guardrail could not be evaluated. The reason is in the gateway's log.")


class OrganizationGuardrailDefinitionInUseError(TenancyConflictError):
    """The link is ``RESTRICT`` so dropping a definition cannot silently stop a guardrail running;
    without this check the database's refusal would reach the caller as a 500.
    """

    def __init__(self, profiles: list[str]):
        mandated = f" by {', '.join(profiles)}" if profiles else ""
        super().__init__(
            f"This guardrail definition is still mandated{mandated}; stop mandating it first, "
            "or set enabled to false to switch it off everywhere at once"
        )


class AnswerRefused(HTTPException):
    """``usage`` is what the provider reported for the answer; a streamed request bills it on its
    error path, a non-streamed one is billed before this is raised.
    """

    def __init__(self, detail: dict[str, Any]) -> None:
        super().__init__(status.HTTP_403_FORBIDDEN, detail=detail, headers=error_headers(GUARDRAIL_VIOLATION))
        self.usage: CompletionUsage | None = None


class RequestRefused(HTTPException):
    """An input guardrail in block mode refused the request before dispatch."""

    def __init__(self, detail: dict[str, Any], profiles: Sequence[str]) -> None:
        super().__init__(status.HTTP_403_FORBIDDEN, detail=detail, headers=error_headers(GUARDRAIL_VIOLATION))
        self.profiles = tuple(profiles)


__all__ = [
    "AnswerRefused",
    "OrganizationGuardrailAlreadyExistsError",
    "OrganizationGuardrailArgumentsNotDeclaredError",
    "OrganizationGuardrailCheckFailedError",
    "OrganizationGuardrailCredentialNeedsUrlError",
    "OrganizationGuardrailCredentialRequiredError",
    "OrganizationGuardrailCredentialUnreadableError",
    "OrganizationGuardrailDefinitionAlreadyExistsError",
    "OrganizationGuardrailDefinitionArgumentsError",
    "OrganizationGuardrailDefinitionCheckFailedError",
    "OrganizationGuardrailDefinitionCredentialRequiredError",
    "OrganizationGuardrailDefinitionInUseError",
    "OrganizationGuardrailDefinitionLimitReachedError",
    "OrganizationGuardrailDefinitionNotFoundError",
    "OrganizationGuardrailDefinitionNotRunningError",
    "OrganizationGuardrailDefinitionUnsafeUrlError",
    "OrganizationGuardrailKwargsUnreadableError",
    "OrganizationGuardrailLimitReachedError",
    "OrganizationGuardrailNoEndpointError",
    "OrganizationGuardrailNotBuildableError",
    "OrganizationGuardrailNotDefinableError",
    "OrganizationGuardrailNotFoundError",
    "OrganizationGuardrailScopeConflictError",
    "OrganizationGuardrailSingleBackendError",
    "OrganizationGuardrailTestsItsDefinitionError",
    "OrganizationGuardrailUnsafeUrlError",
    "RequestRefused",
]
