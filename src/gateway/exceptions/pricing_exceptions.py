from gateway.exceptions import TenancyConflictError, TenancyForbiddenError, TenancyNotFoundError


class OrganizationPricingNotFoundError(TenancyNotFoundError):
    """One status for "never existed" and "belongs to another organization", so a 404 does not tell
    one tenant which ids exist in another.
    """

    def __init__(self, pricing_id: object):
        super().__init__(f"Pricing override {pricing_id} not found")


class OrganizationPricingOverlapError(TenancyConflictError):
    """An override is a commitment for a period, so overlapping periods are refused with both named."""

    def __init__(self, model_key: str, existing_period: str):
        super().__init__(
            f"An override for '{model_key}' already covers part of that period ({existing_period}). "
            "Change this period, or edit the existing override instead."
        )


class OrganizationPricingManagedModelError(TenancyForbiddenError):
    """A deployment-paid model means the deployment pays upstream, so a tenant-set rate (especially
    zero) must not set its charge.
    """

    def __init__(self, model_key: str):
        super().__init__(
            f"'{model_key}' resolves on a credential this deployment, not your organization, supplies, "
            "so its rate is set on the deployment price list rather than per organization. An override "
            "applies to a model your organization supplies its own provider key for."
        )


class OrganizationPricingToolRateError(TenancyForbiddenError):
    """A search or fetch instance runs on the deployment's own key and code execution on its
    sandbox, so the rate is the operator's alone to set.
    """

    def __init__(self, kind: str, name: str):
        super().__init__(
            f"'{name}' is a {kind} tool this deployment runs on its own account, so only the deployment "
            "operator sets its rate."
        )


class OrganizationPricingOperatorRateError(TenancyForbiddenError):
    """The operator's rate prices the organization's requests on the deployment's own credential, so
    changing it is the operator's alone to do.
    """

    def __init__(self, model_key: str):
        super().__init__(
            f"The rate for '{model_key}' was set by the deployment operator, so only the operator can change it."
        )


__all__ = [
    "OrganizationPricingManagedModelError",
    "OrganizationPricingNotFoundError",
    "OrganizationPricingOperatorRateError",
    "OrganizationPricingOverlapError",
    "OrganizationPricingToolRateError",
]
