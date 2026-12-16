"""A claim is inert until a TXT record at the apex proves control; only proving is exclusive, and an
expired proof fails closed.
"""

import secrets
import uuid
from datetime import UTC, datetime
from typing import Protocol, cast

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.database import release_session
from gateway.core.email_domains import (
    email_domain,
    is_public_email_domain,
    is_registrable_domain,
    normalized_domain,
)
from gateway.exceptions.organizations_exceptions import (
    OrganizationDomainAlreadyClaimedError,
    OrganizationDomainClaimedHereError,
    OrganizationDomainNotFoundError,
    OrganizationDomainNotVerifiedError,
    PublicEmailDomainError,
    TooManyOrganizationDomainsError,
    UnregistrableDomainError,
)
from gateway.log_config import logger
from gateway.models.tenancy import (
    DOMAIN_PROOF_TTL,
    DOMAIN_VERIFICATION_TXT_PREFIX,
    MAX_ORGANIZATION_DOMAINS,
    MEMBERSHIP_GRANTED_BY_DOMAIN,
    MembershipGrant,
    OrganizationDomain,
    OrganizationDomainCreateRequest,
    OrganizationDomainPublic,
    OrganizationDomainRole,
    OrganizationDomainsPublic,
    OrganizationDomainUpdateRequest,
    OrganizationMember,
    User,
)
from gateway.repositories.tenancy.organization_domain_repository import OrganizationDomainRepository
from gateway.services.tenancy.domain_verification import resolve_txt_records
from gateway.services.tenancy.organization_service import OrganizationService

# The token is the whole secret and is world-readable in DNS, so it must be unguessable rather than
# merely unique.
_VERIFICATION_TOKEN_BYTES = 24


class ProvenDomainClaims(Protocol):
    async def get_verified_by_domain(self, domain: str) -> OrganizationDomain | None: ...


class AdmittedMemberships(Protocol):
    async def get_by_organization_and_user(
        self, organization_id: uuid.UUID, user_id: uuid.UUID
    ) -> OrganizationMember | None: ...

    async def add_if_absent(
        self,
        *,
        organization_id: uuid.UUID,
        user_id: uuid.UUID,
        role: str,
        granted_through: MembershipGrant,
    ) -> tuple[OrganizationMember, bool]: ...


class DefaultWorkspaceGrant(Protocol):
    async def grant_default_workspace(
        self, *, user_id: uuid.UUID, organization_id: uuid.UUID, role: OrganizationDomainRole
    ) -> None: ...


class DomainAutoJoinListener:
    """Its collaborators are narrow protocols because this is the one path that grants access
    without a person deciding, so what it may reach is stated in the types.
    """

    def __init__(
        self,
        domains: ProvenDomainClaims,
        members: AdmittedMemberships,
        workspaces: DefaultWorkspaceGrant,
    ) -> None:
        self.domains = domains
        self.members = members
        self.workspaces = workspaces

    async def account_signed_in(self, account: User) -> None:
        await self.join(account)

    async def join(self, user: User) -> OrganizationMember | None:
        """Grants access without a person deciding, so unverified addresses and disabled, unproven
        or expired claims are skipped.
        """
        # Auto-join needs an address the person proved, or an organization's own word for an address
        # could admit them to a domain any organization could claim.
        if user.email is None or user.email_proven_at is None:
            return None

        domain = email_domain(user.email)
        if domain is None:
            return None

        claim = await self.domains.get_verified_by_domain(domain)
        # Fails closed: the domain may have changed hands since, and the cost of being wrong is
        # admitting a stranger to a tenant.
        if claim is None or not claim.enabled or claim.proof_expired(now=datetime.now(UTC)):
            return None

        existing = await self.members.get_by_organization_and_user(claim.organization_id, user.id)
        if existing is not None:
            return existing

        membership, created = await self.members.add_if_absent(
            organization_id=claim.organization_id,
            user_id=user.id,
            role=claim.default_role,
            granted_through=MEMBERSHIP_GRANTED_BY_DOMAIN,
        )
        if created:
            await self.workspaces.grant_default_workspace(
                user_id=user.id,
                organization_id=claim.organization_id,
                # The column is a plain string; every writer validates it against this Literal
                # first.
                role=cast(OrganizationDomainRole, claim.default_role),
            )
            logger.info(
                "Identity %s auto-joined organization %s as %s by email domain %s",
                user.id,
                claim.organization_id,
                claim.default_role,
                domain,
            )
        return membership


class VerifiedDomainLookup:
    def __init__(self, domains: OrganizationDomainRepository) -> None:
        self._domains = domains

    async def get_verified_by_domain(self, domain: str) -> OrganizationDomain | None:
        return await self._domains.get_verified_by_domain(domain)


class OrganizationDomainService:
    def __init__(self, db: AsyncSession):
        self.db = db
        self.domains = OrganizationDomainRepository(db)
        self.organizations = OrganizationService(db, membership_listener=None)

    async def list_domains_for_user(self, *, user: User) -> OrganizationDomainsPublic:
        """The verification token in the record completes a claim, so listing is owners and admins
        only.
        """
        organization = await self.organizations.get_active_organization_for_user(user)
        await self.organizations.require_active_organization_management_access(user=user, organization=organization)

        rows = await self.domains.list_by_organization(organization.id)
        return OrganizationDomainsPublic(data=[self._to_public(row) for row in rows], count=len(rows))

    async def create_domain_for_user(
        self,
        *,
        user: User,
        request: OrganizationDomainCreateRequest,
    ) -> OrganizationDomainPublic:
        organization = await self.organizations.get_active_organization_for_user(user)
        await self.organizations.require_active_organization_management_access(user=user, organization=organization)

        domain = self._validated_claim(request.domain)

        if await self.domains.get_by_domain_and_organization(domain, organization.id) is not None:
            raise OrganizationDomainClaimedHereError(domain)
        # Count and insert are not serialized, so concurrent creates can overshoot the ceiling by
        # the requests in flight; accepted.
        if await self.domains.count_for_organization(organization.id) >= MAX_ORGANIZATION_DOMAINS:
            raise TooManyOrganizationDomainsError(MAX_ORGANIZATION_DOMAINS)

        row = await self.domains.create_domain(
            organization_id=organization.id,
            domain=domain,
            default_role=request.default_role,
            enabled=request.enabled,
            verification_token=secrets.token_hex(_VERIFICATION_TOKEN_BYTES),
        )
        await self.db.commit()
        await self.db.refresh(row)
        return self._to_public(row)

    async def update_domain_for_user(
        self,
        *,
        user: User,
        organization_domain_id: uuid.UUID,
        request: OrganizationDomainUpdateRequest,
    ) -> OrganizationDomainPublic:
        """Neither the domain nor the verification state is editable: a new domain needs its own
        proof, and setting ``verified_at`` directly would make the DNS check optional.
        """
        organization = await self.organizations.get_active_organization_for_user(user)
        await self.organizations.require_active_organization_management_access(user=user, organization=organization)

        row = await self._require_domain(organization_domain_id, organization.id)

        # Both columns are NOT NULL, so an explicit null is dropped like an unset field instead of
        # failing on the constraint.
        update_data = {key: value for key, value in request.model_dump(exclude_unset=True).items() if value is not None}
        updated = await self.domains.update_domain(row, update_data)
        await self.db.commit()
        await self.db.refresh(updated)
        return self._to_public(updated)

    async def verify_domain_for_user(
        self,
        *,
        user: User,
        organization_domain_id: uuid.UUID,
    ) -> OrganizationDomainPublic:
        """Idempotent while the proof is fresh; a previous holder whose proof aged out is demoted so
        the partial unique index admits the new proof.
        """
        organization = await self.organizations.get_active_organization_for_user(user)
        await self.organizations.require_active_organization_management_access(user=user, organization=organization)

        row = await self._require_domain(organization_domain_id, organization.id)
        if not row.proof_expired(now=datetime.now(UTC)):
            return self._to_public(row)

        domain = row.domain
        expected = f"{DOMAIN_VERIFICATION_TXT_PREFIX}{row.verification_token}"

        # Releases the connection before DNS so the pool does not cap concurrent DNS work.
        # Everything read above is re-read below because state can change during the lookup.
        await release_session(self.db)
        found = await resolve_txt_records(domain)
        if expected not in found:
            raise OrganizationDomainNotVerifiedError(domain)

        # A 404 here means another organization proved the domain during the lookup and displaced
        # this row.
        row = await self._require_domain(organization_domain_id, organization.id)
        now = datetime.now(UTC)
        if not row.proof_expired(now=now):
            return self._to_public(row)

        holder = await self.domains.get_verified_by_domain(domain)
        if holder is not None and holder.id != row.id:
            if not holder.proof_expired(now=now):
                raise OrganizationDomainAlreadyClaimedError(domain)
            # Demoted rather than deleted: the row stays on its organization's page to re-verify or
            # remove.
            await self.domains.clear_verification(holder)

        try:
            # The savepoint keeps the partial unique index's refusal of the losing organization from
            # poisoning the whole transaction.
            async with self.db.begin_nested():
                verified = await self.domains.mark_verified(row, verified_at=now)
        except IntegrityError as exc:
            raise OrganizationDomainAlreadyClaimedError(domain) from exc

        await self.db.commit()
        await self.db.refresh(verified)
        return self._to_public(verified)

    async def delete_domain_for_user(self, *, user: User, organization_domain_id: uuid.UUID) -> None:
        """Memberships auto-join already created are left alone: those people are colleagues now,
        not artifacts of the claim.
        """
        organization = await self.organizations.get_active_organization_for_user(user)
        await self.organizations.require_active_organization_management_access(user=user, organization=organization)

        row = await self._require_domain(organization_domain_id, organization.id)
        await self.domains.delete_domain(row)
        await self.db.commit()

    async def _require_domain(
        self,
        organization_domain_id: uuid.UUID,
        organization_id: uuid.UUID,
    ) -> OrganizationDomain:
        row = await self.domains.get_by_id_and_organization(organization_domain_id, organization_id)
        if row is None:
            raise OrganizationDomainNotFoundError(organization_domain_id)
        return row

    @staticmethod
    def _validated_claim(raw_domain: str) -> str:
        domain = normalized_domain(raw_domain)
        if not is_registrable_domain(domain):
            raise UnregistrableDomainError(raw_domain)
        if is_public_email_domain(domain):
            raise PublicEmailDomainError(domain)
        return domain

    @staticmethod
    def _to_public(row: OrganizationDomain) -> OrganizationDomainPublic:
        """Built field by field because ``verification_token`` must never reach the public schema,
        and ``model_validate`` with ``from_attributes`` would copy it.
        """
        return OrganizationDomainPublic(
            id=row.id,
            organization_id=row.organization_id,
            domain=row.domain,
            default_role=row.default_role,
            enabled=row.enabled,
            verification_record=row.verification_record,
            verified_at=row.verified_at,
            proof_expires_at=None if row.verified_at is None else row.verified_at + DOMAIN_PROOF_TTL,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )


__all__ = ["DomainAutoJoinListener", "OrganizationDomainService", "VerifiedDomainLookup"]
