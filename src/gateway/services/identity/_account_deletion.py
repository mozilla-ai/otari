import uuid
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Protocol

from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.identity_exceptions import (
    AccountDeletionPasswordRequiredError,
    AccountDeletionUnconfirmedError,
    AccountErasureFailedError,
    AccountStillCreatingError,
    BootstrapOperatorProtectedError,
    CurrentPasswordIncorrectError,
)
from gateway.exceptions.organizations_exceptions import AccountDeletionMembershipsChangedError
from gateway.log_config import logger
from gateway.models.tenancy import User
from gateway.ports.telemetry_storage_port import TelemetryStoragePort
from gateway.repositories.identity import IdentityRepositories
from gateway.services.api_keys import ApiKeyService
from gateway.services.files import FileService
from gateway.services.organizations import AccountRelease, ReleasedOrganizations, UserAccess
from gateway.services.password_service import verify_password_async
from gateway.services.traces import TraceService, TraceWriter
from gateway.services.usage_and_telemetry import UsageService

_ERASURE_ATTEMPTS = 3


class _LateEndUsersError(Exception):
    def __init__(self, user_ids: list[str]) -> None:
        super().__init__()
        self.user_ids = user_ids


class _LateRecordsError(Exception): ...


class OrganizationSecrets(Protocol):
    async def forget_secrets(
        self, organization_ids: Collection[uuid.UUID], workspace_ids: Collection[uuid.UUID]
    ) -> None: ...


class CreatedRecords(Protocol):
    async def forget_creators(self, user_ids: Collection[str], file_ids: Collection[str]) -> None: ...

    async def has_creator(self, user_ids: Collection[str]) -> bool: ...


@dataclass(frozen=True)
class DeletedAccount:
    id: uuid.UUID
    email: str | None


class AccountDeletionService:
    def __init__(
        self,
        uow: UnitOfWork,
        repositories: IdentityRepositories,
        *,
        bootstrap_operator_id: uuid.UUID | None,
        organizations: AccountRelease,
        users: UserAccess,
        keys: ApiKeyService,
        usage: UsageService,
        files: FileService | None,
        traces: TraceService,
        trace_writer: TraceWriter | None,
        telemetry: TelemetryStoragePort,
        secrets: Sequence[OrganizationSecrets],
        created: CreatedRecords,
    ) -> None:
        self._uow = uow
        self._identities = repositories.users
        self._erased = repositories.erased_accounts
        self._bootstrap_operator_id = bootstrap_operator_id
        self._organizations = organizations
        self._users = users
        self._keys = keys
        self._usage = usage
        self._files = files
        self._traces = traces
        self._trace_writer = trace_writer
        self._telemetry = telemetry
        self._secrets = secrets
        self._created = created

    async def delete(self, account: User, *, confirm_email: str, current_password: str | None) -> DeletedAccount:
        if self._bootstrap_operator_id == account.id:
            raise BootstrapOperatorProtectedError("The deployment's bootstrap operator cannot delete its account")
        if account.email is None or confirm_email.strip().lower() != account.email.strip().lower():
            raise AccountDeletionUnconfirmedError
        if account.hashed_password is not None:
            if current_password is None:
                raise AccountDeletionPasswordRequiredError
            if not await verify_password_async(current_password, account.hashed_password):
                raise CurrentPasswordIncorrectError

        # Read now: a retried transaction rolls back, which expires the account's loaded attributes.
        account_id, email = account.id, account.email
        async with self._uow:
            await self._refuse_bootstrap_operator(account_id)
            await self._organizations.ensure_releasable(account_id)
            pending = await self._users.lock_with_end_users(str(account_id))
        erased: set[str] = set()
        for attempt in range(_ERASURE_ATTEMPTS):
            # Erased before the transaction because telemetry may live out of process and cannot be
            # atomic; a failure leaves the account to retry on.
            await self._erase_records(sorted(set(pending) - erased))
            erased.update(pending)
            try:
                released = await self._delete_rows(account_id, email, erased)
            except _LateEndUsersError as late:
                pending = late.user_ids
                continue
            except _LateRecordsError:
                if attempt == _ERASURE_ATTEMPTS - 1:
                    raise AccountStillCreatingError from None
                continue
            except AccountDeletionMembershipsChangedError:
                if attempt == _ERASURE_ATTEMPTS - 1:
                    raise
                continue
            break
        else:
            logger.error("Account deletion gave up after %d attempts: new end users kept appearing", _ERASURE_ATTEMPTS)
            raise AccountErasureFailedError
        logger.warning(
            "Account deleted at its owner's request: account=%s organizations_released=%d",
            account_id,
            len(released.organization_ids),
        )
        return DeletedAccount(id=account_id, email=email)

    async def _delete_rows(self, identity_id: uuid.UUID, email: str, erased: set[str]) -> ReleasedOrganizations:
        async with self._uow:
            organization_ids = await self._organizations.lock_memberships(identity_id)
            # Organization writers take identity before workspace; issuance takes both before billing and keys.
            identity = await self._identities.get_locked(identity_id)
            await self._organizations.lock_workspaces(organization_ids)
            await self._refuse_bootstrap_operator(identity_id)
            released = await self._organizations.release(identity_id, locked_organization_ids=organization_ids)
            await self._keys.revoke_in_workspaces(released.workspace_ids)
            for store in self._secrets:
                await store.forget_secrets(released.organization_ids, released.workspace_ids)
            await self._organizations.withdraw_invitations(email)
            # Before the user is locked, so a write holding one of these records cannot take the two
            # locks in the other order.
            owned = await self._files.lock_owned(erased) if self._files is not None else []
            await self._created.forget_creators(erased, owned)
            locked_ids = await self._users.lock_with_end_users(str(identity_id))
            if not erased.issuperset(locked_ids):
                raise _LateEndUsersError(locked_ids)
            if await self._created.has_creator(locked_ids):
                raise _LateRecordsError
            if locked_ids:
                tombstone_id = await self._users.add_tombstone()
                await self._usage.reassign_owner(locked_ids, tombstone_id)
                if self._files is not None:
                    await self._files.release_owned(locked_ids, tombstone_id)
                await self._users.remove(locked_ids)
            if identity is not None:
                await self._identities.delete(identity)
            await self._erased.add(identity_id)
        return released

    async def _refuse_bootstrap_operator(self, identity_id: uuid.UUID) -> None:
        if await self._organizations.is_bootstrap_operator(identity_id):
            raise BootstrapOperatorProtectedError("The deployment's bootstrap operator cannot delete its account")

    async def _erase_records(self, user_ids: list[str]) -> None:
        for user_id in user_ids:
            try:
                await self._telemetry.purge_user(user_id=user_id)
            except Exception as exc:
                logger.error("Telemetry erasure failed for user %s: %s", user_id, type(exc).__name__)
                raise AccountErasureFailedError from None
            # The writer stops writing the user's traces first, or it would write some after the purge.
            if self._trace_writer is not None:
                await self._trace_writer.erase_user(user_id)
            try:
                await self._traces.purge_user(user_id)
            except Exception as exc:
                logger.error("Trace erasure failed for user %s: %s", user_id, type(exc).__name__)
                raise AccountErasureFailedError from None
