from dataclasses import dataclass
from typing import Self

from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.unit_of_work import UnitOfWork
from gateway.repositories.account_import.account_import_item_repository import AccountImportItemRepository
from gateway.repositories.account_import.account_import_run_repository import AccountImportRunRepository


@dataclass(frozen=True)
class AccountImportRepositories:
    """The account-import domain's repositories, all on one Unit of Work."""

    runs: AccountImportRunRepository
    items: AccountImportItemRepository

    @classmethod
    def on(cls, uow: AsyncSession | UnitOfWork) -> Self:
        """Build every repository on this Unit of Work."""
        return cls(runs=AccountImportRunRepository(uow), items=AccountImportItemRepository(uow))
