import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError

from gateway.core.unit_of_work import UnitOfWork
from gateway.models.catalog import ServedModel
from gateway.repositories.base_repository import BaseRepository


class ServedModelRepository(BaseRepository[ServedModel, BaseModel, BaseModel]):
    def __init__(self, uow: UnitOfWork):
        super().__init__(uow, ServedModel)

    async def list_all(self) -> Sequence[ServedModel]:
        return (await self.db.execute(select(ServedModel))).scalars().all()

    async def replace(
        self,
        provider: str,
        models: Mapping[str, Mapping[str, Any]],
        *,
        organization_id: uuid.UUID | None = None,
        org_provider_key_id: uuid.UUID | None = None,
    ) -> None:
        """Two workers can record the same listing at once; the loser rolls back its own SAVEPOINT
        and keeps the winner's rows.
        """
        owned = (
            ServedModel.org_provider_key_id == org_provider_key_id
            if org_provider_key_id is not None
            else (ServedModel.provider == provider) & ServedModel.org_provider_key_id.is_(None)
        )
        try:
            async with self.db.begin_nested():
                await self.db.execute(delete(ServedModel).where(owned))
                self.db.add_all(
                    ServedModel(
                        provider=provider,
                        model=model,
                        organization_id=organization_id,
                        org_provider_key_id=org_provider_key_id,
                        **values,
                    )
                    for model, values in models.items()
                )
        except IntegrityError:
            pass
