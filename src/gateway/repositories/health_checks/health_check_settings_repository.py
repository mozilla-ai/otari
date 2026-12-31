from datetime import datetime

from sqlalchemy import or_, update
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.core.sql import insert_ignoring_duplicates
from gateway.core.unit_of_work import UnitOfWork
from gateway.models.health_checks import SETTINGS_ROW_ID, HealthCheckSettings
from gateway.repositories.base_repository import BaseRepository
from gateway.schemas.health_checks import HealthCheckSettingsUpdate


class HealthCheckSettingsRepository(
    BaseRepository[HealthCheckSettings, HealthCheckSettingsUpdate, HealthCheckSettingsUpdate]
):
    def __init__(self, db: AsyncSession | UnitOfWork):
        super().__init__(db, HealthCheckSettings)

    async def get_or_create(self) -> HealthCheckSettings:
        row = await self.db.get(HealthCheckSettings, SETTINGS_ROW_ID, populate_existing=True)
        if row is None:
            await insert_ignoring_duplicates(
                self.db,
                [HealthCheckSettings(id=SETTINGS_ROW_ID)],
                conflict=[HealthCheckSettings.id],
                returning=HealthCheckSettings.id,
            )
            row = await self.db.get(HealthCheckSettings, SETTINGS_ROW_ID, populate_existing=True)
            if row is None:
                raise LookupError("the health check settings row is missing after its insert")
        return row

    async def claim_due_run(self, now: datetime, next_run_at: datetime) -> int | None:
        """One statement, so of two replicas polling at once only one sees its update match the row."""
        result = await self.db.execute(
            update(HealthCheckSettings)
            .where(
                HealthCheckSettings.id == SETTINGS_ROW_ID,
                or_(
                    HealthCheckSettings.run_requested.is_(True),
                    HealthCheckSettings.schedule_enabled.is_(True)
                    & or_(HealthCheckSettings.next_run_at.is_(None), HealthCheckSettings.next_run_at <= now),
                ),
            )
            .values(
                next_run_at=next_run_at,
                run_requested=False,
                runs_started=HealthCheckSettings.runs_started + 1,
            )
            .returning(HealthCheckSettings.runs_started)
            .execution_options(synchronize_session=False)
        )
        return result.scalar_one_or_none()

    async def give_back_run(self, number: int, *, claimed: datetime, due: datetime | None, requested: bool) -> None:
        """Undoes ``claim_due_run``. Each part is conditional, so a schedule changed, a run asked for
        or a run claimed since is kept.
        """
        settings = update(HealthCheckSettings).where(HealthCheckSettings.id == SETTINGS_ROW_ID)
        changes = [
            settings.where(HealthCheckSettings.runs_started == number).values(runs_started=number - 1),
            settings.where(HealthCheckSettings.next_run_at == claimed).values(next_run_at=due),
        ]
        if requested:
            changes.append(settings.values(run_requested=True))
        for change in changes:
            await self.db.execute(change.execution_options(synchronize_session=False))
