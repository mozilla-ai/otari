"""The flag is read from the stored row on every sign-in so it holds on every replica; only new
sessions are refused.
"""

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.models.platform import RuntimeSetting

MAINTENANCE_MODE_KEY = "maintenance_mode"

_TRUE = "true"
_FALSE = "false"


async def is_maintenance_mode(session: AsyncSession) -> bool:
    """Reads the stored row, not a cache, so the freeze holds on every replica at once; an absent
    row means not frozen.
    """
    value = (
        await session.execute(select(RuntimeSetting.value).where(RuntimeSetting.key == MAINTENANCE_MODE_KEY))
    ).scalar_one_or_none()
    return value == _TRUE


async def stage_maintenance_mode(session: AsyncSession, *, enabled: bool) -> None:
    row = await session.get(RuntimeSetting, MAINTENANCE_MODE_KEY)
    serialized = _TRUE if enabled else _FALSE
    if row is None:
        session.add(RuntimeSetting(key=MAINTENANCE_MODE_KEY, value=serialized))
    else:
        row.value = serialized
