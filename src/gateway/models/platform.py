from datetime import UTC, datetime

from sqlalchemy import DateTime
from sqlalchemy.orm import Mapped, mapped_column

from gateway.models.base import Base

# The ``RuntimeSetting.key`` naming the deployment's bootstrap operator. Deliberately not a
# SETTABLE_KEY, so runtime_settings_service ignores it as it ignores the master-key hash and the
# dashboard-session marker.
BOOTSTRAP_IDENTITY_KEY = "tenancy_bootstrap_user_id"


class RuntimeSetting(Base):
    """A key that is present wins over the config-file/env value and is applied on startup. Stored
    as a string so the table can hold non-boolean settings later.
    """

    __tablename__ = "runtime_settings"

    key: Mapped[str] = mapped_column(primary_key=True)
    value: Mapped[str] = mapped_column()
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )
