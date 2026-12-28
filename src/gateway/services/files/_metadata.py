from datetime import UTC, datetime, timedelta

from gateway.core.config import GatewayConfig


def expiry_for(config: GatewayConfig, now: datetime | None = None) -> datetime | None:
    if config.files_retention_hours is None:
        return None
    return (now or datetime.now(UTC)) + timedelta(hours=config.files_retention_hours)
