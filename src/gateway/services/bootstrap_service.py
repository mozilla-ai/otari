import uuid

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from gateway.auth import hash_key, key_suffix
from gateway.core.config import GatewayConfig
from gateway.log_config import log_secret
from gateway.models.api_keys import APIKey
from gateway.ports.api_key_format_port import ApiKeyFormatPort
from gateway.repositories.users_repository import get_or_create_default_user
from gateway.services.workspace_scope import default_workspace_id
from gateway.types.key_scope import KeyScopeSet


async def bootstrap_first_api_key(config: GatewayConfig, db: AsyncSession, key_format: ApiKeyFormatPort) -> None:
    """Not run where the gateway generated its own master key unless ``bootstrap_api_key`` was set:
    that deployment starts from the setup link.
    """

    if not config.bootstrap_api_key:
        return
    if not config.master_key and "bootstrap_api_key" not in config.model_fields_set:
        return

    existing_key = (await db.execute(select(APIKey.id).limit(1))).scalar_one_or_none()
    if existing_key:
        return

    api_key = key_format.mint()
    key_id = str(uuid.uuid4())

    user = await get_or_create_default_user(db)

    db_key = APIKey(
        id=key_id,
        workspace_id=await default_workspace_id(db),
        key_hash=hash_key(api_key),
        key_prefix=key_format.fingerprint(api_key),
        key_suffix=key_suffix(api_key),
        key_name="bootstrap",
        user_id=user.user_id,
        scopes=KeyScopeSet.unscoped(is_service_key=False),
        metadata_={"bootstrap": True},
    )
    db.add(db_key)

    try:
        await db.commit()
    except SQLAlchemyError:
        await db.rollback()
        raise

    log_secret(
        (
            "No API keys found, so created a 'bootstrap' API key to make the first request with; "
            "set bootstrap_api_key to false (OTARI_BOOTSTRAP_API_KEY=false) to skip it. Save this key now:"
        ),
        api_key,
    )
