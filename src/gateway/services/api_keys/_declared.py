import uuid
from collections.abc import Callable, Collection
from typing import Any

from gateway.auth.models import hash_key, key_suffix
from gateway.core.settings.api_keys import ApiKeyConfig
from gateway.exceptions.api_keys_exceptions import DeclaredKeySecretInUseError
from gateway.models.api_keys import APIKey, DisabledReason
from gateway.repositories.api_keys import ApiKeyRepository


async def apply_declared_key(
    keys: ApiKeyRepository,
    config_name: str,
    spec: ApiKeyConfig,
    *,
    owner: str,
    declared_names: Collection[str],
    end_user_budget_ids: list[str] | None,
    workspace_id: uuid.UUID,
    fingerprint: Callable[[str], str],
) -> tuple[str, bool]:
    """An entry whose ``declared_digest`` matches is left alone, so a change made through the API
    survives a restart.
    """
    secret = spec.secret.get_secret_value()
    key_hash = hash_key(secret)

    digest = spec.declaration_digest()
    key = await keys.get_by_config_name(config_name)
    if key is not None and key.declared_digest == digest:
        return key.id, False
    if key is None:
        holder = await keys.get_by_hash(key_hash)
        if holder is not None and holder.config_name is not None and holder.config_name in declared_names:
            raise DeclaredKeySecretInUseError(config_name)
        if holder is None and await keys.add_declared_if_absent(
            config_name=config_name,
            workspace_id=workspace_id,
            user_id=owner,
            key_hash=key_hash,
            key_prefix=fingerprint(secret),
            key_suffix=key_suffix(secret),
        ):
            key = await keys.get_by_config_name(config_name)
        else:
            # Adopted, or inserted by another replica first: either way the row is there now.
            key = await keys.get_by_config_name(config_name) or await keys.get_by_hash(key_hash)
        if key is None:
            raise RuntimeError("A declared key's insert conflicted with a row that is not there")

    changes: dict[str, Any] = {
        "config_name": config_name,
        "key_name": spec.key_name or config_name,
        "user_id": owner,
        "is_active": True,
        "is_service_key": spec.is_service_key,
        "end_user_budget_id": spec.end_user_budget_id,
        "end_user_budget_ids": end_user_budget_ids,
        "max_end_users": spec.max_end_users,
        "exclude_from_budget": spec.exclude_from_budget,
        "reject_user_mismatch": spec.reject_user_mismatch,
        "scopes": spec.held_scopes(),
        "declared_digest": digest,
    }
    if key.key_hash != key_hash:
        holder = await keys.get_by_hash(key_hash)
        if holder is not None and holder.id != key.id:
            raise DeclaredKeySecretInUseError(config_name)
        changes |= {
            "key_hash": key_hash,
            "key_prefix": fingerprint(secret),
            "key_suffix": key_suffix(secret),
            "last_used_at": None,
        }
    if key.disabled_reason is DisabledReason.REVOKED and key.key_hash == key_hash:
        # A revoked secret stays off, and the row keeps the reason no caller may clear.
        changes.pop("is_active")
    else:
        changes["disabled_reason"] = None
    key = await keys.update(key, changes)
    return key.id, True


async def declared_key_to_write(keys: ApiKeyRepository, config_name: str, spec: ApiKeyConfig) -> APIKey | None:
    key = await keys.get_by_config_name(config_name)
    if key is not None:
        return None if key.declared_digest == spec.declaration_digest() else key
    return await keys.get_by_hash(hash_key(spec.secret.get_secret_value()))
