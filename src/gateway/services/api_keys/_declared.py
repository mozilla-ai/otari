"""Apply the API keys config.yml declares."""

import uuid
from collections.abc import Callable, Collection
from typing import Any

from gateway.auth.models import hash_key, key_suffix
from gateway.core.settings.api_keys import ApiKeyConfig
from gateway.exceptions.api_keys_exceptions import DeclaredKeySecretInUseError
from gateway.models.api_keys import APIKey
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
    """Create the key ``config_name`` or write the declared values over it, and return its id.

    Returns whether anything was written too. A key config.yml already wrote this
    same entry over (its ``declared_digest``) is left as it is, so a change made
    through the API since, such as deactivating it, survives the start.

    The key is found by its config name, or else adopted by its secret, which is
    how a key minted through the API comes under config.yml with its id, its end
    users and its ceiling intact. A new key goes in the deployment's default
    workspace; an existing one stays in its own. ``owner`` is the id of the
    user the key bills to.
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
    key = await keys.update(key, changes)
    return key.id, True


async def declared_key_to_write(keys: ApiKeyRepository, config_name: str, spec: ApiKeyConfig) -> APIKey | None:
    """The stored key ``apply_declared_key`` would write this entry over, or None when it writes over no stored row.

    Found as that function finds it: under its config name, where an unchanged entry writes nothing, or else by its
    secret.
    """
    key = await keys.get_by_config_name(config_name)
    if key is not None:
        return None if key.declared_digest == spec.declaration_digest() else key
    return await keys.get_by_hash(hash_key(spec.secret.get_secret_value()))
