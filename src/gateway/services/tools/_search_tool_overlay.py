"""Resolution is synchronous with no session, so stored rows are overlaid in memory; a stored row
beats a config entry of the same name and kind.
"""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime
from typing import Any

from gateway.core.config import GatewayConfig
from gateway.core.database import DATABASE_ERRORS, describe_database_error
from gateway.core.settings.tools import ToolKind, dangling_reference_warnings, warn_about_instances
from gateway.log_config import logger
from gateway.models.tools import SearchToolCredential
from gateway.services.runtime_settings_service import SettingValue
from gateway.services.secret_box import (
    SecretBoxUnavailableError,
    SecretDecryptionError,
    decrypt_mapping,
    decrypt_secret,
)
from gateway.services.tool_settings_service import apply_override

SEARCH_TOOL_CACHE_TTL_SECONDS = 30.0

_cache: dict[str, dict[str, Any]] = {}
_fetch_cache: dict[str, dict[str, Any]] = {}
_seen_rows: dict[str, tuple[str, datetime | None]] = {}
_reported_references: dict[str, str] = {}
# Comparing with the config instead would undo a write this worker applied after the read.
_read_settings: dict[str, SettingValue] = {}


def _row_to_entry(row: SearchToolCredential) -> dict[str, Any]:
    entry: dict[str, Any] = {"provider": row.provider}
    if row.fetch_tool and row.kind != "fetch":
        entry["fetch_tool"] = row.fetch_tool
    if row.api_base:
        entry["api_base"] = row.api_base
    if row.timeout_seconds:
        entry["timeout"] = row.timeout_seconds
    if options := decrypt_mapping(row.encrypted_options):
        entry["options"] = options
    if row.encrypted_api_key:
        entry["api_key"] = decrypt_secret(row.encrypted_api_key)
    return entry


def reset_search_tool_cache() -> None:
    _cache.clear()
    _fetch_cache.clear()
    _seen_rows.clear()
    _reported_references.clear()
    _read_settings.clear()


def config_file_search_tools(config: GatewayConfig) -> dict[str, dict[str, Any]]:
    """Before the first ``apply_to_config`` there is no overlay to strip, so ``config.search_tools``
    is itself the baseline.
    """
    baseline = config._search_tool_baseline
    return baseline if baseline is not None else config.search_tools


def config_file_fetch_tools(config: GatewayConfig) -> dict[str, dict[str, Any]]:
    baseline = config._fetch_tool_baseline
    return baseline if baseline is not None else config.fetch_tools


def stored_tool_names() -> frozenset[str]:
    return frozenset(_cache) | frozenset(_fetch_cache)


def stored_search_tool_names() -> frozenset[str]:
    return frozenset(_cache)


def stored_row_names() -> frozenset[str]:
    return frozenset(_seen_rows)


def config_file_tools(config: GatewayConfig, kind: ToolKind) -> dict[str, dict[str, Any]]:
    return config_file_search_tools(config) if kind == "search" else config_file_fetch_tools(config)


def apply_to_config(config: GatewayConfig) -> set[str]:
    """Captures each map's config-file entries as the baseline on first call, so repeated applies
    are idempotent and a removed stored row restores the config entry.
    """
    if config._search_tool_baseline is None:
        config._search_tool_baseline = {name: dict(entry) for name, entry in config.search_tools.items()}
    if config._fetch_tool_baseline is None:
        config._fetch_tool_baseline = {name: dict(entry) for name, entry in config.fetch_tools.items()}
    search_baseline = config._search_tool_baseline
    fetch_baseline = config._fetch_tool_baseline
    config.search_tools = {**search_baseline, **_cache}
    config.fetch_tools = {**fetch_baseline, **_fetch_cache}
    return (set(search_baseline) & set(_cache)) | (set(fetch_baseline) & set(_fetch_cache))


def _overlay_rows(config: GatewayConfig, rows: Sequence[SearchToolCredential], *, report_changes: bool) -> set[str]:
    """Startup passes ``report_changes=False``, because the lifespan's own check reports every
    instance once the runtime settings have loaded too.
    """
    overlays: dict[str, dict[str, dict[str, Any]]] = {"search": {}, "fetch": {}}
    seen: dict[str, tuple[str, datetime | None]] = {}
    changed: dict[str, list[str]] = {"search": [], "fetch": []}
    for row in rows:
        kind: ToolKind = "fetch" if row.kind == "fetch" else "search"
        seen[row.name] = (kind, row.updated_at)
        is_new = _seen_rows.get(row.name) != seen[row.name]
        try:
            overlays[kind][row.name] = _row_to_entry(row)
        except (SecretBoxUnavailableError, SecretDecryptionError):
            if is_new:
                logger.warning(
                    "Skipping stored %s tool '%s': its API key could not be decrypted (check OTARI_SECRET_KEY).",
                    kind,
                    row.name,
                )
            continue
        if is_new:
            changed[kind].append(row.name)
    _seen_rows.clear()
    _seen_rows.update(seen)
    _cache.clear()
    _cache.update(overlays["search"])
    _fetch_cache.clear()
    _fetch_cache.update(overlays["fetch"])
    shadowed = apply_to_config(config)
    if report_changes and (changed["search"] or changed["fetch"]):
        warn_about_instances(config, changed["search"], changed["fetch"])
    return shadowed


def _apply_settings(config: GatewayConfig, overrides: dict[str, SettingValue]) -> None:
    for key, value in overrides.items():
        if key in _read_settings and _read_settings[key] == value:
            continue
        _read_settings[key] = value
        if getattr(config, key) != value:
            apply_override(config, key, value)
            # Key only: a *_url value may embed credentials.
            logger.info("Applied tool setting %s, changed since this worker last read it", key)


def _report_dangling_references(config: GatewayConfig) -> None:
    dangling = dangling_reference_warnings(config)
    for key, (value, message) in dangling.items():
        if _reported_references.get(key) != value:
            logger.warning(message, value)
            _reported_references[key] = value
    for key in set(_reported_references) - set(dangling):
        del _reported_references[key]


def apply_stored_rows(config: GatewayConfig, rows: Sequence[SearchToolCredential]) -> set[str]:
    """A write to the tool settings reloads the rows to check a default against, and must not re-
    apply the stored settings it is about to replace.
    """
    shadowed = _overlay_rows(config, rows, report_changes=True)
    _report_dangling_references(config)
    return shadowed


def apply_stored_tools(
    config: GatewayConfig, rows: Sequence[SearchToolCredential], overrides: dict[str, SettingValue]
) -> set[str]:
    """Both are applied with no wait in between, so no request sees one without the other."""
    shadowed = _overlay_rows(config, rows, report_changes=True)
    _apply_settings(config, overrides)
    _report_dangling_references(config)
    return shadowed


def apply_at_startup(config: GatewayConfig, rows: Sequence[SearchToolCredential]) -> set[str]:
    return _overlay_rows(config, rows, report_changes=False)


def record_read_settings(overrides: dict[str, SettingValue]) -> None:
    _read_settings.update(overrides)


def report_startup(config: GatewayConfig, shadowed: set[str]) -> None:
    _reported_references.update({key: value for key, (value, _) in dangling_reference_warnings(config).items()})
    if _cache or _fetch_cache:
        logger.info("Loaded %d stored search and %d stored fetch tool(s)", len(_cache), len(_fetch_cache))
    for name in sorted(shadowed):
        logger.warning(
            "Stored tool '%s' shadows the config.yml entry of the same name and kind; "
            "the dashboard entry is in effect.",
            name,
        )


async def run_search_tool_refresher(
    refresh: Callable[[], Awaitable[object]], interval: float = SEARCH_TOOL_CACHE_TTL_SECONDS
) -> None:
    """Every error is swallowed and retried on the next tick so a database blip cannot kill the
    refresher and freeze the overlay.
    """
    while True:
        await asyncio.sleep(interval)
        try:
            await refresh()
        except asyncio.CancelledError:
            raise
        except DATABASE_ERRORS as exc:
            logger.warning(
                "Stored search tool refresh failed (%s); retrying in %ss", describe_database_error(exc), interval
            )
        except Exception:
            logger.warning("Stored search tool refresh failed; retrying in %ss", interval, exc_info=True)
