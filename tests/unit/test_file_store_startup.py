"""Whether a files backend that cannot be built stops the boot depends on ``files_api_enabled``.

An operator who turns files off and removes the bucket the settings point at
should still have a gateway. One who leaves files on should hear about the
broken backend before the first upload fails.
"""

import logging
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI

from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.container import build_container
from gateway.core.config import GatewayConfig
from gateway.main import _create_lifespan, _resolve_file_store, _warn_if_files_are_single_node


def test_files_off_starts_without_a_store_it_cannot_build(caplog: pytest.LogCaptureFixture) -> None:
    config = GatewayConfig(files_api_enabled=False, files_backend="s3", files_s3_bucket=None)
    # The gateway logger does not propagate once logging is configured, so
    # listen on it directly rather than on the root logger.
    gateway_logger = logging.getLogger("gateway")
    gateway_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger="gateway"):
            store = _resolve_file_store(config, build_container(config=config))
    finally:
        gateway_logger.removeHandler(caplog.handler)

    assert store is None
    assert any("files backend cannot be built" in record.getMessage() for record in caplog.records)


def test_files_on_still_refuses_a_store_it_cannot_build() -> None:
    config = GatewayConfig(files_api_enabled=True, files_backend="s3", files_s3_bucket=None)

    with pytest.raises(ValueError, match="files_s3_bucket"):
        _resolve_file_store(config, build_container(config=config))


def test_files_off_keeps_a_store_it_can_build(tmp_path: Path) -> None:
    """A stored ``file_id`` still resolves with the upload routes off, as before."""
    config = GatewayConfig(files_api_enabled=False, files_backend="local", files_local_dir=str(tmp_path))

    store = _resolve_file_store(config, build_container(config=config))

    assert isinstance(store, LocalDirFileStore)


@pytest.mark.asyncio
async def test_lifespan_starts_with_files_off_and_no_bucket(tmp_path: Path) -> None:
    """End to end: the opt-out of an operator on object storage, files off and the bucket gone."""
    config = GatewayConfig(
        database_url=f"sqlite:///{tmp_path / 'files-off.db'}",
        master_key="sk-test-master",
        files_api_enabled=False,
        files_backend="s3",
        files_s3_bucket=None,
    )
    app = FastAPI()
    app.state.config = config
    app.state.enabled_features = ()
    app.state.container = build_container(config=config)

    async with _create_lifespan()(app):
        assert app.state.file_store is None


@pytest.mark.asyncio
async def test_lifespan_warns_once_that_local_files_are_for_a_single_node(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = GatewayConfig(
        database_url=f"sqlite:///{tmp_path / 'files-local.db'}",
        master_key="sk-test-master",
        files_local_dir=str(tmp_path / "files"),
    )
    app = FastAPI()
    app.state.config = config
    app.state.enabled_features = ()
    app.state.container = build_container(config=config)
    gateway_logger = logging.getLogger("gateway")
    gateway_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger="gateway"):
            async with _create_lifespan()(app):
                pass
    finally:
        gateway_logger.removeHandler(caplog.handler)

    warnings = [record for record in caplog.records if "files_backend" in record.getMessage()]
    assert [record.levelno for record in warnings] == [logging.WARNING]
    assert "single node" in warnings[0].getMessage()


@pytest.mark.parametrize(
    ("settings", "warns"),
    [
        ({}, True),
        ({"files_backend": " Local "}, True),
        ({"files_api_enabled": False}, False),
        ({"files_backend": "s3"}, False),
        ({"files_backend": "fsspec"}, False),
    ],
    ids=["default", "unnormalized name", "files off", "s3", "fsspec"],
)
def test_only_a_served_local_backend_warns(
    settings: dict[str, Any], warns: bool, caplog: pytest.LogCaptureFixture
) -> None:
    gateway_logger = logging.getLogger("gateway")
    gateway_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger="gateway"):
            _warn_if_files_are_single_node(GatewayConfig(**settings))
    finally:
        gateway_logger.removeHandler(caplog.handler)

    assert bool(caplog.records) is warns
