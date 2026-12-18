from __future__ import annotations

import json
from pathlib import Path

import pytest

from otari_agent._opencode_migration import picker_warnings


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.delenv("OPENCODE_CONFIG_CONTENT", raising=False)
    monkeypatch.delenv("OPENCODE_MODELS_DISCOVERY_DEFAULT_ENABLED", raising=False)
    monkeypatch.setenv("OPENCODE_CONFIG_DIR", str(tmp_path / "custom"))
    root = tmp_path / "opencode"
    root.mkdir()
    return root / "opencode.json"


def test_v1_default_and_per_provider_overrides(config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config.write_text('{"plugin":["opencode-models-discovery"]}')
    assert len(list(picker_warnings(1))) == 1
    assert not list(picker_warnings(2))
    monkeypatch.setenv("OPENCODE_MODELS_DISCOVERY_DEFAULT_ENABLED", "false")
    assert not list(picker_warnings(1))
    for enabled in (True, False):
        options = {"modelsDiscovery": {"enabled": enabled}}
        override = {"provider": {"otari": {"options": options}}}
        monkeypatch.setenv("OPENCODE_CONFIG_CONTENT", json.dumps(override))
        assert bool(list(picker_warnings(1))) is enabled


@pytest.mark.parametrize("entry", ["opencode-models-discovery@2.5.0", {"package": "opencode-models-discovery"}])
def test_v2_only_warns_for_otari_and_respects_overrides(config: Path, tmp_path: Path, entry: object) -> None:
    config.write_text(json.dumps({"plugins": [entry]}))
    custom = tmp_path / "custom"
    custom.mkdir()
    for name, enabled in (("elsewhere", True), ("otari", True), ("otari", False)):
        settings = {"modelsDiscovery": {"enabled": enabled}}
        (custom / "opencode.jsonc").write_text(json.dumps({"providers": {name: {"settings": settings}}}))
        assert bool(list(picker_warnings(2))) is (name == "otari" and enabled)


@pytest.mark.parametrize("legacy", [True, False])
def test_mixed_config_prefers_the_installed_versions_settings(config: Path, legacy: bool) -> None:
    config.write_text(
        json.dumps(
            {
                "plugin": ["opencode-models-discovery"],
                "plugins": [{"package": "opencode-models-discovery"}],
                "provider": {"otari": {"options": {"modelsDiscovery": {"enabled": legacy}}}},
                "providers": {"otari": {"settings": {"modelsDiscovery": {"enabled": not legacy}}}},
            }
        )
    )
    assert bool(list(picker_warnings(1))) is legacy
    assert bool(list(picker_warnings(2))) is not legacy


def test_v2_accepts_legacy_provider_settings_with_modern_plugin(config: Path) -> None:
    config.write_text(
        json.dumps(
            {
                "plugins": ["opencode-models-discovery"],
                "provider": {"otari": {"options": {"modelsDiscovery": {"enabled": True}}}},
            }
        )
    )
    assert list(picker_warnings(2))
    assert not list(picker_warnings(1))


@pytest.mark.parametrize(
    "contents",
    [
        b"// opencode-models-discovery\n{}",
        b'{"plugin":["other-opencode-models-discovery"]}',
        b'{"plugin":["opencode-models-discovery"],',
        b'{"provider":{"otari":{"options":{"modelsDiscovery":{"enabled":true}}}}}',
        b"\xff",
        b"[" * 2000,
        b'{"plugin":["opencode-models-discovery"]}' + b"/*x " * 16384,
        b'{"plugin":["opencode-models-discovery"]} /*',
        b'{"plugin":["opencode-models-discovery"]} "',
        b'{"plugin":["opencode-models-discovery"]}' + b" " * (2**20),
    ],
)
def test_unrelated_or_unreadable_config_is_silent(config: Path, contents: bytes) -> None:
    config.write_bytes(contents)
    assert not list(picker_warnings())


def test_non_file_config_does_not_hide_helper_warning(config: Path) -> None:
    config.mkdir()
    helper = config.parent / "plugin" / "otari-metadata.js"
    helper.parent.mkdir()
    helper.touch()
    (warning,) = picker_warnings()
    assert "otari-metadata.js" in warning


def test_oversized_inline_config_cannot_override_file_settings(config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config.write_text('{"plugin":["opencode-models-discovery"]}')
    override = '{"provider":{"otari":{"options":{"modelsDiscovery":{"enabled":false}}}}}'
    monkeypatch.setattr("otari_agent._opencode_migration._MAX_SIZE", len(override))
    monkeypatch.setenv("OPENCODE_CONFIG_CONTENT", override)
    assert not list(picker_warnings(1))
    monkeypatch.setenv("OPENCODE_CONFIG_CONTENT", override + " ")
    assert list(picker_warnings(1))


def test_unreadable_plugin_directory_does_not_hide_other_helpers(config: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    helper = config.parent / "plugin" / "otari-metadata.js"
    helper.parent.mkdir()
    helper.touch()
    is_file = Path.is_file

    def restricted(path: Path) -> bool:
        if path.parent == config.parent / "plugins":
            raise PermissionError
        return is_file(path)

    monkeypatch.setattr(Path, "is_file", restricted)
    (warning,) = picker_warnings()
    assert "otari-metadata.js" in warning
