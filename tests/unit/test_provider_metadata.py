import json
import os
import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from any_llm import AnyLLM

from gateway.core.config import GatewayConfig
from gateway.services.pricing_service import model_context_window
from gateway.services.provider_metadata_service import (
    known_provider_detail,
    list_known_provider_summaries,
    list_provider_info,
    provider_info,
)


def _config(providers: dict[str, dict[str, object]]) -> GatewayConfig:
    return GatewayConfig(master_key="test", providers=providers)


def test_context_window_known_model() -> None:
    assert model_context_window("openai", "gpt-4o") == 128000


def test_context_window_bare_name_resolves(install_models_dev: Callable[[dict[str, Any] | None], object]) -> None:
    install_models_dev(None)
    assert model_context_window(None, "gpt-4.1") == 1_047_576


def test_context_window_unknown_model_is_none() -> None:
    assert model_context_window("openai", "totally-made-up-model-xyz") is None


def test_provider_info_openai_metadata() -> None:
    info = provider_info(_config({"openai": {"api_key": "sk-x"}}), "openai")

    assert info.instance == "openai"
    assert info.provider_type == "openai"
    assert info.name == "OpenAI"
    assert info.doc_url is not None and info.doc_url.startswith("http")
    assert info.pricing_urls
    assert info.env_key == "OPENAI_API_KEY"
    assert info.capabilities.vision is True
    assert info.capabilities.list_models is True


def test_provider_info_uses_instance_type_for_named_instance() -> None:
    config = _config({"my-openai": {"provider_type": "openai", "api_key": "sk-x", "api_base": "http://x/v1"}})
    info = provider_info(config, "my-openai")

    assert info.instance == "my-openai"
    assert info.provider_type == "openai"
    assert info.name == "OpenAI"
    assert info.capabilities.list_models is True


def test_provider_info_unknown_type_is_graceful() -> None:
    info = provider_info(_config({"mystery": {"api_key": "x"}}), "mystery")

    assert info.instance == "mystery"
    assert info.name == "mystery"
    assert info.capabilities.vision is False
    assert info.capabilities.list_models is False


def test_list_provider_info_sorted_by_instance() -> None:
    config = _config(
        {
            "openai": {"api_key": "sk-x"},
            "anthropic": {"api_key": "sk-y"},
        }
    )
    names = [info.instance for info in list_provider_info(config)]
    assert names == ["anthropic", "openai"]


def test_provider_summaries_import_no_provider_sdks(monkeypatch: pytest.MonkeyPatch) -> None:

    def fail_get_provider_class(provider_type: str) -> object:
        raise AssertionError(f"summary listing imported provider SDK for {provider_type!r}")

    monkeypatch.setattr(AnyLLM, "get_provider_class", staticmethod(fail_get_provider_class))

    summaries = list_known_provider_summaries()

    ids = {s.id for s in summaries}
    assert "openai" in ids and "anthropic" in ids
    names = [s.name for s in summaries]
    assert names == sorted(names, key=str.lower)


def test_provider_summaries_do_not_import_provider_submodules() -> None:
    """Measured in a fresh interpreter: imports are cached process-wide, so an in-process check
    depends on whether an earlier test in the pytest worker already triggered the registry
    import. A subprocess also matches the cold gateway process, where picker latency is paid.
    """
    program = textwrap.dedent(
        """
        import json
        import sys

        from gateway.services.provider_metadata_service import list_known_provider_summaries

        offered = len(list_known_provider_summaries())
        submodules = sorted(m for m in sys.modules if m.startswith("any_llm.providers.") and m.count(".") == 2)
        print(json.dumps({"offered": offered, "submodules": submodules}))
        """
    )
    src = Path(__file__).resolve().parents[2] / "src"
    completed = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONPATH": str(src)},
        timeout=120,
    )
    measured = json.loads(completed.stdout)

    assert set(measured["submodules"]) <= {"any_llm.providers.registry", "any_llm.providers.openai"}
    assert measured["offered"] > 20


def test_provider_detail_openai() -> None:
    openai = known_provider_detail("openai")

    assert openai is not None
    assert openai.id == "openai"
    assert openai.env_key == "OPENAI_API_KEY"
    assert openai.requires_api_key is True


def test_provider_detail_env_key_present_false_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    openai = known_provider_detail("openai")

    assert openai is not None
    assert openai.env_key_present is False


def test_provider_detail_env_key_present_true_when_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-env")
    openai = known_provider_detail("openai")

    assert openai is not None
    assert openai.env_key_present is True


def test_provider_detail_env_key_present_false_for_blank_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "   ")
    openai = known_provider_detail("openai")

    assert openai is not None
    assert openai.env_key_present is False


def test_provider_detail_keyless_backend_never_present() -> None:
    ollama = known_provider_detail("ollama")

    assert ollama is not None
    assert ollama.env_key is None
    assert ollama.requires_api_key is False
    assert ollama.env_key_present is False


def test_provider_detail_unknown_id_is_none() -> None:
    assert known_provider_detail("definitely-not-a-provider") is None


@pytest.mark.parametrize("provider_id", ["vllm", "lmstudio", "llamacpp", "bedrock", "sagemaker"])
def test_provider_detail_declaring_a_variable_it_never_insists_on_needs_no_key(provider_id: str) -> None:
    """These name a key variable, but a declared entry serves without one, so the form must not demand it."""
    detail = known_provider_detail(provider_id)

    assert detail is not None
    assert detail.requires_api_key is False
