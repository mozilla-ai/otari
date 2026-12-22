from otari_agent import _coding_models as picker


def test_coding_families_include_all_releases_and_variants_in_catalog_order() -> None:
    ids = ["z-ai/glm-5.3", "moonshotai/kimi-k3", "minimax/minimax-m3.1-flash", "deepseek/deepseek-v4.1-flash-1214-us"]
    ids += ["qwen/qwen3-coder:free", "vendor:glm-5:fast", "qwen3-coder:480b"]
    ids += ["provider:Qwen3-Coder-30B", "mistral/devstral-2", "codestral-latest", "seed-2.0-code"]
    ids += [f"openai/gpt-5-codex-{n}" for n in range(65)]
    rows = [{"id": model} for model in ids]
    chat = picker.chat_models([{"id": "ordinary", "supported_parameters": ["tools", "reasoning"]}, *rows])
    assert list(picker.selection(chat, None, {})) == ids
    assert list(picker.selection(chat, ids[-1], {})) == [ids[-1], *ids[:-1]]


def test_other_chat_models_need_an_opt_in_and_only_served_ids_can_be_selected() -> None:
    rows: list[dict[str, object]] = [
        {"id": name}
        for name in (
            "local:chat",
            "code/normal",
            "decoder",
            "glm-50",
            "deepseek-v40",
            "x-{file:secret}",
            "--bad",
            "x;bad",
        )
    ]
    rows.extend([{"id": "private-coder", "private_only": True}, {"id": "coder", "type": "embedding"}])
    chat = picker.chat_models(rows)
    assert picker.selection(chat, "local:chat", {}) == {}
    assert list(picker.selection(chat, None, {"added": ["local:chat", "gone", "private-coder"]})) == ["local:chat"]
    assert list(picker.selection(chat, None, {"all": True})) == [
        "local:chat",
        "code/normal",
        "decoder",
        "glm-50",
        "deepseek-v40",
    ]


def _own(name: str, **row: object) -> dict[str, object]:
    return {"id": name, "own_key": True, "pricing": {}, **row}


def test_the_own_key_start_is_a_coding_model_then_a_priced_one_then_the_newest() -> None:
    older, newer = _own("a/coder-1", release_date="2026-01-01"), _own("a/coder-2", release_date="2026-06-01")
    chat_only = _own("a/chat", release_date="2026-12-01")
    unpriced = _own("a/coder-3", release_date="2026-12-01", pricing=None)
    hosted: dict[str, object] = {"id": "b/coder", "release_date": "2026-12-01", "pricing": {}}
    rows = [hosted, older, newer, chat_only, unpriced]
    assert picker.own_key_start(picker.chat_models(rows)) == "a/coder-2"
    assert picker.own_key_start(picker.chat_models([hosted, chat_only])) == "a/chat"


def test_a_model_without_tools_or_not_on_the_own_key_is_no_start() -> None:
    rows: list[dict[str, object]] = [{"id": "b/coder"}, _own("a/coder", supported_parameters=["temperature"])]
    rows += [_own("a/pareto-code", supported_parameters=[]), _own("a/gpt-codex", endpoints=["/responses"])]
    assert picker.own_key_start(picker.chat_models(rows)) is None


def test_a_chat_model_starts_ahead_of_a_responses_only_coding_model() -> None:
    codex = _own("openai/gpt-5.3-codex", endpoints=["/responses"])
    general = _own("openai/gpt-6.1-terra", endpoints=["/responses", "/chat/completions"])
    assert picker.own_key_start(picker.chat_models([codex, general])) == "openai/gpt-6.1-terra"
