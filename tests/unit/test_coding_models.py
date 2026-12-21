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
