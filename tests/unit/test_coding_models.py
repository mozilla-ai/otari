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


def _served(name: str, released: str | None = None, *takes: str) -> dict[str, object]:
    return {"id": name, "release_date": released, "supported_parameters": list(takes) or None}


def test_the_default_start_is_the_newest_plain_deepseek_flash() -> None:
    rows = [
        _served(picker.RETIRED_START, "2025-07-31", "tools"),
        _served("deepseek/deepseek-v4-flash-0731", "2026-07-31", "tools", "reasoning"),
        _served("deepseek/deepseek-v4.1-flash-1214", "2026-12-14", "tools", "reasoning"),
        _served("deepseek/deepseek-v4.1-flash-1214-spot", "2026-12-15", "tools", "reasoning"),
        _served("deepseek/deepseek-v4.1-flash-1220", "2026-12-20", "temperature"),
        _served("deepseek/deepseek-v4.1-flash-202612", None, "tools"),
        _served("z-ai/glm-5.4", "2026-12-22", "tools", "reasoning"),
    ]
    assert picker.default_start(picker.chat_models(rows)) == "deepseek/deepseek-v4.1-flash-1214"


def test_without_that_family_the_default_start_takes_what_coding_tools_send() -> None:
    qwen, glm = _served(picker.RETIRED_START, None, "tools"), _served("z-ai/glm-5.4", None, "tools", "reasoning")
    assert picker.default_start(picker.chat_models([qwen, glm])) == "z-ai/glm-5.4"
    assert picker.default_start(picker.chat_models([qwen])) == picker.RETIRED_START
    assert picker.default_start(picker.chat_models([_served("my-coder"), glm])) == "my-coder"
    codex = {**_served("openai/gpt-5.3-codex", None, "tools", "reasoning"), "endpoints": ["/responses"]}
    assert picker.default_start(picker.chat_models([codex, qwen])) == picker.RETIRED_START
    assert picker.default_start(picker.chat_models([codex])) == "openai/gpt-5.3-codex"
    assert picker.default_start({}) is None


def test_the_newest_flash_is_known_without_release_dates_and_across_a_new_year() -> None:
    undated = [
        _served("x:deepseek-v4.1-flash-1017"),
        _served("x:deepseek-v4.1-flash-1214"),
        _served("x:deepseek-v4-flash"),
    ]
    assert picker.default_start(picker.chat_models(undated)) == "x:deepseek-v4.1-flash-1214"
    dated = [_served("x:deepseek-v4.1-flash-0115", "2027-01-15"), _served("x:deepseek-v4.1-flash-1214", "2026-12-14")]
    assert picker.default_start(picker.chat_models(dated)) == "x:deepseek-v4.1-flash-0115"


def test_the_default_start_is_found_behind_a_provider_prefix() -> None:
    rows = [_served("a:my-coder"), _served("deepinfra:deepseek-v4.1-flash-1214")]
    assert picker.default_start(picker.chat_models(rows)) == "deepinfra:deepseek-v4.1-flash-1214"


def test_only_a_retired_start_nobody_picked_is_dropped() -> None:
    retired = {"model": picker.RETIRED_START}
    assert picker.saved_start(retired) is None
    assert picker.saved_start({**retired, "model_picked": True}) == picker.RETIRED_START
    assert picker.saved_start({**retired, "model_preferences": {"added": [picker.RETIRED_START]}}) is not None
    assert picker.saved_start({"model": "vendor/coder"}) == "vendor/coder"
    assert picker.saved_start({}) is None
