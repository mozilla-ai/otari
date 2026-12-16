"""The chunker that cuts a file's text for a vector store, and its token estimate."""

import hashlib

import pytest

from gateway.services.vector_stores._chunking import CHUNKER_VERSION, Chunk, chunk_text, estimate_tokens

_PROSE = " ".join(
    f"Sentence number {n} talks about the weather, the harbor and the {n * 7} boats moored there." for n in range(60)
)


def _chunks(text: str, max_tokens: int = 40, overlap_tokens: int = 8) -> list[Chunk]:
    return list(chunk_text(text, max_tokens=max_tokens, overlap_tokens=overlap_tokens))


@pytest.mark.parametrize("text", ["", " ", "\n\n\t  \n"])
def test_empty_or_blank_text_makes_no_chunk(text: str) -> None:
    assert _chunks(text) == []


def test_tiny_text_makes_one_chunk_of_itself() -> None:
    (chunk,) = _chunks("  hi  ")

    assert chunk == Chunk(ordinal=0, text="hi", start=2, end=4, tokens=chunk.tokens)


def test_text_under_the_limit_is_one_chunk() -> None:
    text = "A short paragraph that fits."

    assert [chunk.text for chunk in _chunks(text, max_tokens=400, overlap_tokens=60)] == [text]


def test_chunks_respect_the_limit_and_cover_the_text() -> None:
    chunks = _chunks(_PROSE)

    assert len(chunks) > 5
    assert [chunk.ordinal for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.tokens <= 40 for chunk in chunks)
    assert all(chunk.text == _PROSE[chunk.start : chunk.end] for chunk in chunks)
    assert chunks[0].start == 0
    assert chunks[-1].end == len(_PROSE)
    # Every character lies in some chunk: each chunk starts no later than the one before ended.
    assert all(later.start <= earlier.end for earlier, later in zip(chunks, chunks[1:], strict=False))


def test_consecutive_chunks_overlap_by_about_the_overlap() -> None:
    chunks = _chunks(_PROSE, max_tokens=40, overlap_tokens=8)

    for earlier, later in zip(chunks, chunks[1:], strict=False):
        assert later.start < earlier.end
        shared = _PROSE[later.start : earlier.end]
        assert 1 <= sum(estimate_tokens(piece) for piece in shared.split()) <= 8 + 1


def test_no_overlap_gives_adjacent_chunks() -> None:
    chunks = _chunks(_PROSE, max_tokens=40, overlap_tokens=0)

    for earlier, later in zip(chunks, chunks[1:], strict=False):
        assert later.start >= earlier.end


def test_chunks_move_forward_even_when_the_overlap_is_nearly_the_limit() -> None:
    chunks = _chunks(_PROSE, max_tokens=10, overlap_tokens=9)

    assert all(later.start > earlier.start for earlier, later in zip(chunks, chunks[1:], strict=False))


def test_chunking_is_deterministic() -> None:
    assert _chunks(_PROSE) == _chunks(_PROSE)


def test_chinese_text_is_cut_by_character_weight() -> None:
    text = "向量数据库把文件切成小块，再为每一块计算嵌入。" * 40

    chunks = _chunks(text, max_tokens=50, overlap_tokens=10)

    assert len(chunks) > 10
    assert all(chunk.tokens <= 50 for chunk in chunks)
    assert all(chunk.text == text[chunk.start : chunk.end] for chunk in chunks)
    assert chunks[-1].end == len(text)


def test_cyrillic_text_is_chunked_on_word_boundaries() -> None:
    text = " ".join(["Векторное хранилище разбивает файл на фрагменты."] * 50)

    chunks = _chunks(text, max_tokens=40, overlap_tokens=8)

    assert len(chunks) > 5
    assert all(chunk.tokens <= 40 for chunk in chunks)
    for chunk in chunks:
        assert chunk.start == 0 or not (text[chunk.start - 1].isalpha() and text[chunk.start].isalpha())
        assert chunk.end == len(text) or not (text[chunk.end - 1].isalpha() and text[chunk.end].isalpha())


def test_a_long_unbroken_run_is_split_to_fit() -> None:
    text = "x" * 5000

    chunks = _chunks(text, max_tokens=40, overlap_tokens=8)

    assert len(chunks) > 1
    assert all(chunk.tokens <= 40 for chunk in chunks)
    assert chunks[-1].end == len(text)


@pytest.mark.parametrize(
    ("piece", "tokens"),
    [
        (" ", 0),
        ("\n", 0),
        ("\n\n", 1),
        ("the", 1),
        ("internationalization", 3),
        ("12345", 2),
        ("...", 2),
        ("数据库", 4),
        ("getHttpRequest", 3),
        ("aGVsbG8gd29ybGQ", 12),
        ("привет", 3),
    ],
)
def test_estimate_tokens(piece: str, tokens: int) -> None:
    assert estimate_tokens(piece) == tokens


def test_a_space_before_anything_but_a_word_costs_a_token() -> None:
    assert estimate_tokens(" ", before_word=False) == 1


def test_base64_is_counted_densely() -> None:
    """Base64 holds about one token per 1.4 characters; counted as words it would read three times too small."""
    text = "QmFzZTY0IGlzIGRlbnNlOyB0b2tlbml6ZXJzIGJhcmVseSBtZXJnZSBpdC4gS2VlcCBjaHVua3Mgc21hbGwu" * 20

    (chunk, *_rest) = _chunks(text, max_tokens=100, overlap_tokens=0)

    assert len(chunk.text) <= 160


@pytest.mark.parametrize(("max_tokens", "overlap_tokens"), [(0, 0), (10, 10), (10, -1), (10, 11)])
def test_invalid_sizes_are_refused(max_tokens: int, overlap_tokens: int) -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        _chunks("text", max_tokens=max_tokens, overlap_tokens=overlap_tokens)


def test_a_long_run_of_dense_letters_is_priced_without_listing_its_words() -> None:
    """A 2 MB ``aB`` run is dense data from its first word; reading it builds no list of a million words."""
    import tracemalloc

    run = "aB" * 1_000_000
    tracemalloc.start()
    try:
        tokens = estimate_tokens(run)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert tokens == -(-3 * len(run) // 4)
    assert peak < 64 * 1024


def test_a_budget_no_character_can_exceed_is_kept_and_a_smaller_one_refused() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        list(chunk_text("数据库", max_tokens=1, overlap_tokens=0))
    assert [chunk.text for chunk in chunk_text("数据库", max_tokens=4, overlap_tokens=0)] == ["数据库"]
    assert all(chunk.tokens <= 2 for chunk in chunk_text("数据库", max_tokens=2, overlap_tokens=0))


@pytest.mark.parametrize(
    "text",
    [
        "数据库系统 stores 数据 and indexes them quickly. " * 20,
        "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo0NTY3ODkwYWJjZGVm" * 10,
        "def getElementById(x):\n    return x + 12345678901234567890  # done\n" * 10,
        "Ünïcödé ωορδς and Кириллица text, with punctuation!!! ... " * 15,
    ],
    ids=["mixed-cjk", "base64", "code", "other-scripts"],
)
def test_no_chunk_is_estimated_over_its_budget(text: str) -> None:
    for max_tokens in (2, 3, 5, 8, 9, 13, 40):
        for overlap_tokens in sorted({0, 1, max_tokens // 2, max_tokens - 1}):
            chunks = list(chunk_text(text, max_tokens=max_tokens, overlap_tokens=overlap_tokens))
            assert chunks, (max_tokens, overlap_tokens)
            over = [chunk for chunk in chunks if chunk.tokens > max_tokens]
            assert not over, (max_tokens, overlap_tokens, over[:1])


def test_trailing_whitespace_makes_no_chunk_of_the_overlap_alone() -> None:
    """Whitespace that overflows the last chunk ends it; what it leaves is that chunk's overlap, already in it."""
    # Twenty words fill a chunk of 40 tokens exactly, so the whitespace after them is what overflows it.
    words = " ".join(f"word{n}" for n in range(20))
    plain = list(chunk_text(words, max_tokens=40, overlap_tokens=10))

    padded = list(chunk_text(words + "   ", max_tokens=40, overlap_tokens=10))

    assert [chunk.text for chunk in padded] == [chunk.text for chunk in plain]


def test_the_same_text_is_cut_the_same_way_until_the_version_changes() -> None:
    """A retry carries on from a chunk number, so a change here that comes without a new version would mix two cuts
    of one file. When this fails on purpose, raise ``CHUNKER_VERSION`` and record both values again."""
    text = (
        "The quarterly report covers 2,048 orders, XMLHttpRequest calls and naïve façades.\n\n"
        "数据库系统 stores 数据 and indexes them. Кириллица too.\n"
        "def getElementById(x):\n    return x + 12345678901234567890  # done\n"
        "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo0NTY3ODkwYWJjZGVm ... !!!\n"
    ) * 6
    spans = [(chunk.ordinal, chunk.start, chunk.end, chunk.tokens) for chunk in _chunks(text, 40, 10)]

    assert (CHUNKER_VERSION, hashlib.sha256(repr(spans).encode()).hexdigest()) == (
        4,
        "ea4d9c4b9ea33b157d400894bc792f1634940de862037326dcc44c434499b028",
    )
