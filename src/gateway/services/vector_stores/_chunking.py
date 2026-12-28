"""Tokens are estimated, not counted, because the embedding model may be any provider's and a real
tokenizer downloads its vocabulary at runtime.
"""

import re
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass

# Raise it whenever a change can cut the same text differently, so a resumed file never mixes two
# cuts. It also covers how ``_ingestion`` halves a chunk too long for the model: ``_Piece.halves``,
# ``_MIN_SPLIT_CHARS`` and ``_MAX_SPLIT_DEPTH``.
CHUNKER_VERSION = 4
_PIECE = re.compile(r"[^\W\d_]+|\d+|\s+|[^\w\s]+|_+")
_CAMEL_WORD = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])")
_MAX_PIECE_TOKENS = 8
# The most one character can cost (a CJK character, nine eighths rounded up), so the smallest budget
# every text fits.
MIN_CHUNK_TOKENS = 2


@dataclass(frozen=True)
class Chunk:
    ordinal: int
    text: str
    start: int
    end: int
    tokens: int


def _is_wide(char: str) -> bool:
    code = ord(char)
    return (
        0x1100 <= code <= 0x11FF
        or 0x2E80 <= code <= 0x9FFF
        or 0xAC00 <= code <= 0xD7AF
        or 0xF900 <= code <= 0xFAFF
        or 0xFF00 <= code <= 0xFFEF
        or 0x20000 <= code <= 0x2FA1F
    )


def _ceil_div(value: int, by: int) -> int:
    return -(-value // by)


def _word_like(piece: str) -> bool:
    return piece.islower() or piece.isupper() or (piece[0].isupper() and piece[1:].islower())


def _ascii_letters_tokens(piece: str) -> int:
    if _word_like(piece):
        return _ceil_div(len(piece), 8)
    dense = _ceil_div(3 * len(piece), 4)
    # Real identifiers hold at most one two-letter word, so give up at the first word that breaks
    # that and dense data builds no word list.
    covered = tokens = two_letter = 0
    for word in _CAMEL_WORD.finditer(piece):
        length = word.end() - word.start()
        if word.start() != covered or length < 2:
            return dense
        two_letter += length == 2
        if two_letter > 1:
            return dense
        covered = word.end()
        tokens += _ceil_div(length, 8)
    return tokens if covered == len(piece) else dense


def estimate_tokens(piece: str, *, before_word: bool = True) -> int:
    """A single space or line break before a word joins it in one token, and costs one otherwise."""
    first = piece[0]
    if first.isspace():
        return 0 if piece in (" ", "\n") and before_word else 1
    if first.isdigit():
        return _ceil_div(len(piece), 3)
    if first.isalpha() and piece.isascii():
        return _ascii_letters_tokens(piece)
    wide = sum(1 for char in piece if _is_wide(char))
    return _ceil_div(9 * wide, 8) + _ceil_div(len(piece) - wide, 2)


def count_tokens(text: str) -> int:
    return sum(tokens for _start, _end, tokens in _pieces(text, _MAX_PIECE_TOKENS))


def _pieces(text: str, cap: int) -> Iterator[tuple[int, int, int]]:
    for match in _PIECE.finditer(text):
        start, end = match.span()
        tokens = estimate_tokens(match.group(), before_word=end < len(text) and text[end].isalpha())
        yield from _within(text, start, end, tokens, cap)


def _within(text: str, start: int, end: int, tokens: int, cap: int) -> Iterator[tuple[int, int, int]]:
    if tokens <= cap or end - start == 1:
        yield start, end, tokens
        return
    parts = _ceil_div(tokens, cap)
    width = _ceil_div(end - start, parts)
    for part_start in range(start, end, width):
        part_end = min(part_start + width, end)
        yield from _within(text, part_start, part_end, estimate_tokens(text[part_start:part_end]), cap)


def chunk_text(text: str, *, max_tokens: int, overlap_tokens: int) -> Iterator[Chunk]:
    """The same text and sizes always give the same chunks, so a retried file overwrites its chunks
    rather than adding to them.
    """
    if max_tokens < MIN_CHUNK_TOKENS or not 0 <= overlap_tokens < max_tokens:
        msg = f"max_tokens must be at least {MIN_CHUNK_TOKENS} and overlap_tokens below it"
        raise ValueError(msg)
    window: deque[tuple[int, int, int]] = deque()
    total = 0
    fresh = False
    ordinal = 0

    def emit() -> Chunk | None:
        nonlocal ordinal
        start, end = window[0][0], window[-1][1]
        body = text[start:end]
        stripped = body.strip()
        if not stripped:
            return None
        lead = len(body) - len(body.lstrip())
        chunk = Chunk(
            ordinal=ordinal, text=stripped, start=start + lead, end=start + lead + len(stripped), tokens=total
        )
        ordinal += 1
        return chunk

    for piece in _pieces(text, min(_MAX_PIECE_TOKENS, max_tokens)):
        if window and total + piece[2] > max_tokens:
            chunk = emit()
            if chunk is not None:
                yield chunk
            fresh = False
            while window:
                dropped = window.popleft()
                total -= dropped[2]
                if not text[dropped[0] : dropped[1]].isspace():
                    break
            while window and (total > overlap_tokens or total + piece[2] > max_tokens):
                total -= window.popleft()[2]
        window.append(piece)
        total += piece[2]
        # Whitespace is not new content: after the last chunk it would leave its overlap alone as a
        # chunk of its own.
        fresh = fresh or not text[piece[0] : piece[1]].isspace()
    if window and fresh:
        chunk = emit()
        if chunk is not None:
            yield chunk
