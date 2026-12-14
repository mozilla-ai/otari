"""Cut a file's text into overlapping chunks of about a given number of tokens.

Tokens are estimated, not counted with a tokenizer. The store's embedding model
may be any provider's, each with its own tokenizer, and a real one (tiktoken)
downloads its vocabulary at runtime, which an air-gapped deployment cannot do.
The estimate splits text the way BPE tokenizers pre-split it (letter runs,
digit runs, punctuation runs, whitespace) and prices each piece:

- an ASCII word costs one token per eight letters, rounded up: tokenizers hold
  most English words, with the space before them, as one token;
- digits cost one token per three, as cl100k groups them;
- a CJK, kana or hangul character costs one token;
- any other letter (accented Latin, Cyrillic, Greek, Arabic and so on) costs one
  token per two;
- a run of punctuation or symbols costs one token per two characters; a single
  space or line break costs nothing, any longer whitespace run one.

Measured against OpenAI's cl100k, it overestimates English prose by 2 to 9
percent, French by about 7, Python source by 8 to 19 and Russian by about 13,
and underestimates Chinese by about 9. Other models' tokenizers differ from
cl100k by similar margins. Over is the safe side, and even under, the largest
chunk a store allows (4096 estimated tokens) stays far below the 8191 an
embedding model takes.

Chunks are cut along those pieces, so a word is never split unless it alone
outweighs a small cap, and each chunk carries its character offsets in the
text, which is the position the extractors give (they do not report pages).
"""

import re
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass

# Letter runs (any script, digits and underscore excluded), digit runs, whitespace runs, punctuation runs.
_PIECE = re.compile(r"[^\W\d_]+|\d+|\s+|[^\w\s]+|_+")
# A piece is cut into parts of at most this many estimated tokens, so overlap and size are kept closely.
_MAX_PIECE_TOKENS = 8


@dataclass(frozen=True)
class Chunk:
    """One chunk: its position in the file's sequence, its text, its character span and its estimated tokens."""

    ordinal: int
    text: str
    start: int
    end: int
    tokens: int


def _is_wide(char: str) -> bool:
    """Whether a character is one a tokenizer spends about a token on: CJK, kana, hangul and their punctuation."""
    code = ord(char)
    return (
        0x1100 <= code <= 0x11FF  # hangul jamo
        or 0x2E80 <= code <= 0x9FFF  # CJK radicals, kana, CJK unified ideographs
        or 0xAC00 <= code <= 0xD7AF  # hangul syllables
        or 0xF900 <= code <= 0xFAFF  # CJK compatibility ideographs
        or 0xFF00 <= code <= 0xFFEF  # full-width forms
        or 0x20000 <= code <= 0x2FA1F  # CJK extensions
    )


def _ceil_div(value: int, by: int) -> int:
    return -(-value // by)


def estimate_tokens(piece: str) -> int:
    """The estimated tokens of one piece as ``_PIECE`` splits text."""
    first = piece[0]
    if first.isspace():
        return 0 if piece in (" ", "\n") else 1
    if first.isdigit():
        return _ceil_div(len(piece), 3)
    if first.isalpha() and piece.isascii():
        return _ceil_div(len(piece), 8)
    wide = sum(1 for char in piece if _is_wide(char))
    return wide + _ceil_div(len(piece) - wide, 2)


def _pieces(text: str) -> Iterator[tuple[int, int, int]]:
    """``(start, end, tokens)`` for every piece of ``text``, a heavy piece cut into parts of a few tokens."""
    for match in _PIECE.finditer(text):
        start, end = match.span()
        tokens = estimate_tokens(match.group())
        if tokens <= _MAX_PIECE_TOKENS:
            yield start, end, tokens
            continue
        # Cut evenly by characters: the cost of a run is spread evenly over it.
        parts = _ceil_div(tokens, _MAX_PIECE_TOKENS)
        width = _ceil_div(end - start, parts)
        for part_start in range(start, end, width):
            part_end = min(part_start + width, end)
            yield part_start, part_end, estimate_tokens(text[part_start:part_end])


def chunk_text(text: str, *, max_tokens: int, overlap_tokens: int) -> Iterator[Chunk]:
    """Cut ``text`` into chunks of at most ``max_tokens`` estimated tokens, each repeating about
    ``overlap_tokens`` of the one before.

    A chunk's ``text`` is its span stripped of surrounding whitespace; a span of
    whitespace alone makes no chunk. Ordinals count only the chunks made, from 0.
    The same text and sizes always give the same chunks, which is what lets a
    retried file overwrite its chunks rather than add to them.
    """
    if max_tokens < 1 or not 0 <= overlap_tokens < max_tokens:
        msg = "max_tokens must be positive and overlap_tokens below it"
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

    for piece in _pieces(text):
        if window and total + piece[2] > max_tokens:
            chunk = emit()
            if chunk is not None:
                yield chunk
            fresh = False
            # Keep the tail that fits the overlap, dropping at least one piece so the next chunk moves on.
            total -= window.popleft()[2]
            while window and total > overlap_tokens:
                total -= window.popleft()[2]
        window.append(piece)
        total += piece[2]
        fresh = True
    if window and fresh:
        chunk = emit()
        if chunk is not None:
            yield chunk
