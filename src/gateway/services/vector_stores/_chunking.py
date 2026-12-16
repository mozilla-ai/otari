"""Cut a file's text into overlapping chunks of about a given number of tokens.

Tokens are estimated, not counted with a tokenizer. The store's embedding model
may be any provider's, each with its own tokenizer, and a real one (tiktoken)
downloads its vocabulary at runtime, which an air-gapped deployment cannot do.
The estimate splits text the way BPE tokenizers pre-split it (letter runs,
digit runs, punctuation runs, whitespace) and prices each piece:

- an ASCII word costs one token per eight letters, rounded up: tokenizers hold
  most English words, with the space before them, as one token; an identifier
  made of words (``XMLHttpRequest``) costs that per word in it;
- any other ASCII letter run (base64, keys, hashes) costs one token per one and
  a third letters, since tokenizers barely merge it;
- digits cost one token per three, as cl100k groups them;
- a CJK, kana or hangul character costs nine eighths of a token;
- any other letter (accented Latin, Cyrillic, Greek, Arabic and so on) costs one
  token per two;
- a run of punctuation or symbols costs one token per two characters; a single
  space or line break before a letter costs nothing, any other whitespace one.

Measured against OpenAI's cl100k it reads 3 to 17 percent high on English and
French prose and on Python, Markdown, Russian and Chinese, 3 to 7 percent high
on base64 and JWTs, and up to 5 percent low on hex digests and on prose dense
with numbers. Minified code reads about 26 percent high, and identifiers built
of several two-letter words up to about 80 percent high, since they are counted
as dense data. Other models' tokenizers differ from cl100k by similar margins.
Over is the safe side, and even a little under, the largest chunk a store
allows (4096 estimated tokens) stays well below the 8191 an embedding model
takes; a chunk a model refuses as too long anyway is cut and embedded in parts.

Chunks are cut along those pieces, so a word is never split unless it alone
outweighs a small cap, and each chunk carries its character offsets in the
text, which is the position the extractors give (they do not report pages).
"""

import re
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass

# Raised whenever a change here can cut the same text differently, so a resumed file whose kept chunks
# were cut by another version starts over instead of mixing two cuts.
CHUNKER_VERSION = 4
# Letter runs (any script, digits and underscore excluded), digit runs, whitespace runs, punctuation runs.
_PIECE = re.compile(r"[^\W\d_]+|\d+|\s+|[^\w\s]+|_+")
# The words of an identifier: "get", "Element", "XML", "Http".
_CAMEL_WORD = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])")
# A piece is cut into parts of at most this many estimated tokens, so overlap and size are kept closely.
_MAX_PIECE_TOKENS = 8
# The most one character can cost (a CJK character, nine eighths rounded up): the smallest budget every text fits.
MIN_CHUNK_TOKENS = 2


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


def _word_like(piece: str) -> bool:
    """Whether an ASCII letter run reads as a word: lower case, Capitalized or upper case."""
    return piece.islower() or piece.isupper() or (piece[0].isupper() and piece[1:].islower())


def _ascii_letters_tokens(piece: str) -> int:
    """A word costs a token per eight letters, an identifier (``getElementById``) that per word in it, and
    anything else (base64, keys, hashes) a token per one and a third letters, as tokenizers barely merge it."""
    if _word_like(piece):
        return _ceil_div(len(piece), 8)
    dense = _ceil_div(3 * len(piece), 4)
    # Real identifiers hold at most one two-letter word ("By", "Id"); dense data is mostly short runs. Read word by
    # word and given up at the first that breaks the rule, so a long run of dense data builds no list of its words.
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
    """The estimated tokens of one piece as ``_PIECE`` splits text.

    ``before_word`` says whether the next character is a letter: a single space
    or line break before a word joins it in one token, and costs one otherwise.
    """
    first = piece[0]
    if first.isspace():
        return 0 if piece in (" ", "\n") and before_word else 1
    if first.isdigit():
        return _ceil_div(len(piece), 3)
    if first.isalpha() and piece.isascii():
        return _ascii_letters_tokens(piece)
    wide = sum(1 for char in piece if _is_wide(char))
    return _ceil_div(9 * wide, 8) + _ceil_div(len(piece) - wide, 2)


def _pieces(text: str, cap: int) -> Iterator[tuple[int, int, int]]:
    """``(start, end, tokens)`` for every piece of ``text``, a piece over ``cap`` tokens cut into parts within it."""
    for match in _PIECE.finditer(text):
        start, end = match.span()
        tokens = estimate_tokens(match.group(), before_word=end < len(text) and text[end].isalpha())
        yield from _within(text, start, end, tokens, cap)


def _within(text: str, start: int, end: int, tokens: int, cap: int) -> Iterator[tuple[int, int, int]]:
    """The span as parts of at most ``cap`` estimated tokens, down to single characters."""
    if tokens <= cap or end - start == 1:
        yield start, end, tokens
        return
    # Cut evenly by characters: the cost of a run is spread evenly over it. Rounding can leave a part over the
    # cap, which is cut again.
    parts = _ceil_div(tokens, cap)
    width = _ceil_div(end - start, parts)
    for part_start in range(start, end, width):
        part_end = min(part_start + width, end)
        yield from _within(text, part_start, part_end, estimate_tokens(text[part_start:part_end]), cap)


def chunk_text(text: str, *, max_tokens: int, overlap_tokens: int) -> Iterator[Chunk]:
    """Cut ``text`` into chunks of at most ``max_tokens`` estimated tokens, each repeating about
    ``overlap_tokens`` of the one before.

    A chunk's ``text`` is its span stripped of surrounding whitespace; a span of
    whitespace alone makes no chunk. Ordinals count only the chunks made, from 0.
    The same text and sizes always give the same chunks, which is what lets a
    retried file overwrite its chunks rather than add to them. No chunk is ever
    estimated above ``max_tokens``, which is refused below ``MIN_CHUNK_TOKENS``,
    the cost of the dearest single character.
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
            # Keep the tail that fits the overlap, dropping at least one piece that is not whitespace so the
            # next chunk starts later.
            while window:
                dropped = window.popleft()
                total -= dropped[2]
                if not text[dropped[0] : dropped[1]].isspace():
                    break
            # The overlap, and no more than leaves room for this piece.
            while window and (total > overlap_tokens or total + piece[2] > max_tokens):
                total -= window.popleft()[2]
        window.append(piece)
        total += piece[2]
        # Whitespace is nothing new: after the last chunk it would leave its overlap alone as a chunk of its own.
        fresh = fresh or not text[piece[0] : piece[1]].isspace()
    if window and fresh:
        chunk = emit()
        if chunk is not None:
            yield chunk
