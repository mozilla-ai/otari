"""Checks and bounds what a PostgreSQL server sends, which may be anyone's.

Only whole messages of the shapes this library's own statements are answered with go through: their order, lengths and
sizes, the work signing in asks for, and the types of columns and parameters. A server that sends anything else loses
its connection.
"""

import re
import ssl
import struct
from collections.abc import Callable
from typing import Any

MAX_ROWS_BYTES = 16 * 1024 * 1024
"""For the rows of one call, each counted as ``ROW_OVERHEAD`` more than its length, which bounds their number too."""
ROW_OVERHEAD = 2_048
MAX_ROW_BYTES = 1024 * 1024
MAX_CONTROL_BYTES = 1024 * 1024
"""For everything else sent from the start of one call to the start of the next, asked for or not."""
_CONTROL_OVERHEAD = 256
_MAX_CONTROL_MESSAGE_BYTES = 32 * 1024
_MAX_COLUMNS = 16
MAX_SCRAM_ITERATIONS = 100_000
"""PostgreSQL's default is 4,096. Bounds the work signing in asks for."""

# Settings are kept for as long as the connection lives.
_MAX_SETTINGS = 64
_MAX_SETTING_BYTES = 1_024
_SCRAM_FIRST = re.compile(rb"r=[^,\0]+,s=[A-Za-z0-9+/=]+,i=([1-9][0-9]{0,9})")
_OK, _CLEARTEXT, _MD5, _SASL, _SASL_CONTINUE, _SASL_FINAL = 0, 3, 5, 10, 11, 12
_LOGIN = {
    None: {_OK, _CLEARTEXT, _MD5, _SASL},
    _CLEARTEXT: {_OK},
    _MD5: {_OK},
    _SASL: {_SASL_CONTINUE},
    _SASL_CONTINUE: {_SASL_FINAL},
    _SASL_FINAL: {_OK},
}
# bool, name, bigint, integer, text, real, double precision and void.
_COLUMN_TYPES = frozenset({16, 19, 20, 23, 25, 700, 701, 2278})
# bool, name, text and text[].
_PARAMETER_TYPES = frozenset({16, 19, 25, 1009})
_TLS_RECORD_BYTES = 16 * 1024
_STEP_BYTES = 4 * 1024
# A chain of a few certificates takes some 6 KiB.
_MAX_HANDSHAKE_BYTES = 16 * 1024
# In the 256 KiB an event loop hands over at a time: PostgreSQL fills records of 8 KiB when it has much to say, and
# sends little that is not data. The second leaves room for a record that has not come whole, and for 1,024 headers.
_MAX_TLS_RECORDS = 1_024
_MAX_BYTES_WITHOUT_DATA = 48 * 1024
_EMPTY = frozenset(b"123nsI")
_ROW = ord("D")


class RefusedReply(ConnectionError):
    def __init__(self) -> None:
        super().__init__("the server sent something PostgreSQL does not answer this library with")


class RowsInFlight:
    """The rows held by the calls under way, those of one event loop.

    Past ``limit`` bytes the call that holds the most is ended, so that the others go on. What it held is only let go
    of when it has ended, so past ``limit`` bytes of that, a call that is sent more ends too.
    """

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._held: dict[Allowance, int] = {}
        self._total = 0
        self._ending: dict[Allowance, int] = {}

    def add(self, allowance: "Allowance", size: int) -> bool:
        """Whether ``allowance`` may go on."""
        self._held[allowance] = self._held.get(allowance, 0) + size
        self._total += size
        if sum(self._ending.values()) > self._limit:
            self._end(allowance)
            return False
        while self._total > self._limit:
            most = max(self._held, key=lambda one: self._held[one])
            self._end(most)
            if most is allowance:
                return False
            most.cut()
        return True

    def _end(self, allowance: "Allowance") -> None:
        held = self._held.pop(allowance)
        self._total -= held
        self._ending[allowance] = held
        allowance.refused = "busy"

    def done(self, allowance: "Allowance") -> None:
        self._total -= self._held.pop(allowance, 0)
        self._ending.pop(allowance, None)


class Allowance:
    """What a server may still send in answer to one call, on whichever connections it uses."""

    def __init__(self, shared: RowsInFlight | None = None) -> None:
        self._shared = shared
        self._rows = MAX_ROWS_BYTES
        self._control = MAX_CONTROL_BYTES
        self.refused: str | None = None
        """The tag of the limit that ended the call."""
        self.cut: Callable[[], None] = lambda: None

    def fits(self, kind: int, length: int) -> bool:
        if self.refused is None:
            if kind == _ROW:
                fits = length <= MAX_ROW_BYTES and length + ROW_OVERHEAD <= self._rows
            else:
                fits = length <= _MAX_CONTROL_MESSAGE_BYTES and length + _CONTROL_OVERHEAD <= self._control
            if not fits:
                self.refused = "reply_too_large"
        return self.refused is None

    def spend(self, kind: int, length: int) -> bool:
        if kind != _ROW:
            self._control -= length + _CONTROL_OVERHEAD
            return True
        self._rows -= length + ROW_OVERHEAD
        return self._shared is None or self._shared.add(self, length + ROW_OVERHEAD)

    def done(self) -> None:
        # A kept connection still names this allowance, so a row that comes after its call has ended
        # is refused rather than charged to a call that will not release it. Notices and setting
        # changes are not part of the call and keep coming.
        self._rows = 0
        if self._shared is not None:
            self._shared.done(self)


class Replies:
    """The messages of one connection, in the order they come."""

    def __init__(self, allowance: Allowance) -> None:
        self.allowance = allowance
        self._due = False
        self._settings: set[bytes] = set()
        self._pending = bytearray()
        self._login: int | None = None
        self._described = False
        self._columns: int | None = None
        self._refused = False

    def asked(self) -> None:
        self._due = True

    def feed(self, data: bytes) -> bytes:
        """The messages ``data`` completes, whole. What is left of one waits here for the rest.

        Raises:
            RefusedReply: one is not allowed, and none is handed on from then on.
        """
        if self._refused:
            raise RefusedReply
        self._pending += data
        start = 0
        try:
            while len(self._pending) - start >= 5:
                kind, length = struct.unpack_from("!Bi", self._pending, start)
                if length < 4 or not self.allowance.fits(kind, length):
                    raise RefusedReply
                end = start + 1 + length
                if end > len(self._pending):
                    break
                if not self.allowance.spend(kind, length) or not self._allowed(
                    kind, bytes(self._pending[start + 5 : end])
                ):
                    raise RefusedReply
                start = end
        except (RefusedReply, struct.error, ValueError):
            self._refused = True
            self._pending.clear()
            raise RefusedReply from None
        whole = bytes(memoryview(self._pending)[:start])
        del self._pending[:start]
        return whole

    def _allowed(self, kind: int, body: bytes) -> bool:
        # A server speaks only when spoken to, but for notices, settings and the error that ends a connection.
        if not self._due and kind not in b"ENS":
            return False
        if kind in b"EN":
            return body == b"\0" or body.endswith(b"\0\0")
        if self._login != _OK:
            return kind == ord("R") and self._login_allowed(body)
        if kind in _EMPTY:
            return not body and (kind != ord("n") or self._answered_with(None))
        match chr(kind):
            case "D":
                return self._row_allowed(body)
            case "T":
                return self._columns_allowed(body)
            case "t":
                (count,) = struct.unpack_from("!H", body)
                self._described = True
                return len(body) == 2 + 4 * count and _PARAMETER_TYPES.issuperset(
                    struct.unpack_from(f"!{count}I", body, 2)
                )
            case "C":
                return len(body) <= 256 and body.find(b"\0") == len(body) - 1
            case "Z":
                self._due = False
                return body in (b"I", b"T", b"E")
            case "S":
                return self._setting_allowed(body)
            case "K":
                return len(body) == 8
        return False

    def _setting_allowed(self, body: bytes) -> bool:
        parts = body.split(b"\0")
        if len(body) > _MAX_SETTING_BYTES or len(parts) != 3 or parts[2]:
            return False
        name, value, _ = parts
        self._settings.add(name)
        # Text is always UTF-8 here. asyncpg asks for 'utf-8' with the quotes, and PgBouncer repeats them.
        return len(self._settings) <= _MAX_SETTINGS and (
            name != b"client_encoding" or value.strip(b"'").upper() in (b"UTF8", b"UTF-8")
        )

    def _login_allowed(self, body: bytes) -> bool:
        (step,) = struct.unpack_from("!i", body)
        if step not in _LOGIN[self._login]:
            return False
        self._login = step
        match step:
            case 0 | 3:
                return len(body) == 4
            case 5:
                return len(body) == 8
            case 10:
                return body.endswith(b"\0\0")
            case 11:
                first = _SCRAM_FIRST.fullmatch(body, 4)
                return first is not None and int(first[1]) <= MAX_SCRAM_ITERATIONS
        return True

    def _columns_allowed(self, body: bytes) -> bool:
        (count,) = struct.unpack_from("!H", body)
        if count > _MAX_COLUMNS:
            return False
        at = 2
        for _ in range(count):
            at = body.index(b"\0", at) + 1
            _table, _number, type, _size, _modifier, _format = struct.unpack_from("!IhIhih", body, at)
            if type not in _COLUMN_TYPES:
                return False
            at += 18
        return at == len(body) and self._answered_with(count)

    def _answered_with(self, columns: int | None) -> bool:
        """What a statement returns is told once, after its parameters."""
        described, self._described, self._columns = self._described, False, columns
        return described

    def _row_allowed(self, body: bytes) -> bool:
        (count,) = struct.unpack_from("!H", body)
        if count != self._columns:
            return False
        at = 2
        for _ in range(count):
            (size,) = struct.unpack_from("!i", body, at)
            if size < -1:
                return False
            at += 4 + max(size, 0)
        return at == len(body)


class CheckedTls(ssl.SSLObject):
    """The TLS side of a connection, passing on only what ``Replies`` allows, in whole messages.

    An event loop's TLS transport calls ``do_handshake``, ``read``, ``write`` and ``unwrap``, and hands over at most
    256 KiB at a time in ``arrived``. OpenSSL is given it in steps, so that each limit is checked between two.
    """

    replies: Replies
    arrived: ssl.MemoryBIO
    given: ssl.MemoryBIO
    """All three set by whoever made it: ``ssl`` makes these itself, without ``__init__``."""
    _whole = memoryview(b"")
    _ended: Exception | None = None
    _closed = False
    _handshake_bytes = 0

    def _give(self) -> int:
        step = self.arrived.read(_STEP_BYTES)
        if step:
            self.given.write(step)
        elif self.arrived.eof and not self.given.eof:
            self.given.write_eof()
        return len(step)

    def do_handshake(self) -> None:
        while True:
            try:
                return super().do_handshake()
            except ssl.SSLWantReadError:
                step = self._give()
                if not step:
                    raise
                self._handshake_bytes += step
                if self._handshake_bytes > _MAX_HANDSHAKE_BYTES:
                    raise ssl.SSLError("the server's side of the TLS handshake is too long") from None

    def read(self, len: int = 1024, buffer: Any = None) -> Any:
        if not self._whole:
            self._whole = memoryview(self._decrypt())
        size = min(len, self._whole.nbytes)
        got, self._whole = self._whole[:size], self._whole[size:]
        if buffer is None:
            return bytes(got)
        buffer[:size] = got
        return size

    def _decrypt(self) -> bytes:
        """What has come, joined first: the server decides how small its pieces are."""
        pieces: list[bytes] = []
        without_data = 0
        while self._ended is None and not self._closed:
            try:
                piece = super().read(_TLS_RECORD_BYTES)
            except ssl.SSLWantReadError:
                step = self._give()
                if not step:
                    break
                without_data += step
            except (OSError, ValueError) as exc:
                self._ended = exc
            else:
                pieces.append(piece)
                without_data -= len(piece)
                self._closed = not piece
            if without_data > _MAX_BYTES_WITHOUT_DATA or len(pieces) > _MAX_TLS_RECORDS:
                self._ended = RefusedReply()
        if whole := self.replies.feed(b"".join(pieces)):
            return whole
        if self._ended is not None:
            raise self._ended
        if self._closed:
            return b""
        raise ssl.SSLWantReadError

    def write(self, data: Any) -> int:
        self.replies.asked()
        return super().write(data)

    def unwrap(self) -> None:
        """Says goodbye without waiting for the server's, so that the transport closes the socket now."""
        try:
            super().unwrap()
        except ssl.SSLWantReadError:
            pass
