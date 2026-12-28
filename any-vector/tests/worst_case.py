"""What calls cost when a server sends as much as every limit allows, or takes as long as it can.

``measure`` makes a case's calls in one process, with the server in another, and gives the longest the event loop was
held, how much the peak memory grew, how long the calls took and how many sockets they left open.
"""

import asyncio
import contextlib
import datetime
import json
import multiprocessing
import os
import re
import resource
import socket
import ssl
import stat
import struct
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, Literal

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from any_vector import AnyVector, Point, ProviderError
from any_vector._postgres_replies import (
    MAX_CONTROL_BYTES,
    MAX_ROW_BYTES,
    MAX_ROWS_BYTES,
    MAX_SCRAM_ITERATIONS,
    ROW_OVERHEAD,
)
from any_vector.postgres import PostgresPools
from any_vector.providers.pgvector import MAX_POINT_BYTES

NAME = "db.example.com"
TIMEOUT = 3.0
LIMIT = 200
SHARED_ROW_BYTES = 32 * 1024 * 1024
_ANSWER_ROWS = MAX_ROWS_BYTES - 5 * ROW_OVERHEAD - 4_096
FEW = _ANSWER_ROWS // (MAX_ROW_BYTES + ROW_OVERHEAD)
_PROBE_SECONDS = 0.0005
_WIDE = "\N{GRINNING FACE}".encode()


def message(kind: str, body: bytes = b"") -> bytes:
    return kind.encode() + struct.pack("!i", len(body) + 4) + body


def named(**types: int) -> bytes:
    fields = b"".join(n.encode() + b"\0" + struct.pack("!IhIhih", 0, 0, t, -1, -1, 1) for n, t in types.items())
    return message("T", struct.pack("!H", len(types)) + fields)


def row(*values: bytes) -> bytes:
    return message("D", struct.pack("!H", len(values)) + b"".join(struct.pack("!i", len(v)) + v for v in values))


_DISTANCE = struct.pack("!d", 0.5)
_VECTOR = b"[" + b", ".join([b"-0.12345678"] * 4_000) + b"]"
_LIST = b"[" + b"0," * 500_000 + b"0]"


def _hit(n: int, text: bytes = b"", metadata: bytes = b"{}") -> bytes:
    return row(b"%d" % n, text, metadata, _DISTANCE)


def _keys(length: int = 60_000) -> bytes:
    text = json.dumps({f"k{n}": n for n in range(999)})
    return (text[:-1] + ', "x": "' + "y" * (length - len(text) - 10) + '"}').encode()


def _filling(one: Callable[[int], bytes]) -> bytes:
    """As many rows as one call may bring, less what the statements before took."""
    each = len(one(1_000_000)) + ROW_OVERHEAD
    return b"".join(one(n) for n in range(_ANSWER_ROWS // each))


def _notices(body: bytes) -> bytes:
    each = message("N", body)
    return each * ((MAX_CONTROL_BYTES - 16 * 1024) // (len(each) + 256))


def _long_rows() -> bytes:
    return _filling(lambda n: _hit(n, b"x" * (MAX_ROW_BYTES - 100)))


def _widest_rows() -> bytes:
    """Characters of four bytes, for which Python holds every character of a string in four."""
    metadata = b'{"k": "' + _WIDE + b"x" * (MAX_POINT_BYTES - 100) + b'"}'
    text = _WIDE + b"x" * (_ANSWER_ROWS // LIMIT - ROW_OVERHEAD - len(metadata) - 100)
    return b"".join(_hit(n, text, metadata) for n in range(LIMIT))


@dataclass(frozen=True)
class Case:
    answer: Callable[[], bytes] = lambda: b""
    record: int = 16_000
    one_by_one: bool = False
    """Each record sent on its own. Otherwise as many arrive together as the network takes."""
    call: Literal["search", "fetch", "hybrid", "upsert"] = "search"
    limit: int = LIMIT
    calls: int = 1
    stage: str = ""
    """What the server does other than answer."""
    outcomes: tuple[str, ...] = ("ok",)


CASES: dict[str, Case] = {
    "long_rows": Case(_long_rows, limit=FEW),
    "long_rows_in_small_records": Case(_long_rows, 1_400, limit=FEW),
    "long_rows_one_record_at_a_time": Case(_long_rows, 1_400, True, limit=FEW),
    "more_records_than_allowed": Case(_long_rows, 16, outcomes=("network",)),
    "long_wide_rows": Case(lambda: _filling(lambda n: _hit(n, _WIDE + b"x" * 1_000_000)), limit=FEW),
    "wide_text_and_metadata": Case(_widest_rows),
    "many_rows": Case(lambda: _filling(_hit)),
    "many_rows_one_record_at_a_time": Case(lambda: _filling(_hit), 200, True),
    "much_metadata": Case(lambda: _filling(lambda n: _hit(n, b"", _keys()))),
    "metadata_too_long": Case(lambda: _filling(lambda n: _hit(n, b"", _LIST)), limit=FEW, outcomes=("foreign_point",)),
    "metadata_too_deep": Case(
        lambda: _filling(lambda n: _hit(n, b"", b"[" * 60_000)), outcomes=("foreign_point", "unexpected_response")
    ),
    "more_rows_than_allowed": Case(lambda: _filling(_hit) + _hit(0) * 100, outcomes=("reply_too_large",)),
    "fetch_vectors": Case(lambda: _filling(lambda n: row(b"%d" % n, b"", _keys(), _VECTOR)), call="fetch"),
    "fetch_vectors_too_long": Case(
        lambda: _filling(lambda n: row(b"%d" % n, b"", b"{}", _LIST)), call="fetch", outcomes=("foreign_point",)
    ),
    "hybrid": Case(lambda: _filling(lambda n: row(b"%d" % n, _DISTANCE)), call="hybrid"),
    "long_notices": Case(lambda: _notices(b"SNOTICE\0C00000\0M" + b"x" * 32_000 + b"\0\0"), 1_400),
    "short_notices": Case(lambda: _notices(b"\0")),
    "short_notices_one_record_at_a_time": Case(lambda: _notices(b"\0"), 40, True),
    "notices_of_many_fields": Case(
        lambda: _notices(b"".join(bytes([65 + n % 50]) + b"\0" for n in range(16_000)) + b"\0")
    ),
    "many_settings": Case(lambda: message("S", b"TimeZone\0UTC\0") * 3_500),
    "no_shared_key_exchange": Case(stage="old_key_exchange", outcomes=("network",)),
    "long_certificate_chain": Case(stage="long_chain", outcomes=("network",)),
    "usual_certificate_chain": Case(stage="usual_chain"),
    "many_session_tickets": Case(stage="tickets", outcomes=("network",)),
    "most_sign_in_work": Case(stage="iterations", outcomes=("network",)),
    "no_sign_in": Case(stage="no_sign_in", outcomes=("timeout",)),
    "slow_sign_in": Case(stage="slow_sign_in", outcomes=("timeout",)),
    "refused_sign_ins": Case(stage="refused_sign_in", calls=40, outcomes=("authentication",)),
    "no_answer": Case(stage="no_answer", outcomes=("timeout",)),
    "upsert_not_read": Case(stage="not_read", call="upsert", outcomes=("timeout",)),
    "upsert_in_slow_batches": Case(stage="slow_batches", call="upsert", outcomes=("timeout",)),
    "connection_lost_before_commit": Case(_widest_rows, stage="lost_after_rows", outcomes=("reply_too_large",)),
    "many_calls": Case(_widest_rows, calls=40, outcomes=("ok", "busy")),
}


def make_certificates(folder: Path, between: int) -> None:
    """``server.pem``, signed through ``between`` authorities by the one in ``ca.pem``."""
    now = datetime.datetime.now(datetime.UTC)
    key = ec.generate_private_key(ec.SECP521R1())

    def signed(name: str, issuer: str, public: Any, extension: x509.ExtensionType) -> bytes:
        def called(common: str) -> x509.Name:
            return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common)])

        builder = x509.CertificateBuilder(called(issuer), called(name), public, x509.random_serial_number())
        builder = builder.not_valid_before(now - datetime.timedelta(1)).not_valid_after(now + datetime.timedelta(1))
        builder = builder.add_extension(x509.BasicConstraints(name != NAME, None), critical=True)
        return (
            builder.add_extension(extension, critical=False)
            .sign(key, hashes.SHA512())
            .public_bytes(serialization.Encoding.PEM)
        )

    signs = x509.KeyUsage(True, False, False, False, False, True, True, False, False)
    own = ec.generate_private_key(ec.SECP256R1())
    chain = [signed(f"ca{n + 1}", f"ca{n}", key.public_key(), signs) for n in range(between)]
    leaf = signed(NAME, f"ca{between}", own.public_key(), x509.SubjectAlternativeName([x509.DNSName(NAME)]))
    private = own.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )
    (folder / "server.pem").write_bytes(private + leaf + b"".join(reversed(chain)))
    (folder / "ca.pem").write_bytes(signed("ca0", "ca0", key.public_key(), signs))


def listening(case: Case, folder: Path) -> tuple[socket.socket, Callable[[], None]]:
    """The socket of the case's server, and what serves on it until it is closed."""
    make_certificates(folder, {"long_chain": 90, "usual_chain": 3}.get(case.stage, 0))
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(folder / "server.pem")
    if case.stage == "old_key_exchange":
        context.maximum_version = ssl.TLSVersion.TLSv1_2
        context.set_ciphers("DHE")
    if case.stage == "tickets":
        context.num_tickets = 2_000
    server = _Server(case, context, case.answer())
    listener = socket.create_server(("127.0.0.1", 0), backlog=100)

    def serve() -> None:
        with contextlib.suppress(OSError):
            while True:
                threading.Thread(target=server.meet, args=listener.accept()[:1], daemon=True).start()

    return listener, serve


def _serve(name: str, folder: Path, ready: Connection) -> None:
    listener, serve = listening(CASES[name], folder)
    ready.send(listener.getsockname()[1])
    serve()


class _Tls:
    """The server's side of TLS, which decides what arrives together."""

    def __init__(self, connection: socket.socket, context: ssl.SSLContext) -> None:
        self._connection = connection
        self._incoming, self._outgoing = ssl.MemoryBIO(), ssl.MemoryBIO()
        self._tls = context.wrap_bio(self._incoming, self._outgoing, server_side=True)
        self._read = bytearray()
        self._until_read(self._tls.do_handshake)
        self._flush()

    def _flush(self) -> None:
        if self._outgoing.pending:
            self._connection.sendall(self._outgoing.read())

    def _until_read(self, step: Callable[[], Any]) -> Any:
        while True:
            try:
                return step()
            except ssl.SSLWantReadError:
                self._flush()
                data = self._connection.recv(65_536)
                if not data:
                    raise EOFError from None
                self._incoming.write(data)

    def take(self, size: int) -> bytes:
        while len(self._read) < size:
            data = self._until_read(lambda: self._tls.read(65_536))
            if not data:
                raise EOFError
            self._read += data
        taken = bytes(self._read[:size])
        del self._read[:size]
        return taken

    def send(self, data: bytes, record: int = 16_000, *, one_by_one: bool = False) -> None:
        for at in range(0, len(data), record):
            self._tls.write(data[at : at + record])
            if one_by_one or self._outgoing.pending > 1_000_000:
                self._flush()
        self._flush()


class _Server:
    def __init__(self, case: Case, context: ssl.SSLContext, answer: bytes) -> None:
        self.case, self.context, self.answer = case, context, answer
        self.commits = 0
        self.lost = False

    def meet(self, connection: socket.socket) -> None:
        with connection, contextlib.suppress(OSError, EOFError, RuntimeError):
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            connection.recv(8, socket.MSG_WAITALL)
            connection.sendall(b"S")
            tls = _Tls(connection, self.context)
            self.talk(tls.take, tls.send)

    def talk(self, take: Callable[[int], bytes], send: Callable[..., None]) -> None:
        stage = self.case.stage
        take(struct.unpack("!i", take(4))[0] - 4)
        if stage == "no_sign_in":
            time.sleep(60)
        if stage == "slow_sign_in":
            for byte in message("R", struct.pack("!i", 0))[:-1]:
                send(bytes([byte]))
                time.sleep(0.5)
        if stage == "refused_sign_in":
            send(message("E", b"SFATAL\0C28P01\0Mno\0\0"))
            time.sleep(60)
        if stage == "iterations":
            send(message("R", struct.pack("!i", 10) + b"SCRAM-SHA-256\0\0"))
            take(1)
            first = take(struct.unpack("!i", take(4))[0] - 4)
            nonce = first[first.index(b"r=") + 2 :]
            send(message("R", struct.pack("!i", 11) + b"r=%bx,s=c2FsdA==,i=%d" % (nonce, MAX_SCRAM_ITERATIONS)))
            take(1)
            return
        settings = message("S", b"client_encoding\0UTF8\0") + message("S", b"server_version\x0017.0\0")
        send(message("R", struct.pack("!i", 0)) + settings + message("K", b"\0" * 8) + message("Z", b"I"))
        query, answer = b"", self.answer
        while True:
            kind = take(1)
            length = struct.unpack("!i", take(4))[0] - 4
            if stage == "not_read" and kind == b"B" and b"INSERT" in query:
                time.sleep(60)
            body = take(length)
            if kind == b"Q":
                if body.startswith(b"COMMIT"):
                    self.commits += 1
                send(message("C", b"SET\0") + message("Z", b"T"))
            elif kind == b"P":
                query = body
                types = [
                    16 if b"$%d::boolean" % n in body else 1009 if b"$%d::text[]" % n in body else 25
                    for n in range(1, 1 + len(set(re.findall(rb"\$\d+", body))))
                ]
                described, rows, last = _answers(query, answer)
                if stage == "lost_after_rows" and self.commits == 0:
                    rows = b"" if last else rows
                send(message("1") + message("t", struct.pack(f"!H{len(types)}I", len(types), *types)) + described)
            elif kind == b"S" and query:
                if last and stage == "no_answer":
                    time.sleep(60)
                if stage == "slow_batches" and b"INSERT" in query:
                    time.sleep(TIMEOUT * 0.6)
                send(message("2"))
                send(rows, self.case.record if last else 16_000, one_by_one=last and self.case.one_by_one)
                if stage == "lost_after_rows" and last and self.commits == 1 and not self.lost:
                    # The first call is the one that leaves a connection to use again.
                    self.lost = True
                    return
                if last and rows:
                    # A search that found too little asks once more, and the call has one allowance.
                    answer = b""
                send(message("C", b"SELECT 1\0") + message("Z", b"T"))


def _answers(query: bytes, answer: bytes) -> tuple[bytes, bytes, bool]:
    if b"read_only" in query:
        return named(read_only=16, may_create=16), row(b"\0", b"\1"), False
    if b"pg_extension" in query:
        return named(nspname=19, extversion=25), row(b"public", b"0.8.2"), False
    if b"made_with" in query:
        made_with = json.dumps({"any_vector": {"distance": "cosine", "language": None}}).encode()
        return named(typname=19, atttypmod=23, made_with=25), row(b"vector", struct.pack("!i", 3), made_with), False
    if b"ts_lexize" in query:
        return named(query=25), row(b"'word'"), False
    if b"INSERT" in query:
        return message("n"), b"", False
    if b"embedding::text" in query:
        return named(id=25, text=25, metadata=25, embedding=25), answer, True
    if b"AS rank" in query:
        return named(id=25, rank=701), answer, True
    if b"SELECT id, embedding" in query:
        return named(id=25, distance=701), answer, True
    if b"= ANY" in query:
        return named(id=25, text=25, metadata=25), b"", True
    return named(id=25, text=25, metadata=25, distance=701), answer, True


def _sockets() -> int:
    count = 0
    for number in map(int, os.listdir("/dev/fd")):
        with contextlib.suppress(OSError):
            count += stat.S_ISSOCK(os.fstat(number).st_mode)
    return count


async def _loopback(_host: str, _port: int) -> list[str]:
    return ["127.0.0.1"]


def new_pools() -> PostgresPools:
    return PostgresPools(resolve=_loopback, verified_only=True, max_row_bytes=SHARED_ROW_BYTES)


def new_store(pools: PostgresPools, port: int, folder: Path, *, user: int = 0, timeout: float) -> AnyVector:
    return AnyVector.create(
        "pgvector",
        api_base=f"postgresql://u{user}@{NAME}:{port}/db",
        api_key="x",
        ca_certificate=(folder / "ca.pem").read_text(),
        client=pools,
        timeout=timeout,
    )


async def outcome(case: Case, store: AnyVector) -> str:
    """``ok`` and how much one call found, or the tag of its failure."""
    vector = [1.0, 0.0, 0.0]
    try:
        match case.call:
            case "upsert":
                points = [Point(id=str(n), vector=vector, text="x" * 60_000) for n in range(256)]
                await store.upsert("docs", points)
                return "ok"
            case "fetch":
                found: int = len(await store.fetch("docs", [str(n) for n in range(case.limit)]))
            case "hybrid":
                found = len(await store.hybrid_search("docs", vector, "word", limit=case.limit))
            case "search":
                found = len(await store.search("docs", vector, limit=case.limit))
    except ProviderError as exc:
        return exc.tag
    return f"ok {found}"


async def _call(case: Case, port: int, folder: Path) -> dict[str, Any]:
    held = 0.0
    done = asyncio.Event()

    async def probe() -> None:
        nonlocal held
        while not done.is_set():
            used = time.thread_time()
            await asyncio.sleep(_PROBE_SECONDS)
            held = max(held, time.thread_time() - used)

    pools = new_pools()
    stores = [new_store(pools, port, folder, user=n // 4, timeout=TIMEOUT) for n in range(case.calls)]
    if case.stage == "lost_after_rows":
        await outcome(case, stores[0])
    sockets = _sockets()
    watching = asyncio.create_task(probe())
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    started = time.perf_counter()
    outcomes = await asyncio.gather(*(outcome(case, store) for store in stores))
    took = time.perf_counter() - started
    done.set()
    await watching
    grew = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before
    # A closing socket takes a turn or two of the event loop.
    await asyncio.sleep(0.1)
    left = _sockets() - sockets
    await pools.aclose()
    return {
        "outcomes": sorted(set(outcomes)),
        "held_ms": round(held * 1_000, 1),
        "grew_mb": round(grew / (1024 * 1024 if sys.platform == "darwin" else 1024), 1),
        "took_s": round(took, 2),
        "sockets_left": left,
    }


def _client(name: str, loop: str, port: int, folder: Path, result: Connection) -> None:
    call = _call(CASES[name], port, folder)
    if loop == "uvloop":
        import uvloop

        result.send(uvloop.run(call))
    else:
        result.send(asyncio.run(call))


def measure(name: str, loop: str, folder: Path) -> dict[str, Any]:
    fresh = multiprocessing.get_context("spawn")
    started = []

    def ask(target: Callable[..., None], *args: Any) -> Any:
        receiver, sender = fresh.Pipe(duplex=False)
        process = fresh.Process(target=target, args=(*args, sender), daemon=True)
        process.start()
        started.append(process)
        sender.close()
        if not receiver.poll(60):
            raise TimeoutError(name)
        return receiver.recv()

    try:
        port = ask(_serve, name, folder)
        cost: dict[str, Any] = ask(_client, name, loop, port, folder)
        return cost
    finally:
        for process in started:
            process.kill()
            process.join()
