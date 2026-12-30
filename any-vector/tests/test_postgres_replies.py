"""What a PostgreSQL server may send, and what is refused."""

import asyncio
import contextlib
import socket
import ssl
import struct
from pathlib import Path

import pytest
from postgres_fake import certificate_for

from any_vector import ProviderError
from any_vector._postgres_replies import (
    MAX_CONTROL_BYTES,
    MAX_ROW_BYTES,
    MAX_ROWS_BYTES,
    MAX_SCRAM_ITERATIONS,
    ROW_OVERHEAD,
    Allowance,
    RefusedReply,
    Replies,
    RowsInFlight,
)
from any_vector.postgres import PostgresAddress, PostgresPools, PostgresServer, Session


def _message(kind: str, body: bytes = b"") -> bytes:
    return kind.encode() + struct.pack("!i", len(body) + 4) + body


def _login(step: int, body: bytes = b"") -> bytes:
    return _message("R", struct.pack("!i", step) + body)


def _scram(iterations: int | str) -> bytes:
    return _login(11, f"r=abc,s=c2FsdA==,i={iterations}".encode())


def _columns(*types: int) -> bytes:
    fields = b"".join(b"c\0" + struct.pack("!IhIhih", 0, 0, type, -1, -1, 1) for type in types)
    return _message("T", struct.pack("!H", len(types)) + fields)


def _row(*values: bytes | None) -> bytes:
    fields = b"".join(struct.pack("!i", -1) if v is None else struct.pack("!i", len(v)) + v for v in values)
    return _message("D", struct.pack("!H", len(values)) + fields)


def _asked() -> Replies:
    replies = Replies(Allowance())
    replies.asked()
    return replies


_MECHANISMS = _login(10, b"SCRAM-SHA-256\0\0")
_NO_PARAMETERS = _message("t", struct.pack("!H", 0))
_SIGNED_IN = _login(0) + _message("S", b"client_encoding\0UTF8\0") + _message("K", b"\0" * 8) + _message("Z", b"I")


@pytest.mark.parametrize("size", [1, 7, 100_000])
def test_an_ordinary_conversation_goes_through_however_it_is_cut(size: int) -> None:
    turns = [
        _MECHANISMS,
        _scram(4096),
        _login(12, b"v=c2ln") + _SIGNED_IN,
        _message("N", b"SNOTICE\0C00000\0Mhello\0\0") + _message("C", b"BEGIN\0") + _message("Z", b"T"),
        _message("1") + _message("t", struct.pack("!HII", 2, 25, 1009)) + _columns(25, 701),
        _message("2") + _row(b"text", None) + _row(b"", b"12345678") + _message("C", b"SELECT 2\0"),
        _message("1") + _NO_PARAMETERS + _message("n") + _message("2") + _message("C", b"DELETE 1\0"),
        _message("E", b"SERROR\0C23505\0Mno\0\0") + _message("Z", b"E"),
    ]
    replies = Replies(Allowance())
    for said in turns:
        replies.asked()
        for at in range(0, len(said), size):
            replies.feed(said[at : at + size])


@pytest.mark.parametrize(
    "said",
    [
        pytest.param(_scram(4096), id="scram continue only"),
        pytest.param(_login(12, b"v=c2ln"), id="scram final only"),
        pytest.param(_MECHANISMS + _login(12, b"v=c2ln"), id="scram ended early"),
        pytest.param(_MECHANISMS + _login(0), id="scram skipped"),
        pytest.param(_MECHANISMS + _scram(4096) + _scram(4096), id="scram repeated"),
        pytest.param(_MECHANISMS + _scram(MAX_SCRAM_ITERATIONS + 1), id="too many iterations"),
        pytest.param(_MECHANISMS + _scram("9" * 5000), id="number too long"),
        pytest.param(_MECHANISMS + _login(11, b"r=abc,s=c2FsdA=="), id="no iterations"),
        pytest.param(_login(7), id="another way to sign in"),
        pytest.param(_message("R", b"\0"), id="cut login"),
        pytest.param(_message("Z", b"I"), id="ready before signing in"),
        pytest.param(_message("E", b"x" * 70_000 + b"\0\0"), id="long login message"),
    ],
)
def test_what_postgresql_would_not_send_to_a_sign_in_is_refused_and_stays_refused(said: bytes) -> None:
    replies = _asked()
    with pytest.raises(RefusedReply) as refused:
        replies.feed(said)
    assert refused.value.__cause__ is None
    with pytest.raises(RefusedReply):
        replies.feed(b"")


@pytest.mark.parametrize(
    "said",
    [
        pytest.param(_login(10, b"SCRAM-SHA-256\0\0"), id="signing in again"),
        pytest.param(_message("S", b"client_encoding\0idna\0"), id="another encoding"),
        pytest.param(_message("G", b"\0\0\0"), id="copy"),
        pytest.param(_message("A", b"\0\0\0\1x\0y\0"), id="notification"),
        pytest.param(_columns(25), id="columns before parameters"),
        pytest.param(_NO_PARAMETERS + _columns(16_500), id="type of its own"),
        pytest.param(_NO_PARAMETERS + _columns(1021), id="array"),
        pytest.param(_message("t", struct.pack("!HI", 1, 16_500)), id="parameter of its own type"),
        pytest.param(_message("t", struct.pack("!HI", 9, 25)), id="fewer parameters than said"),
        pytest.param(_row(b"x"), id="row before columns"),
        pytest.param(_NO_PARAMETERS + _columns(25) + _row(b"x", b"y"), id="extra value"),
        pytest.param(_NO_PARAMETERS + _columns(25) + _message("D", struct.pack("!Hi", 1, -5)), id="length below zero"),
        pytest.param(
            _NO_PARAMETERS + _columns(25) + _message("D", struct.pack("!Hi", 1, 99)),
            id="value past the end",
        ),
        pytest.param(b"D" + struct.pack("!i", -1), id="message length below zero"),
        pytest.param(b"D" + struct.pack("!i", MAX_ROW_BYTES + 1), id="message too long"),
        pytest.param(_message("N", b"x" * 40_000 + b"\0\0"), id="notice too long"),
        pytest.param(_NO_PARAMETERS + _columns(*[25] * 17), id="more columns than any statement here"),
        pytest.param(_message("Z", b"?"), id="unknown state"),
        pytest.param(_message("C", b"SELECT 1"), id="text without an end"),
    ],
)
def test_what_postgresql_would_not_send_to_a_statement_is_refused_and_stays_refused(said: bytes) -> None:
    replies = _asked()
    replies.feed(_SIGNED_IN)
    replies.asked()
    with pytest.raises(RefusedReply) as refused:
        replies.feed(said)
    assert refused.value.__cause__ is None
    with pytest.raises(RefusedReply):
        replies.feed(b"")


def test_a_call_has_one_allowance_for_rows_whatever_connection_they_come_on() -> None:
    allowance = Allowance()
    row = _row(b"x" * (MAX_ROW_BYTES - 100))
    fitting = MAX_ROWS_BYTES // (MAX_ROW_BYTES + ROW_OVERHEAD)
    for rows in (fitting - 5, 5):
        replies = Replies(allowance)
        replies.asked()
        replies.feed(_SIGNED_IN)
        replies.asked()
        replies.feed(_NO_PARAMETERS + _columns(25))
        for _ in range(rows):
            replies.asked()
            assert replies.feed(row) == row
    assert allowance.refused is None
    with pytest.raises(RefusedReply):
        replies.feed(row)
    assert allowance.refused == "reply_too_large"


def test_past_what_all_calls_may_hold_the_largest_ends_and_the_others_go_on() -> None:
    rows = RowsInFlight(100)
    small, large, late = Allowance(rows), Allowance(rows), Allowance(rows)
    ended: list[str] = []
    large.cut = lambda: ended.append("large")
    assert rows.add(small, 10)
    assert rows.add(large, 80)
    assert rows.add(late, 30)
    assert (ended, large.refused, small.refused, late.refused) == (["large"], "busy", None, None)
    assert not rows.add(late, 100)
    assert late.refused == "busy"
    assert not rows.add(small, 1), "what the two held is not let go of yet"
    for one in (small, large, late):
        one.done()
    assert rows.add(Allowance(rows), 100)


def test_a_row_from_a_call_that_has_ended_is_refused_and_counts_against_nothing() -> None:
    rows = RowsInFlight(3 * 1024 * 1024)
    finished, running = Allowance(rows), Allowance(rows)
    megabyte = 1024 * 1024
    assert rows.add(finished, megabyte) and rows.add(running, megabyte)
    # A kept connection still names the allowance of the call that has ended.
    connection = Replies(finished)
    connection.asked()
    connection.feed(_SIGNED_IN)
    connection.asked()
    connection.feed(_NO_PARAMETERS + _columns(25))
    finished.done()
    with pytest.raises(RefusedReply):
        connection.feed(_row(b"x"))
    # What the ended call held is still there for the calls that came after it.
    assert rows.add(Allowance(rows), 2 * megabyte)


def test_a_call_that_has_ended_still_takes_a_notice_and_a_setting_but_no_row() -> None:
    finished = Allowance()
    connection = Replies(finished)
    connection.asked()
    connection.feed(_SIGNED_IN)
    connection.asked()
    connection.feed(_NO_PARAMETERS + _columns(25))
    finished.done()
    connection.feed(_message("N", b"\0\0"))
    connection.feed(_message("S", b"TimeZone\0UTC\0"))
    with pytest.raises(RefusedReply):
        connection.feed(_row(b"x"))


def test_every_call_under_way_may_hold_its_own_share_of_the_budget() -> None:
    rows = RowsInFlight(3 * 1024 * 1024)
    calls = [Allowance(rows) for _ in range(3)]
    for call in calls:
        assert rows.add(call, 1024 * 1024)
    for call in calls:
        call.done()
    assert [rows.add(call, 1024 * 1024) for call in calls] == [True, True, True]


@pytest.mark.parametrize("said", [_message("N", b"\0"), _message("S", b"TimeZone\0UTC\0"), _message("E", b"\0")])
def test_what_comes_unasked_is_bounded_by_its_number(said: bytes) -> None:
    replies = _asked()
    replies.feed(_SIGNED_IN)
    with pytest.raises(RefusedReply):
        replies.feed(said * (MAX_CONTROL_BYTES // 256))


def test_a_message_waits_until_it_is_whole() -> None:
    replies = _asked()
    assert replies.feed(_SIGNED_IN[:-1]) == _SIGNED_IN[:-6]
    assert replies.feed(_SIGNED_IN[-1:]) == _SIGNED_IN[-6:]


@pytest.mark.parametrize("said", [_MECHANISMS, _login(0), _message("Z", b"I")])
def test_a_server_that_speaks_first_is_refused(said: bytes) -> None:
    with pytest.raises(RefusedReply):
        Replies(Allowance()).feed(said)


def test_a_server_that_has_answered_says_no_more_until_asked() -> None:
    replies = _asked()
    replies.feed(_SIGNED_IN + _message("N", b"\0") + _message("S", b"TimeZone\0UTC\0"))
    with pytest.raises(RefusedReply):
        replies.feed(_message("Z", b"I"))


def test_the_settings_a_server_names_are_few_and_short() -> None:
    replies = _asked()
    # As PgBouncer repeats it.
    replies.feed(_login(0) + _message("S", b"client_encoding\0'utf-8'\0"))
    for _ in range(100):
        replies.feed(_message("S", b"TimeZone\0UTC\0"))
    with pytest.raises(RefusedReply):
        for n in range(100):
            replies.feed(_message("S", f"n{n}\0x\0".encode()))
    replies = _asked()
    with pytest.raises(RefusedReply):
        replies.feed(_login(0) + _message("S", b"x\0" + b"x" * 2_000 + b"\0"))


def test_the_number_of_rows_in_a_call_is_bounded() -> None:
    replies = _asked()
    replies.feed(_SIGNED_IN)
    replies.asked()
    replies.feed(_NO_PARAMETERS + _columns())
    with pytest.raises(RefusedReply):
        for _ in range(MAX_ROWS_BYTES // ROW_OVERHEAD // 1000 + 1):
            replies.feed(_row() * 1000)


@pytest.mark.parametrize("said", [_scram(4096), _login(12, b"v=c2ln"), _MECHANISMS + _scram(2**31 - 1)])
@pytest.mark.asyncio
async def test_a_server_that_breaks_the_rules_loses_its_connection(tmp_path: Path, said: bytes) -> None:
    certificate = certificate_for("db.example.com", tmp_path)

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await reader.readexactly(8)
            writer.write(b"S")
            await writer.start_tls(certificate.server_context)
            await reader.read(1)
            writer.write(said)
            await reader.read()
        except OSError:
            pass
        finally:
            writer.transport.abort()

    async def loopback(_host: str, _port: int) -> list[str]:
        return ["127.0.0.1"]

    async def never(_session: Session) -> None:
        raise AssertionError("signed in")

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    pools = PostgresPools(resolve=loopback, verified_only=True)
    address = PostgresAddress.parse(f"postgresql://u@db.example.com:{port}/db")
    try:
        with pytest.raises(ProviderError) as failed:
            await pools.run("p", PostgresServer(address, "x", certificate.pem), never, timeout=20)
        assert failed.value.tag == "network"
    finally:
        await pools.aclose()
        server.close()


@pytest.mark.asyncio
async def test_a_server_that_speaks_before_it_is_asked_loses_its_connection(tmp_path: Path) -> None:
    certificate = certificate_for("db.example.com", tmp_path)
    certificate.server_context.maximum_version = ssl.TLSVersion.TLSv1_2
    listener = socket.create_server(("127.0.0.1", 0))

    def serve() -> None:
        incoming, outgoing = ssl.MemoryBIO(), ssl.MemoryBIO()
        tls = certificate.server_context.wrap_bio(incoming, outgoing, server_side=True)
        connection, _ = listener.accept()
        with connection, contextlib.suppress(OSError):
            connection.recv(8)
            connection.sendall(b"S")
            while True:
                try:
                    tls.do_handshake()
                    break
                except ssl.SSLWantReadError:
                    connection.sendall(outgoing.read())
                    incoming.write(connection.recv(65_536))
            tls.write(_MECHANISMS)
            connection.sendall(outgoing.read())
            if said := connection.recv(65_536):
                incoming.write(said)
                tls.write(_scram(1))
                connection.sendall(outgoing.read())
                connection.recv(65_536)

    async def loopback(_host: str, _port: int) -> list[str]:
        return ["127.0.0.1"]

    async def never(_session: Session) -> None:
        raise AssertionError("signed in")

    server = asyncio.create_task(asyncio.to_thread(serve))
    address = PostgresAddress.parse(f"postgresql://u@db.example.com:{listener.getsockname()[1]}/db")
    pools = PostgresPools(resolve=loopback, verified_only=True)
    with pytest.raises(ProviderError):
        await pools.run("p", PostgresServer(address, "x", certificate.pem), never, timeout=20)
    await pools.aclose()
    await server
    listener.close()
