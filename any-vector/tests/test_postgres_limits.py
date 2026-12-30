"""What a call may take from a server, and when it ends. Time is moved by hand, and none is measured."""

import asyncio
import contextlib
import socket
import ssl
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from postgres_fake import FakePostgres, HangUp, Silence, certificate_for, serving
from worst_case import CASES, NAME, listening, make_certificates, new_pools, new_store, outcome

from any_vector import AnyVectorError, AuthenticationError, Point, ProviderError, ProviderTimeoutError, postgres
from any_vector._postgres_replies import (
    MAX_CONTROL_BYTES,
    MAX_ROW_BYTES,
    Allowance,
    CheckedTls,
    RefusedReply,
)
from any_vector.postgres import PostgresAddress, PostgresPools, PostgresServer, Session, tls_context
from any_vector.providers.pgvector import PgvectorProvider

_ROW = ord("D")

# TLS, with the bytes carried by hand


class _Link:
    """Both sides of a TLS connection, in memory."""

    def __init__(self, folder: Path, server: ssl.SSLContext) -> None:
        address = PostgresAddress.parse(f"postgresql://u@{NAME}/db")
        context = tls_context(address, (folder / "ca.pem").read_text())
        assert context is not None
        self.to_client, self.to_server = ssl.MemoryBIO(), ssl.MemoryBIO()
        client = context.wrap_bio(self.to_client, self.to_server)
        assert isinstance(client, CheckedTls)
        self.client = client
        self.server = server.wrap_bio(self.to_server, self.to_client, server_side=True)

    def shake_hands(self) -> None:
        for step in (self.client.do_handshake, self.server.do_handshake) * 2:
            try:
                step()
            except ssl.SSLWantReadError:
                pass

    def sent(self) -> int:
        """How many bytes the server has sent that OpenSSL has not been given."""
        return self.to_client.pending


def _server_context(folder: Path, authorities: int = 0) -> ssl.SSLContext:
    make_certificates(folder, authorities)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(folder / "server.pem")
    return context


def _notice(size: int) -> bytes:
    return b"N" + (size - 1).to_bytes(4, "big") + b"x" * (size - 7) + b"\0\0"


@pytest.mark.parametrize("authorities", [0, 3])
def test_a_usual_chain_of_certificates_is_taken(tmp_path: Path, authorities: int) -> None:
    link = _Link(tmp_path, _server_context(tmp_path, authorities))
    link.shake_hands()
    assert link.client.version() == "TLSv1.3"


def test_a_chain_of_certificates_too_long_is_refused_before_it_is_read_whole(tmp_path: Path) -> None:
    link = _Link(tmp_path, _server_context(tmp_path, 90))
    with pytest.raises(ssl.SSLWantReadError):
        link.client.do_handshake()
    with pytest.raises(ssl.SSLWantReadError):
        link.server.do_handshake()
    sent = link.sent()
    with pytest.raises(ssl.SSLError, match="too long"):
        link.client.do_handshake()
    assert sent - link.sent() <= 20 * 1024 < sent


def test_tls_1_2_offers_no_key_exchange_of_the_servers_size(tmp_path: Path) -> None:
    server = _server_context(tmp_path)
    server.maximum_version = ssl.TLSVersion.TLSv1_2
    link = _Link(tmp_path, server)
    link.shake_hands()
    cipher = link.client.cipher()
    assert cipher is not None and cipher[0].startswith("ECDHE")
    offered = {cipher["name"] for cipher in link.client.context.get_ciphers() if cipher["protocol"] != "TLSv1.3"}
    assert offered and all(name.startswith("ECDHE") for name in offered)


def test_messages_come_out_together_however_small_their_records(tmp_path: Path) -> None:
    link = _Link(tmp_path, _server_context(tmp_path))
    link.shake_hands()
    said = _notice(1_000)
    for at in range(0, len(said), 10):
        link.server.write(said[at : at + 10])
    assert link.client.read(65_536) == said
    with pytest.raises(ssl.SSLWantReadError):
        link.client.read(65_536)


def test_the_records_of_one_reading_are_bounded(tmp_path: Path) -> None:
    link = _Link(tmp_path, _server_context(tmp_path))
    link.shake_hands()
    for _ in range(8_000):
        link.server.write(b"N")
    sent = link.sent()
    with pytest.raises(RefusedReply):
        link.client.read(65_536)
    assert sent - link.sent() < 48 * 1024 < sent


def test_what_is_not_data_is_bounded(tmp_path: Path) -> None:
    server = _server_context(tmp_path)
    server.num_tickets = 2_000
    link = _Link(tmp_path, server)
    link.shake_hands()
    sent = link.sent()
    with pytest.raises(RefusedReply):
        link.client.read(65_536)
    assert sent - link.sent() <= 52 * 1024 < sent


def test_no_more_than_the_limit_is_handed_on(tmp_path: Path) -> None:
    link = _Link(tmp_path, _server_context(tmp_path))
    link.shake_hands()
    notice, handed_on = _notice(8_000), 0
    with pytest.raises(RefusedReply):
        while True:
            link.server.write(notice)
            handed_on += len(link.client.read(65_536))
    assert 0.9 * MAX_CONTROL_BYTES < handed_on <= MAX_CONTROL_BYTES


def test_goodbye_does_not_wait_for_the_servers(tmp_path: Path) -> None:
    link = _Link(tmp_path, _server_context(tmp_path))
    link.shake_hands()
    link.to_server.read()
    link.client.unwrap()
    assert link.to_server.pending


# Whole calls


@pytest.mark.parametrize(
    "name",
    [
        name
        for name, case in CASES.items()
        if case.calls == 1 and case.stage in ("", "old_key_exchange", "long_chain", "tickets", "lost_after_rows")
    ],
)
@pytest.mark.asyncio
async def test_a_call_ends_as_it_should_at_each_limit(name: str, tmp_path: Path) -> None:
    case = CASES[name]
    listener, serve = listening(case, tmp_path)
    accepting = threading.Thread(target=serve, daemon=True)
    accepting.start()
    pools = new_pools()
    try:
        store = new_store(pools, listener.getsockname()[1], tmp_path, timeout=60)
        if case.stage == "lost_after_rows":
            assert await outcome(case, store) == "ok 0"
        assert (await outcome(case, store)).split()[0] in case.outcomes
    finally:
        await pools.aclose()
        # Wakes the thread in ``accept``: on Linux closing the socket does not, and on macOS shutting it down raises.
        with contextlib.suppress(OSError):
            listener.shutdown(socket.SHUT_RDWR)
        listener.close()
        await asyncio.to_thread(accepting.join)


class _Clock:
    """The event loop's, which jumps when told to."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        loop = asyncio.get_running_loop()
        real, self._skipped = loop.time, 0.0
        monkeypatch.setattr(loop, "time", lambda: real() + self._skipped)

    def skip(self, seconds: float) -> None:
        self._skipped += seconds


async def _loopback(_host: str, _port: int) -> list[str]:
    return ["127.0.0.1"]


async def _select(session: Session) -> str:
    await session.run("SELECT 1")
    return "done"


def _silent_on(start: str) -> Callable[[str], None]:
    def answer(query: str) -> None:
        if query.startswith(start):
            raise Silence

    return answer


_ERROR = b"SFATAL\0C28P01\0Mno\0\0"
_REFUSED = b"E" + (len(_ERROR) + 4).to_bytes(4, "big") + _ERROR


@pytest.mark.parametrize(
    "server",
    [
        pytest.param({"instead_of_sign_in": b""}, id="signing in"),
        pytest.param({"instead_of_sign_in": b"R\0\0"}, id="within a message"),
        pytest.param({"answer": _silent_on("BEGIN")}, id="beginning"),
        pytest.param({"answer": _silent_on("SELECT")}, id="working"),
        pytest.param({"answer": _silent_on("COMMIT")}, id="committing"),
    ],
)
@pytest.mark.asyncio
async def test_a_call_ends_at_its_deadline_and_so_does_its_connection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, server: dict[str, Any]
) -> None:
    certificate = certificate_for(NAME, tmp_path)
    clock = _Clock(monkeypatch)
    async with serving(FakePostgres(tls=certificate.server_context, **server)) as fake:
        pools = PostgresPools(resolve=_loopback, verified_only=True)
        address = PostgresAddress.parse(f"postgresql://u@{NAME}:{fake.port}/db")
        call = asyncio.create_task(
            pools.run("p", PostgresServer(address, "x", certificate.pem), _select, timeout=3_600)
        )
        await fake.silent.wait()
        assert not call.done()
        clock.skip(3_600)
        with pytest.raises(ProviderTimeoutError):
            await call
        await fake.gone.wait()
        assert fake.connected == 0
        await pools.aclose()


@pytest.mark.asyncio
async def test_the_connection_is_cut_at_the_deadline_though_the_call_is_slow_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _Clock(monkeypatch)
    async with serving(FakePostgres(answer=_silent_on("SELECT"))) as fake:

        async def slow_to_end(session: Session) -> None:
            try:
                await _select(session)
            finally:
                await fake.gone.wait()

        pools = PostgresPools()
        call = asyncio.create_task(pools.run("p", _server(fake), slow_to_end, timeout=3_600))
        await fake.silent.wait()
        clock.skip(3_600)
        with pytest.raises(ProviderTimeoutError):
            await call
        await pools.aclose()


@pytest.mark.asyncio
async def test_a_refused_sign_in_leaves_no_connection_though_the_server_keeps_its_own(tmp_path: Path) -> None:
    certificate = certificate_for(NAME, tmp_path)
    async with serving(FakePostgres(tls=certificate.server_context, instead_of_sign_in=_REFUSED)) as fake:
        pools = PostgresPools(resolve=_loopback, verified_only=True)
        address = PostgresAddress.parse(f"postgresql://u@{NAME}:{fake.port}/db")
        with pytest.raises(AuthenticationError):
            await pools.run("p", PostgresServer(address, "x", certificate.pem), _select, timeout=3_600)
        await fake.gone.wait()
        assert fake.connected == 0
        await pools.aclose()


def _server(fake: FakePostgres, user: str = "u") -> PostgresServer:
    return PostgresServer(PostgresAddress.parse(f"postgresql://{user}@127.0.0.1:{fake.port}/db?sslmode=disable"), "x")


@pytest.fixture
def allowances(monkeypatch: pytest.MonkeyPatch) -> list[Allowance]:
    """Those of the calls made, in order."""
    made: list[Allowance] = []

    def allowance(*args: Any) -> Allowance:
        made.append(Allowance(*args))
        return made[-1]

    monkeypatch.setattr(postgres, "Allowance", allowance)
    return made


@pytest.mark.asyncio
async def test_a_second_attempt_has_what_the_first_left_of_the_time_and_the_allowance(
    monkeypatch: pytest.MonkeyPatch, allowances: list[Allowance]
) -> None:
    clock = _Clock(monkeypatch)
    async with serving(FakePostgres()) as fake:
        pools = PostgresPools()
        await pools.run("p", _server(fake), _select, timeout=3_600)

        def answer(query: str) -> None:
            if query == "SELECT 1":
                clock.skip(2_400)
                fake.answer = _silent_on("SELECT")
                raise HangUp

        fake.answer = answer
        call = asyncio.create_task(pools.run("p", _server(fake), _select, timeout=3_600))
        await fake.silent.wait()
        assert fake.opened == 2 and not call.done()
        clock.skip(1_200)
        with pytest.raises(ProviderTimeoutError):
            await call
        assert len(allowances) == 2, "one for each call"
        await pools.aclose()


@pytest.mark.asyncio
async def test_an_upsert_of_several_batches_has_one_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _Clock(monkeypatch)
    started = asyncio.get_running_loop().time()
    batches: list[float | None] = []

    class Pools(PostgresPools):
        async def run(self, *_args: Any, ends: float | None = None, **_kwargs: Any) -> Any:
            batches.append(ends)
            clock.skip(1_000)

    store = PgvectorProvider(api_base="postgresql://u@h/db", api_key="x", client=Pools(), timeout=3_600)
    await store.upsert("docs", [Point(id=str(n), vector=[1.0], text="x" * 60_000) for n in range(256)])
    assert len(batches) > 1 and len(set(batches)) == 1
    assert batches[0] is not None and started + 3_600 <= batches[0] < started + 4_600


@pytest.mark.asyncio
async def test_past_what_all_calls_may_hold_the_largest_is_busy_and_the_other_goes_on(
    allowances: list[Allowance],
) -> None:
    async def large(session: Session) -> str:
        assert allowances[0].spend(_ROW, 60_000)
        return await _select(session)

    async def small(_session: Session) -> str:
        assert allowances[1].spend(_ROW, 50_000)
        return "done"

    async with serving(FakePostgres(answer=_silent_on("SELECT"))) as fake:
        pools = PostgresPools(max_row_bytes=100_000)
        first = asyncio.create_task(pools.run("p", _server(fake, "a"), large, timeout=3_600))
        await fake.silent.wait()
        assert await pools.run("p", _server(fake, "b"), small, timeout=3_600) == "done"
        with pytest.raises(ProviderError) as busy:
            await first
        assert busy.value.tag == "busy"
        fake.answer = lambda _query: None
        assert await pools.run("p", _server(fake, "a"), _select, timeout=3_600) == "done"
        await pools.aclose()


@pytest.mark.asyncio
async def test_a_reply_over_a_limit_has_a_tag_of_its_own(allowances: list[Allowance]) -> None:
    async def too_much(_session: Session) -> None:
        assert not allowances[0].fits(_ROW, MAX_ROW_BYTES + 1)
        raise ConnectionError

    async with serving(FakePostgres()) as fake:
        pools = PostgresPools()
        with pytest.raises(AnyVectorError) as refused:
            await pools.run("p", _server(fake), too_much, timeout=3_600)
        assert isinstance(refused.value, ProviderError) and refused.value.tag == "reply_too_large"
        await pools.aclose()
