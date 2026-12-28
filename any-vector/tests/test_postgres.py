"""Addresses, TLS and connection pools, against a server that speaks the protocol but no SQL."""

import asyncio
import logging
from pathlib import Path
from typing import Any

import pytest
from postgres_fake import FakePostgres, HangUp, Refuse, Silence, certificate_for, serving

from any_vector import (
    AnyVector,
    AnyVectorError,
    AuthenticationError,
    NotFoundError,
    ProviderError,
    ProviderTimeoutError,
    postgres,
)
from any_vector.postgres import (
    MAX_CA_CERTIFICATE_CHARS,
    PostgresAddress,
    PostgresPools,
    PostgresServer,
    Session,
    check_ca_certificate,
)
from any_vector.providers.pgvector import PgvectorProvider

SECRET = "hunter2-SECRET"


# Addresses


def test_an_address_reads_back_the_same_however_it_was_spelled() -> None:
    address, password = PostgresAddress.split(
        " postgres://us%40er:p%2Fw%40d@DB.Example.com./my%20db?sslmode=verify-full&channel_binding=prefer "
    )
    assert password == "p/w@d"
    assert (address.host, address.port, address.user, address.database) == ("db.example.com", 5432, "us@er", "my db")
    assert str(address) == "postgresql://us%40er@db.example.com:5432/my%20db"
    assert PostgresAddress.parse(str(address)) == address


@pytest.mark.parametrize(
    ("query", "named"),
    [
        ("channel_binding=require", "channel_binding"),
        ("sslmode=require&sslrootcert=/ca.pem", "sslrootcert"),
        ("sslmode=disable&sslrootcert=/ca.pem", "sslrootcert"),
        ("sslcrl=/crl.pem", "takes only the parameters"),
        ("require_auth=scram-sha-256", "takes only the parameters"),
    ],
)
def test_an_address_asking_for_a_check_that_is_not_made_is_refused(query: str, named: str) -> None:
    with pytest.raises(ValueError, match=named):
        PostgresAddress.parse(f"postgresql://u@h/db?{query}")


@pytest.mark.parametrize("sslmode", ["disable", "require"])
def test_a_ca_certificate_that_would_not_be_used_is_refused(sslmode: str) -> None:
    with pytest.raises(ValueError, match="ca_certificate is read only with"):
        AnyVector.create("pgvector", api_base=f"postgresql://u@h/db?sslmode={sslmode}", api_key="x", ca_certificate="x")


def test_an_address_keeps_its_schema_and_sslmode() -> None:
    address = PostgresAddress.parse("postgresql://u@[::1]:6543/db?schema=my%22s&sslmode=require")
    assert (address.schema, address.sslmode, address.host) == ('my"s', "require", "::1")
    assert PostgresAddress.parse(str(address)) == address
    assert address.server == "postgresql://[::1]:6543"
    assert "u@" not in address.location and "schema=my%22s" in address.location


@pytest.mark.parametrize(
    "value",
    [
        f"postgresql://u:{SECRET}/x@h/db",
        f"postgresql://u:{SECRET}?x@h/db",
        f"postgresql://u:{SECRET}#x@h/db",
        f"postgresql://u:{SECRET}@h",
        f"postgresql://u:{SECRET}@h/",
        f"postgresql://u:{SECRET}@h:0/db",
        f"postgresql://u:{SECRET}@h:99999/db",
        f"postgresql://u:{SECRET}@h:port/db",
        f"postgresql://u:{SECRET}@h1,h2/db",
        f"postgresql://u:{SECRET}@h1:1,h2:2/db",
        f"postgresql://:{SECRET}@h/db",
        f"postgresql://:{SECRET}@/db",
        f"postgresql://%2Fvar%2Frun:{SECRET}@%2Ftmp/db",
        f"postgresql://u:{SECRET}@h/db?host=/tmp",
        f"postgresql://u:{SECRET}@h/db?hostaddr=127.0.0.1",
        f"postgresql://u:{SECRET}@h/db?service=x",
        f"postgresql://u@h/db?password={SECRET}",
        f"postgresql://u:{SECRET}%00@h/db",
        f"postgresql://u@h/db?sslmode={SECRET}",
        f"postgresql://u@h/db?channel_binding={SECRET}",
        f"postgresql://u@h/db?sslmode=disable&sslrootcert=/{SECRET}",
        f"postgresql://u@h/db?schema=a&schema={SECRET}",
        f"postgresql://u@h/db?schema=pg_{SECRET}",
        "postgresql://u@h/db?schema=information_schema",
        "postgresql://u@h/db?schema=",
        "postgresql://u@h/db?schema=a%00b",
        f"postgresql://u@h/db?schema={'x' * 64}",
        f"postgresql://u:{SECRET}@h/db?schema",
        f"postgresql://u:{SECRET}@[::1/db",
        f"postgresql://u:{SECRET}@./db",
        f"mysql://u:{SECRET}@h/db",
        f"u:{SECRET}@h/db",
        f"host=h password={SECRET}",
        "",
    ],
)
def test_a_malformed_address_is_refused_without_quoting_it(value: str) -> None:
    with pytest.raises(ValueError) as refused:
        PostgresAddress.split(value)
    assert SECRET not in str(refused.value)
    assert refused.value.__context__ is None or refused.value.__suppress_context__


def test_an_address_holding_a_password_is_refused_where_only_an_address_belongs() -> None:
    with pytest.raises(ValueError, match="must not hold the password") as refused:
        PostgresAddress.parse(f"postgresql://u:{SECRET}@h/db")
    assert SECRET not in str(refused.value)


def test_a_server_never_shows_what_it_holds() -> None:
    server = PostgresServer(PostgresAddress.parse("postgresql://user1@host1/db"), SECRET, "certificate")
    assert repr(server) == "PostgresServer()"


# CA certificates


def test_only_the_certificates_of_a_pem_are_kept(tmp_path: Path) -> None:
    one, two = certificate_for("a.example", tmp_path).pem, certificate_for("b.example", tmp_path).pem
    kept = check_ca_certificate(f"# my comment\n{one}\r\nsubject: x\n{two}")
    assert kept == f"{one}{two}"
    assert check_ca_certificate(kept) == kept


@pytest.mark.parametrize("what", ["key", "both", "text", "empty", "damaged", "long", "nested"])
def test_a_ca_certificate_is_certificates_and_nothing_else(tmp_path: Path, what: str) -> None:
    made = certificate_for("a.example", tmp_path)
    pem = {
        "key": made.private_key,
        "both": made.pem + made.private_key,
        "text": SECRET,
        "empty": "",
        "damaged": f"-----BEGIN CERTIFICATE-----\n{SECRET.replace('-', '')}\n-----END CERTIFICATE-----",
        "long": made.pem + "x" * MAX_CA_CERTIFICATE_CHARS,
        "nested": made.pem.replace("-----END", made.private_key + "-----END"),
    }[what]
    with pytest.raises(ValueError) as refused:
        check_ca_certificate(pem)
    message = str(refused.value)
    assert message.startswith("ca_certificate ")
    assert not any(line in message for line in pem.splitlines() if line)


# Connections


def _server(fake: FakePostgres, *, host: str = "127.0.0.1", query: str = "?sslmode=disable", **kwargs: Any) -> Any:
    return PostgresServer(PostgresAddress.parse(f"postgresql://u@{host}:{fake.port}/db{query}"), SECRET, **kwargs)


async def _loopback(_host: str, _port: int) -> list[str]:
    return ["127.0.0.1"]


async def _select(session: Session) -> str:
    await session.run("SELECT 1")
    return "done"


@pytest.mark.asyncio
async def test_tls_is_checked_against_the_name_and_not_the_address_dialed(tmp_path: Path) -> None:
    made = certificate_for("db.example", tmp_path)
    async with serving(FakePostgres(tls=made.server_context)) as fake:
        pools = PostgresPools(resolve=_loopback, verified_only=True)
        good = _server(fake, host="db.example", query="", ca_certificate=made.pem)
        assert await pools.run("p", good, _select, timeout=5) == "done"
        assert fake.server_names == ["db.example"]

        other_name = _server(fake, host="evil.example", query="", ca_certificate=made.pem)
        with pytest.raises(ProviderError) as refused:
            await pools.run("p", other_name, _select, timeout=5)
        assert refused.value.tag == "certificate_refused"

        unknown_authority = _server(fake, host="db.example", query="")
        with pytest.raises(ProviderError) as refused:
            await pools.run("p", unknown_authority, _select, timeout=5)
        assert refused.value.tag == "certificate_refused"
        assert len([query for query in fake.queries if query.startswith("BEGIN")]) == 1
        await pools.aclose()


@pytest.mark.asyncio
async def test_a_server_without_tls_is_not_spoken_to_in_the_clear() -> None:
    async with serving(FakePostgres()) as fake:
        pools = PostgresPools(resolve=_loopback)
        with pytest.raises(ProviderError) as refused:
            await pools.run("p", _server(fake, host="db.example", query=""), _select, timeout=5)
        assert refused.value.tag == "network"
        assert fake.queries == []
        await pools.aclose()


@pytest.mark.parametrize("query", ["?sslmode=disable", "?sslmode=require", "?sslmode=verify-ca", "?sslrootcert=/x"])
@pytest.mark.asyncio
async def test_verified_only_pools_refuse_a_weaker_address(query: str) -> None:
    async with serving(FakePostgres()) as fake:
        pools = PostgresPools(resolve=_loopback, verified_only=True)
        with pytest.raises(ValueError, match="must verify the server"):
            await pools.run("p", _server(fake, query=query), _select, timeout=5)
        assert fake.opened == 0


@pytest.mark.asyncio
async def test_the_resolver_decides_each_new_connection() -> None:
    allowed = True
    asked: list[tuple[str, int]] = []

    async def resolve(host: str, port: int) -> list[str]:
        asked.append((host, port))
        if not allowed:
            raise ConnectionError(f"{host} is private")
        return ["127.0.0.1"]

    async with serving(FakePostgres()) as fake:
        pools = PostgresPools(resolve=resolve)
        server = _server(fake, host="db.example")
        await pools.run("p", server, _select, timeout=5)
        await pools.run("p", server, _select, timeout=5)
        assert asked == [("db.example", fake.port)]
        # The name now points somewhere private, and the kept connection is gone.
        allowed = False
        fake.gone.clear()
        fake.hang_up()
        await fake.gone.wait()
        with pytest.raises(ProviderError) as refused:
            await pools.run("p", server, _select, timeout=5)
        assert refused.value.tag == "network"
        assert fake.opened == 1
        await pools.aclose()


@pytest.mark.asyncio
async def test_no_address_to_dial_is_a_network_failure() -> None:
    async def nowhere(_host: str, _port: int) -> list[str]:
        return []

    async with serving(FakePostgres()) as fake:
        pools = PostgresPools(resolve=nowhere)
        with pytest.raises(ProviderError) as refused:
            await pools.run("p", _server(fake), _select, timeout=5)
        assert (refused.value.tag, fake.opened) == ("network", 0)


@pytest.mark.asyncio
async def test_this_process_environment_changes_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {"PGHOST": "/tmp", "PGPORT": "1", "PGSSLMODE": "require", "PGTARGETSESSIONATTRS": "x"}.items():
        monkeypatch.setenv(name, value)
    async with serving(FakePostgres()) as fake:
        pools = PostgresPools()
        assert await pools.run("p", _server(fake), _select, timeout=5) == "done"
        await pools.aclose()


@pytest.mark.asyncio
async def test_a_kept_connection_the_server_closed_is_replaced_once() -> None:
    async with serving(FakePostgres()) as fake:
        pools = PostgresPools()
        await pools.run("p", _server(fake), _select, timeout=5)
        fake.gone.clear()
        fake.hang_up()
        await fake.gone.wait()
        assert await pools.run("p", _server(fake), _select, timeout=5) == "done"
        assert fake.opened == 2
        await pools.aclose()


@pytest.mark.asyncio
async def test_a_new_connection_that_dies_is_not_tried_again() -> None:
    def answer(query: str) -> None:
        if query == "SELECT 1":
            raise HangUp

    async with serving(FakePostgres(answer=answer)) as fake:
        pools = PostgresPools()
        with pytest.raises(ProviderError) as failed:
            await pools.run("p", _server(fake), _select, timeout=5)
        assert (failed.value.tag, fake.opened) == ("network", 1)
        await pools.aclose()


@pytest.mark.asyncio
async def test_work_that_may_have_been_committed_is_not_done_again() -> None:
    async with serving(FakePostgres()) as fake:
        pools = PostgresPools()
        await pools.run("p", _server(fake), _select, timeout=5)

        def answer(query: str) -> None:
            if query == "COMMIT":
                raise HangUp

        fake.answer = answer
        with pytest.raises(ProviderError) as failed:
            await pools.run("p", _server(fake), _select, timeout=5)
        assert (failed.value.tag, fake.opened, fake.queries.count("SELECT 1")) == ("network", 1, 2)
        await pools.aclose()


def _drops_a_table_of_another_user(query: str) -> None:
    if query == "DROP TABLE t":
        raise Refuse("42501", SECRET)


@pytest.fixture
def found(monkeypatch: pytest.MonkeyPatch) -> list[None]:
    """One for each time the extension was looked for, which the fake server cannot answer itself."""
    looks: list[None] = []

    async def find(_self: PgvectorProvider, session: Session) -> tuple[str, tuple[int, int, int]]:
        await session.run("SELECT extension")
        looks.append(None)
        extension = ("public", (0, 8, 0))
        session.extension = extension
        return extension

    monkeypatch.setattr(PgvectorProvider, "_find_extension", find)
    return looks


@pytest.mark.asyncio
async def test_a_refusal_is_told_as_one_and_leaves_the_other_calls_alone(found: list[None]) -> None:
    under_way: list[None] = []
    all_under_way, refused = asyncio.Event(), asyncio.Event()

    async def read(session: Session) -> str:
        await session.run("SELECT 1")
        return PgvectorProvider._extensions(session, "vector")

    async def read_across_the_refusal(session: Session) -> str:
        under_way.append(None)
        if len(under_way) == 3:
            all_under_way.set()
        await refused.wait()
        return await read(session)

    async def drop(session: Session) -> None:
        await all_under_way.wait()
        await session.run("DROP TABLE t")

    async with serving(FakePostgres(answer=_drops_a_table_of_another_user)) as fake:
        pools = PostgresPools(max_connections=4)
        store = PgvectorProvider(api_base=str(_server(fake).address), api_key="x", client=pools, timeout=3_600)
        assert await store._run(read) == '"public".vector'
        reads = [asyncio.create_task(store._run(read_across_the_refusal)) for _ in range(3)]
        dropping = asyncio.create_task(store._run(drop))
        # These wait for the one connection the refusal gives back, so they come between it and anything after it.
        reads += [asyncio.create_task(store._run(read)) for _ in range(20)]
        try:
            with pytest.raises(ProviderError) as failed:
                await dropping
        finally:
            refused.set()
        assert await asyncio.gather(*reads) == ['"public".vector'] * 23
        assert (failed.value.tag, fake.queries.count("DROP TABLE t")) == ("permission_denied", 1)
        await pools.aclose()


@pytest.mark.asyncio
async def test_a_refusal_after_a_lost_connection_is_still_told_as_one(found: list[None]) -> None:
    async def drop(session: Session) -> None:
        await session.run("DROP TABLE t")

    async with serving(FakePostgres()) as fake:
        pools = PostgresPools()
        store = PgvectorProvider(api_base=str(_server(fake).address), api_key="x", client=pools, timeout=3_600)
        await store._run(drop)

        def answer(_query: str) -> None:
            fake.answer = _drops_a_table_of_another_user
            raise HangUp

        fake.answer = answer
        with pytest.raises(ProviderError) as failed:
            await store._run(drop)
        assert (failed.value.tag, fake.opened) == ("permission_denied", 2)
        await pools.aclose()


@pytest.mark.asyncio
async def test_an_extension_moved_is_looked_for_again_once(found: list[None]) -> None:
    async def read(session: Session) -> None:
        await session.run("SELECT 1")

    def moved(query: str) -> None:
        if query == "SELECT 1":
            raise Refuse("42704", SECRET)

    async with serving(FakePostgres()) as fake:
        pools = PostgresPools()
        store = PgvectorProvider(api_base=str(_server(fake).address), api_key="x", client=pools, timeout=3_600)
        await store._run(read)
        fake.answer = moved
        with pytest.raises(ProviderError) as failed:
            await store._run(read)
        assert (failed.value.tag, len(found)) == ("bad_request", 2)
        await pools.aclose()


@pytest.mark.asyncio
async def test_a_call_waiting_for_its_turn_when_the_pools_close_does_nothing() -> None:
    entered = asyncio.Event()

    async def hold(_session: Session) -> None:
        entered.set()
        await asyncio.Event().wait()

    async with serving(FakePostgres()) as fake:
        pools = PostgresPools(max_connections=1)
        first = asyncio.create_task(pools.run("p", _server(fake), hold, timeout=60))
        await entered.wait()
        waiting = asyncio.create_task(pools.run("p", _server(fake), _select, timeout=60))
        await asyncio.sleep(0)
        await pools.aclose()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        with pytest.raises(ProviderError):
            await waiting
        assert fake.opened == 1


@pytest.mark.asyncio
async def test_a_connection_made_while_the_pools_close_is_closed() -> None:
    async with serving(FakePostgres()) as fake:

        async def closes(_host: str, _port: int) -> list[str]:
            await pools.aclose()
            return ["127.0.0.1"]

        pools = PostgresPools(resolve=closes)
        with pytest.raises(ProviderError):
            await pools.run("p", _server(fake), _select, timeout=5)
        await fake.gone.wait()
        assert (fake.opened, fake.connected, fake.queries) == (1, 0, [])


@pytest.mark.asyncio
async def test_a_refused_statement_is_rolled_back_and_the_connection_kept() -> None:
    def answer(query: str) -> None:
        if query == "SELECT 1":
            raise Refuse("23505", SECRET)

    async with serving(FakePostgres(answer=answer)) as fake:
        pools = PostgresPools()
        for _ in range(2):
            with pytest.raises(ProviderError):
                await pools.run("p", _server(fake), _select, timeout=5)
        assert fake.opened == 1
        assert [query.split(";")[0] for query in fake.queries] == [
            "BEGIN ISOLATION LEVEL READ COMMITTED",
            "SELECT 1",
            "ROLLBACK",
        ] * 2
        await pools.aclose()


@pytest.mark.parametrize("silent_on", ["SELECT 1", "ROLLBACK", "COMMIT"])
@pytest.mark.asyncio
async def test_a_cancelled_call_closes_its_connection_and_stays_cancelled(silent_on: str) -> None:
    def answer(query: str) -> None:
        if query == silent_on:
            raise Silence
        if query == "SELECT 1" and silent_on == "ROLLBACK":
            raise Refuse("22000", "refused")

    async with serving(FakePostgres(answer=answer)) as fake:
        pools = PostgresPools(max_connections=1)
        task = asyncio.create_task(pools.run("p", _server(fake), _select, timeout=60))
        await fake.silent.wait()
        fake.gone.clear()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await fake.gone.wait()
        # The one place in the pool is free again.
        fake.answer = lambda _query: None
        assert await pools.run("p", _server(fake), _select, timeout=5) == "done"
        await pools.aclose()


@pytest.mark.parametrize(
    ("code", "error", "tag"),
    [
        ("28P01", AuthenticationError, "authentication"),
        ("28000", AuthenticationError, "authentication"),
        ("42P01", NotFoundError, "collection_not_found"),
        ("3D000", ProviderError, "database_not_found"),
        ("42501", ProviderError, "permission_denied"),
        ("25006", ProviderError, "read_only"),
        ("53300", ProviderError, "rate_limited"),
        ("53100", ProviderError, "server_error"),
        ("57P03", ProviderError, "server_error"),
        ("57014", ProviderTimeoutError, "timeout"),
        ("55P03", ProviderError, "conflict"),
        ("40P01", ProviderError, "conflict"),
        ("22P02", ProviderError, "bad_request"),
        ("ZZZZZ", ProviderError, "bad_request"),
    ],
)
@pytest.mark.parametrize("where", ["sign_in", "statement"])
@pytest.mark.asyncio
async def test_a_server_error_is_told_by_its_code_and_never_quoted(
    caplog: pytest.LogCaptureFixture, where: str, code: str, error: type[ProviderError], tag: str
) -> None:
    caplog.set_level(logging.DEBUG)
    refusal = Refuse(code, SECRET)

    def answer(query: str) -> None:
        if query == "SELECT 1":
            raise refusal

    fake = FakePostgres(answer=answer) if where == "statement" else FakePostgres(refuse_sign_in=refusal)
    async with serving(fake):
        pools = PostgresPools()
        with pytest.raises(AnyVectorError) as failed:
            await pools.run("p", _server(fake), _select, timeout=5)
        await pools.aclose()
    assert type(failed.value) is error
    assert isinstance(failed.value, ProviderError) and failed.value.tag == tag
    assert SECRET not in str(failed.value)
    assert failed.value.__cause__ is None and failed.value.__context__ is None
    assert SECRET not in caplog.text


@pytest.mark.asyncio
async def test_a_full_set_of_pools_drops_the_one_unused_longest() -> None:
    async with serving(FakePostgres()) as fake:
        pools = PostgresPools(max_pools=2)
        servers = [
            PostgresServer(PostgresAddress.parse(f"postgresql://u{i}@127.0.0.1:{fake.port}/db?sslmode=disable"), "x")
            for i in range(3)
        ]
        await pools.run("p", servers[0], _select, timeout=5)
        await pools.run("p", servers[1], _select, timeout=5)
        await pools.run("p", servers[0], _select, timeout=5)
        assert fake.opened == 2
        fake.gone.clear()
        await pools.run("p", servers[2], _select, timeout=5)
        await fake.gone.wait()
        await pools.run("p", servers[0], _select, timeout=5)
        assert fake.opened == 3
        await pools.aclose()


@pytest.mark.asyncio
async def test_calls_that_never_end_neither_lose_their_pool_nor_shut_others_out() -> None:
    entered, leave = asyncio.Event(), asyncio.Event()

    async def hold(session: Session) -> str:
        entered.set()
        await leave.wait()
        return await _select(session)

    async with serving(FakePostgres()) as fake:
        pools = PostgresPools(max_pools=1)
        other = PostgresServer(PostgresAddress.parse(f"postgresql://b@127.0.0.1:{fake.port}/db?sslmode=disable"), "x")
        task = asyncio.create_task(pools.run("p", _server(fake), hold, timeout=60))
        await entered.wait()
        assert await pools.run("p", other, _select, timeout=5) == "done"
        leave.set()
        assert await task == "done"
        assert fake.opened == 2
        await pools.aclose()


@pytest.mark.asyncio
async def test_a_changed_password_signs_in_again() -> None:
    async with serving(FakePostgres()) as fake:
        pools = PostgresPools()
        address = PostgresAddress.parse(f"postgresql://u@127.0.0.1:{fake.port}/db?sslmode=disable")
        for password in ("one", "two"):
            await pools.run("p", PostgresServer(address, password), _select, timeout=5)
        assert fake.opened == 2
        await pools.aclose()


@pytest.mark.asyncio
async def test_closed_pools_close_their_connections_and_open_no_more() -> None:
    async with serving(FakePostgres()) as fake:
        pools = PostgresPools()
        await pools.run("p", _server(fake), _select, timeout=5)
        fake.gone.clear()
        await pools.aclose()
        await fake.gone.wait()
        assert pools.is_closed
        with pytest.raises(ProviderError):
            await pools.run("p", _server(fake), _select, timeout=5)
        assert fake.opened == 1


@pytest.mark.parametrize("ignores_goodbye", [False, True])
@pytest.mark.asyncio
async def test_an_unused_connection_is_closed_even_if_the_server_will_not_have_it(
    monkeypatch: pytest.MonkeyPatch, ignores_goodbye: bool
) -> None:
    monkeypatch.setattr(postgres, "_GOODBYE_SECONDS", 0.01)
    async with serving(FakePostgres(ignores_goodbye=ignores_goodbye)) as fake:
        pools = PostgresPools(idle_seconds=0)
        await pools.run("p", _server(fake), _select, timeout=5)
        await fake.gone.wait()
        assert (fake.opened, fake.goodbyes) == (1, 1)
        await pools.aclose()
        assert {task for task in asyncio.all_tasks() if "PostgresPools" in repr(task.get_coro())} == set()


@pytest.mark.asyncio
async def test_kept_connections_the_server_closed_leave_nothing_behind() -> None:
    entered: list[None] = []
    together = asyncio.Event()

    async def hold(session: Session) -> str:
        entered.append(None)
        if len(entered) == 3:
            together.set()
        await together.wait()
        return await _select(session)

    async with serving(FakePostgres(ignores_goodbye=True)) as fake:
        pools = PostgresPools()
        await asyncio.gather(*(pools.run("p", _server(fake), hold, timeout=5) for _ in range(3)))
        assert fake.opened == 3

        def answer(query: str) -> None:
            fake.answer = lambda _query: None
            raise HangUp

        fake.answer = answer
        assert await pools.run("p", _server(fake), _select, timeout=5) == "done"
        assert fake.opened == 4
        async with asyncio.timeout(5):
            while fake.connected > 1:
                await asyncio.sleep(0)
        await pools.aclose()


@pytest.mark.asyncio
async def test_a_ca_file_that_cannot_be_read_says_so() -> None:
    server = PostgresServer(PostgresAddress.parse("postgresql://u@h/db?sslrootcert=/no/such/file"), "x")
    pools = PostgresPools()
    with pytest.raises(ValueError, match="CA certificate"):
        await pools.run("p", server, _select, timeout=5)
    await pools.aclose()
