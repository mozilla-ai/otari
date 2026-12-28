"""The query a PostgreSQL ``database_url`` carries reaches asyncpg correctly.

A URL copied from ``psql`` or a managed database's connection panel is written in
libpq's vocabulary: ``sslmode``, ``sslrootcert`` and ``application_name``. The
gateway connects through asyncpg, which has none of those parameters. Left on the
query string they reach ``asyncpg.connect`` as keywords it does not take, and the
first checkout raises ``TypeError``; a value asyncpg does not read, such as
``ssl="verify-full"``, fails at the TLS handshake instead. Either way the
deployment dies at startup naming nothing the operator can act on.
"""

import ssl
import subprocess
from inspect import signature
from pathlib import Path

import asyncpg  # type: ignore[import-untyped]
import pytest
from asyncpg import connect_utils
from sqlalchemy.dialects.postgresql.asyncpg import PGDialect_asyncpg
from sqlalchemy.engine.url import make_url

from gateway.core.config import GatewayConfig
from gateway.core.database import _to_async_url, init_db, reset_db

# create_async_engine merges the dialect's URL options under connect_args. Those
# reach asyncpg.connect, except the one the DBAPI adapter pops for itself.
_CONNECT_PARAMS = set(signature(asyncpg.connect).parameters) | {"prepared_statement_cache_size"}

_CA = "/etc/ssl/certs/ca.pem"
_DATABASE = "postgresql://otari:otari@db.internal:5432/otari"


def _ca_file(tmp_path: Path) -> Path:
    """A certificate and key of its own, so what a context trusts is that file and not the system store."""
    ca = tmp_path / "ca.pem"
    subprocess.run(  # noqa: S603
        [
            "openssl",  # noqa: S607
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(tmp_path / "ca.key"),
            "-out",
            str(ca),
            "-days",
            "1",
            "-subj",
            "/CN=otari-test-ca",
        ],
        check=True,
        capture_output=True,
    )
    return ca


def _asyncpg_client(ca: Path) -> ssl.SSLContext:
    """The context asyncpg builds for ``ssl=verify-full`` with *ca* as its root certificate."""
    _addrs, params = connect_utils._parse_connect_dsn_and_args(
        dsn=f"postgresql://otari@db.internal:5432/otari?sslrootcert={ca}",
        host=None,
        port=None,
        user=None,
        password=None,
        passfile=None,
        database=None,
        ssl="verify-full",
        service=None,
        servicefile=None,
        direct_tls=None,
        server_settings=None,
        target_session_attrs=None,
        krbsrvname=None,
        gsslib=None,
    )
    assert isinstance(params.ssl, ssl.SSLContext)
    return params.ssl


def _negotiate(client: ssl.SSLContext, ca: Path) -> str | None:
    """Complete a handshake in memory, returning the ALPN protocol the server selected."""
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(ca, ca.with_suffix(".key"))
    server.set_alpn_protocols(["postgresql"])
    client_in, client_out = ssl.MemoryBIO(), ssl.MemoryBIO()
    server_in, server_out = ssl.MemoryBIO(), ssl.MemoryBIO()
    server_side = server.wrap_bio(server_in, server_out, server_side=True)
    client_side = client.wrap_bio(client_in, client_out, server_side=False, server_hostname="otari-test-ca")
    client_done = server_done = False
    for _ in range(10):
        if not client_done:
            try:
                client_side.do_handshake()
                client_done = True
            except ssl.SSLWantReadError:
                pass
        server_in.write(client_out.read())
        if not server_done:
            try:
                server_side.do_handshake()
                server_done = True
            except ssl.SSLWantReadError:
                pass
        client_in.write(server_out.read())
        if client_done and server_done:
            return server_side.selected_alpn_protocol()
    raise AssertionError("the handshake did not complete")


def _connect_kwargs(database_url: str) -> dict[str, object]:
    """What create_async_engine would pass asyncpg.connect for ``database_url``."""
    async_url, connect_args = _to_async_url(database_url)
    _args, opts = PGDialect_asyncpg().create_connect_args(make_url(async_url))  # type: ignore[no-untyped-call]
    return {**opts, **connect_args}


def test_a_plain_url_is_unchanged() -> None:
    async_url, connect_args = _to_async_url("postgresql://otari:otari@localhost:5432/otari")
    assert async_url == "postgresql+asyncpg://otari:otari@localhost:5432/otari"
    assert connect_args == {}


def test_a_url_without_a_query_reaches_asyncpg_unchanged() -> None:
    async_url, connect_args = _to_async_url("postgresql://otari:s3cret@db.internal:5432/otari")
    assert "s3cret" in async_url
    assert make_url(async_url).query == {}
    assert connect_args == {}


def test_an_asyncpg_url_is_returned_as_given() -> None:
    url = "postgresql+asyncpg://otari:otari@localhost:5432/otari?application_name=otari"
    assert _to_async_url(url) == (url, {})


@pytest.mark.parametrize("sslmode", ["disable", "allow", "prefer", "require", "verify-ca", "verify-full"])
def test_a_mode_without_a_ca_stays_asyncpgs_own_string(sslmode: str) -> None:
    """asyncpg reads every mode itself, from its own ``~/.postgresql`` store, exactly as on main."""
    kwargs = _connect_kwargs(f"{_DATABASE}?sslmode={sslmode}")

    assert not set(kwargs) - _CONNECT_PARAMS
    assert kwargs["ssl"] == sslmode


def test_a_url_with_no_sslmode_carries_none() -> None:
    """A deployment that says nothing keeps asyncpg's default, and PGSSLMODE's say."""
    assert _to_async_url(_DATABASE)[1] == {}


@pytest.mark.parametrize(
    ("query", "verify_mode", "check_hostname"),
    [
        ("sslmode=require&sslrootcert={ca}", ssl.CERT_REQUIRED, False),
        ("sslmode=verify-ca&sslrootcert={ca}", ssl.CERT_REQUIRED, False),
        ("sslmode=verify-full&sslrootcert={ca}", ssl.CERT_REQUIRED, True),
    ],
)
def test_a_ca_file_builds_a_context(
    tmp_path: Path, query: str, verify_mode: ssl.VerifyMode, check_hostname: bool
) -> None:
    """A real context, not a stand-in: the settings are what asyncpg's handshake reads."""
    ca = _ca_file(tmp_path)

    kwargs = _connect_kwargs(f"{_DATABASE}?{query.format(ca=ca)}")

    assert not set(kwargs) - _CONNECT_PARAMS
    context = kwargs["ssl"]
    assert isinstance(context, ssl.SSLContext)
    assert context.verify_mode == verify_mode
    assert context.check_hostname is check_hostname


@pytest.mark.parametrize("sslmode", ["", "sslmode=disable", "sslmode=allow", "sslmode=prefer"])
def test_a_ca_file_below_require_is_dropped(tmp_path: Path, sslmode: str) -> None:
    """asyncpg ignores a CA below ``require``, and a context would turn ``disable`` into TLS."""
    ca = _ca_file(tmp_path)
    separator = "&" if sslmode else ""
    mode = sslmode.partition("=")[2] if sslmode else None

    async_url, connect_args = _to_async_url(f"{_DATABASE}?{sslmode}{separator}sslrootcert={ca}")

    assert connect_args == {}
    assert "sslrootcert" not in make_url(async_url).query
    assert make_url(async_url).query.get("ssl") == mode


@pytest.mark.parametrize("sslmode", ["require", "verify-ca", "verify-full"])
def test_the_named_ca_file_is_the_only_trusted_ca(tmp_path: Path, sslmode: str) -> None:
    """No stand-in: the context completes a handshake with that file's certificate, and only with it."""
    ca = _ca_file(tmp_path)

    kwargs = _connect_kwargs(f"{_DATABASE}?sslmode={sslmode}&sslrootcert={ca}")

    context = kwargs["ssl"]
    assert isinstance(context, ssl.SSLContext)
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.cert_store_stats()["x509_ca"] == 1
    _negotiate(context, ca)


@pytest.mark.parametrize("sslmode", ["require", "verify-ca", "verify-full"])
def test_a_ca_file_that_cannot_be_read_is_refused(tmp_path: Path, sslmode: str) -> None:
    missing = tmp_path / "missing.pem"
    with pytest.raises(ValueError, match=f"sslrootcert={missing}"):
        _to_async_url(f"{_DATABASE}?sslmode={sslmode}&sslrootcert={missing}")


@pytest.mark.parametrize("sslmode", ["verify-ca", "verify-full"])
def test_a_verifying_mode_without_a_ca_uses_asyncpgs_store(sslmode: str) -> None:
    """asyncpg reads ``~/.postgresql/root.crt`` for these and refuses when it is absent, as libpq does."""
    assert _to_async_url(f"{_DATABASE}?sslmode={sslmode}")[1] == {}


def test_alpn_is_announced_for_direct_tls(tmp_path: Path) -> None:
    """PostgreSQL 17's direct TLS selects its protocol by ALPN, so a context here does what asyncpg's does."""
    ca = _ca_file(tmp_path)
    kwargs = _connect_kwargs(f"{_DATABASE}?sslmode=verify-full&sslrootcert={ca}")

    context = kwargs["ssl"]
    assert isinstance(context, ssl.SSLContext)
    assert _negotiate(context, ca) == "postgresql"


def test_a_context_asyncpg_builds_announces_alpn_the_same_way(tmp_path: Path) -> None:
    """The baseline this file matches: asyncpg's own context built from the same ssl string and CA."""
    ca = _ca_file(tmp_path)
    assert _negotiate(_asyncpg_client(ca), ca) == "postgresql"


def test_application_name_becomes_a_server_setting() -> None:
    async_url, connect_args = _to_async_url(f"{_DATABASE}?application_name=otari-gateway")

    assert make_url(async_url).query == {}
    assert connect_args == {"server_settings": {"application_name": "otari-gateway"}}


def test_a_repeated_application_name_keeps_the_last() -> None:
    """asyncpg raises on a tuple, and a URL assembled by hand or by a template repeats a key."""
    async_url, connect_args = _to_async_url(f"{_DATABASE}?application_name=first&application_name=second")

    assert make_url(async_url).query == {}
    assert connect_args == {"server_settings": {"application_name": "second"}}


def test_every_parameter_together_reaches_asyncpg(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: list[str] = []
    monkeypatch.setattr(ssl.SSLContext, "load_verify_locations", lambda _self, cafile=None, **_: loaded.append(cafile))

    kwargs = _connect_kwargs(f"{_DATABASE}?sslmode=verify-full&sslrootcert={_CA}&application_name=otari")

    assert not set(kwargs) - _CONNECT_PARAMS
    assert kwargs["server_settings"] == {"application_name": "otari"}
    assert loaded == [_CA]
    context = kwargs["ssl"]
    assert isinstance(context, ssl.SSLContext)
    assert context.check_hostname is True


@pytest.mark.parametrize(
    "query",
    [
        "prepared_statement_cache_size=0",
        "target_session_attrs=read-write",
        "command_timeout=60",
        "statement_cache_size=0",
        "timeout=30",
        "ssl=require",
    ],
)
def test_a_parameter_the_driver_accepts_is_left_on_the_url(query: str) -> None:
    """These worked before this translation existed, so it may not start refusing them."""
    kwargs = _connect_kwargs(f"{_DATABASE}?{query}")

    assert not set(kwargs) - _CONNECT_PARAMS, "asyncpg.connect would raise TypeError"


@pytest.mark.parametrize(
    "key", ["sslcert=/etc/ssl/client.pem", "sslkey=/etc/ssl/client.key", "options=-csearch_path=x"]
)
def test_a_libpq_option_that_is_not_mapped_is_refused(key: str) -> None:
    with pytest.raises(ValueError, match="1 PostgreSQL parameter"):
        _to_async_url(f"{_DATABASE}?{key}")


def test_the_refusal_never_carries_the_password() -> None:
    with pytest.raises(ValueError) as refused:
        _to_async_url("postgresql://otari:s3cret@db.internal:5432/otari?sslcert=/etc/ssl/client.pem")

    assert "s3cret" not in str(refused.value)


@pytest.mark.parametrize("query", ["unrecognized=1", "sslmode=unrecognized"])
def test_the_refusal_omits_unrecognized_names_and_values(query: str) -> None:
    with pytest.raises(ValueError) as refused:
        _to_async_url(f"{_DATABASE}?{query}")

    assert "unrecognized" not in str(refused.value)


def test_a_configuring_deployment_is_refused_at_startup() -> None:
    config = GatewayConfig(database_url="postgresql://otari:otari@localhost:5432/otari?sslcert=/etc/ssl/client.pem")

    with pytest.raises(ValueError, match="1 PostgreSQL parameter"):
        init_db(config)
    reset_db()
