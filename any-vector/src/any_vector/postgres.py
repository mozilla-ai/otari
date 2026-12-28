"""Reaching a PostgreSQL server: its address, TLS and connection pools.

asyncpg is imported on first use, so the library works without it for databases reached over HTTP.
"""

import asyncio
import re
import ssl
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import parse_qsl, quote, unquote, urlsplit

from any_vector._errors import AnyVectorError, AuthenticationError, NotFoundError, ProviderError, ProviderTimeoutError
from any_vector._postgres_replies import Allowance, CheckedTls, Replies, RowsInFlight

DEFAULT_PORT = 5432
DEFAULT_SCHEMA = "otari"
MAX_CONNECTIONS = 4
IDLE_SECONDS = 30.0
_GOODBYE_SECONDS = 2.0
MAX_POOLS = 100
MAX_CA_CERTIFICATE_CHARS = 262_144
"""Room for a cloud provider's bundle of every region's certificates."""

# Long enough for a write to finish, short enough that waiting to drop a table does not queue every reader behind it.
_LOCK_TIMEOUT_MS = 5_000
_MAX_IDENTIFIER_BYTES = 63
_SCHEMES = ("postgresql", "postgres")
_PEM_BLOCK = re.compile(r"-----BEGIN CERTIFICATE-----[A-Za-z0-9+/=\s]+-----END CERTIFICATE-----")
_HOST = re.compile(r"[A-Za-z0-9._:-]+")

SslMode = Literal["disable", "require", "verify-ca", "verify-full"]
_SSL_MODES: tuple[SslMode, ...] = ("disable", "require", "verify-ca", "verify-full")
VERIFYING_SSL_MODES: tuple[SslMode, ...] = ("verify-ca", "verify-full")

type Resolver = Callable[[str, int], Awaitable[Sequence[str]]]
"""Given a host and a port, the IP addresses that may be dialed. Asked for every new connection."""


def _identifier(value: str, what: str) -> str:
    if not value or "\0" in value or len(value.encode("utf-8", "replace")) > _MAX_IDENTIFIER_BYTES:
        raise ValueError(f"the {what} in a PostgreSQL address is 1 to {_MAX_IDENTIFIER_BYTES} bytes")
    return value


@dataclass(frozen=True)
class PostgresAddress:
    """``postgresql://user@host:port/database``, with ``schema``, ``sslmode`` and ``sslrootcert`` as parameters.

    A malformed address raises a ``ValueError`` that never quotes it, since a password can be in any part of one.
    """

    host: str
    port: int
    database: str
    user: str
    schema: str = DEFAULT_SCHEMA
    sslmode: SslMode = "verify-full"
    sslrootcert: str | None = None

    @classmethod
    def parse(cls, value: str) -> "PostgresAddress":
        address, password = cls.split(value)
        if password is not None:
            raise ValueError("a PostgreSQL address must not hold the password; pass it as api_key")
        return address

    @classmethod
    def split(cls, value: str) -> tuple["PostgresAddress", str | None]:
        """The address, and the password when the string holds one."""
        try:
            parts = urlsplit(value.strip())
            port = parts.port
            host, raw_user, raw_password = (parts.hostname or "").rstrip("."), parts.username, parts.password
            query = parse_qsl(parts.query, keep_blank_values=True, strict_parsing=bool(parts.query))
        except ValueError:
            raise ValueError(
                "a PostgreSQL address is postgresql://user@host:port/database, with special characters percent-encoded"
            ) from None
        if parts.scheme.lower() not in _SCHEMES:
            raise ValueError("a PostgreSQL address starts with postgresql://")
        if not host or not _HOST.fullmatch(host) or port == 0:
            raise ValueError("a PostgreSQL address names one host, and a port from 1 to 65535")
        raw_database = parts.path.removeprefix("/")
        # An unencoded ``/``, ``@``, ``?`` or ``#`` in a password moves part of it into the path or beyond.
        if not raw_user or not raw_database or set(raw_database) & set("/@:") or "#" in value:
            raise ValueError(
                "a PostgreSQL address names a user and a database, with special characters percent-encoded"
            )
        options = dict(query)
        if len(options) != len(query):
            raise ValueError("a PostgreSQL address gives each parameter once")
        # libpq's other two values ask for nothing: ``prefer`` is its default.
        if options.pop("channel_binding", "prefer") not in ("prefer", "disable"):
            raise ValueError("a PostgreSQL address must not require channel_binding, which is not supported; remove it")
        schema = options.pop("schema", DEFAULT_SCHEMA)
        sslmode = options.pop("sslmode", "verify-full")
        sslrootcert = options.pop("sslrootcert", None)
        if options:
            raise ValueError("a PostgreSQL address takes only the parameters schema, sslmode and sslrootcert")
        if sslmode not in _SSL_MODES:
            raise ValueError(f"sslmode must be one of {', '.join(_SSL_MODES)}")
        if sslrootcert and sslmode not in VERIFYING_SSL_MODES:
            raise ValueError("sslrootcert is read only with sslmode verify-ca or verify-full")
        address = cls(
            host=host.lower(),
            port=port or DEFAULT_PORT,
            database=_identifier(unquote(raw_database), "database"),
            user=_identifier(unquote(raw_user), "user"),
            schema=_identifier(schema, "schema"),
            sslmode=sslmode,
            sslrootcert=sslrootcert or None,
        )
        if address.schema.lower().startswith("pg_") or address.schema == "information_schema":
            raise ValueError("schema must not be one of PostgreSQL's own")
        password = unquote(raw_password) if raw_password else None
        if password is not None and "\0" in password:
            raise ValueError("the password in a PostgreSQL address must not hold a NUL character")
        return address, password

    @property
    def server(self) -> str:
        """The server alone: two databases on one share its connection limit."""
        return f"postgresql://{self._netloc}"

    @property
    def location(self) -> str:
        """Where the tables are, whoever signs in and however."""
        text = f"{self.server}/{quote(self.database, safe='')}"
        return text if self.schema == DEFAULT_SCHEMA else f"{text}?schema={quote(self.schema, safe='')}"

    @property
    def _netloc(self) -> str:
        return f"[{self.host}]:{self.port}" if ":" in self.host else f"{self.host}:{self.port}"

    def __str__(self) -> str:
        """Every spelling of one address reads the same. Without the password, which an address never holds."""
        text = f"postgresql://{quote(self.user, safe='')}@{self._netloc}/{quote(self.database, safe='')}"
        parameters = []
        if self.schema != DEFAULT_SCHEMA:
            parameters.append(f"schema={quote(self.schema, safe='')}")
        if self.sslmode != "verify-full":
            parameters.append(f"sslmode={self.sslmode}")
        if self.sslrootcert is not None:
            parameters.append(f"sslrootcert={quote(self.sslrootcert, safe='')}")
        return f"{text}?{'&'.join(parameters)}" if parameters else text


def check_ca_certificate(pem: str) -> str:
    """``pem`` with only its certificates kept, one after another.

    Raises:
        ValueError: it holds anything but certificates and comments, a private key above all. Never quotes it.
    """
    if len(pem) > MAX_CA_CERTIFICATE_CHARS:
        raise ValueError(f"ca_certificate is at most {MAX_CA_CERTIFICATE_CHARS} characters")
    blocks = _PEM_BLOCK.findall(pem)
    if not blocks or "-----" in _PEM_BLOCK.sub("", pem):
        raise ValueError("ca_certificate must be one or more PEM certificates and nothing else")
    kept = "\n".join(blocks) + "\n"
    try:
        ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT).load_verify_locations(cadata=kept)
    except (ssl.SSLError, ValueError):
        raise ValueError("ca_certificate holds a certificate that cannot be read") from None
    return kept


class _NamedContext(ssl.SSLContext):
    """asyncpg checks the certificate against the host it dials, which is an IP address already resolved and
    allowed. This checks it against the name the address gives, and sends that name to the server. What the server
    answers is checked against ``Replies``.
    """

    server_name: str
    allowance: Allowance
    replies: Replies
    """Those of the connection made last."""
    sslobject_class = CheckedTls

    def wrap_bio(
        self,
        incoming: ssl.MemoryBIO,
        outgoing: ssl.MemoryBIO,
        server_side: bool = False,
        server_hostname: str | bytes | None = None,
        session: ssl.SSLSession | None = None,
    ) -> ssl.SSLObject:
        given = ssl.MemoryBIO()
        tls = super().wrap_bio(given, outgoing, server_side, self.server_name, session)
        assert isinstance(tls, CheckedTls)
        tls.arrived, tls.given = incoming, given
        tls.replies = self.replies = Replies(self.allowance)
        return tls


def tls_context(
    address: PostgresAddress, ca_certificate: str | None, allowance: Allowance | None = None
) -> _NamedContext | None:
    """None for ``sslmode=disable``. A CA given replaces the system's, as ``sslrootcert`` does in libpq."""
    if address.sslmode == "disable":
        return None
    context = _NamedContext(ssl.PROTOCOL_TLS_CLIENT)
    context.server_name = address.host
    context.allowance = allowance or Allowance()
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    # For TLS 1.2, which some poolers and hosted databases still speak: only key exchanges of a fixed size.
    context.set_ciphers("ECDHE+AESGCM:ECDHE+CHACHA20")
    context.options |= ssl.OP_NO_RENEGOTIATION
    context.set_alpn_protocols(["postgresql"])
    context.check_hostname = address.sslmode == "verify-full"
    if address.sslmode == "require":
        context.verify_mode = ssl.CERT_NONE
        return context
    try:
        if ca_certificate is not None:
            context.load_verify_locations(cadata=ca_certificate)
        elif address.sslrootcert is not None:
            context.load_verify_locations(cafile=address.sslrootcert)
        else:
            context.load_default_certs()
    except (OSError, ValueError):
        raise _SetupError("the CA certificate of a PostgreSQL address could not be read") from None
    return context


class _SetupError(ValueError):
    """Something wrong on this side, in words of ours."""


@dataclass(frozen=True)
class PostgresServer:
    """One sign-in: what a pool is kept for."""

    address: PostgresAddress
    password: str = field(repr=False)
    ca_certificate: str | None = field(default=None, repr=False)

    def __repr__(self) -> str:
        return "PostgresServer()"


class _Entry:
    """The connections of one sign-in: those open, and among them those free to use again."""

    def __init__(self, server: PostgresServer, max_connections: int) -> None:
        self.server = server
        self.slots = asyncio.Semaphore(max_connections)
        self.open: dict[Any, Replies | None] = {}
        self.free: list[tuple[Any, asyncio.TimerHandle]] = []
        self.active = 0
        self.extension: tuple[str, tuple[int, int, int]] | None = None

    def take(self) -> Any | None:
        while self.free:
            connection, timer = self.free.pop()
            timer.cancel()
            if not connection.is_closed():
                return connection
            self.open.pop(connection, None)
        return None

    def end(self, connection: Any) -> None:
        self.open.pop(connection, None)
        if not connection.is_closed():
            connection.terminate()

    def end_free(self) -> None:
        while (connection := self.take()) is not None:
            self.end(connection)

    def end_all(self) -> None:
        self.end_free()
        for connection in list(self.open):
            self.end(connection)


class Session:
    """One transaction. ``extension`` stays what it is for all of it, and is remembered with the pool for the next."""

    def __init__(self, connection: Any, entry: _Entry, extension: tuple[str, tuple[int, int, int]] | None) -> None:
        self._connection = connection
        self._entry = entry
        self._extension = extension

    @property
    def extension(self) -> tuple[str, tuple[int, int, int]] | None:
        return self._extension

    @extension.setter
    def extension(self, value: tuple[str, tuple[int, int, int]]) -> None:
        self._extension = self._entry.extension = value

    async def run(self, statements: str) -> None:
        await self._connection.execute(statements)

    async def rows(self, statement: str, *values: Any) -> list[Any]:
        return list(await self._connection.fetch(statement, *values))

    async def row(self, statement: str, *values: Any) -> Any:
        return await self._connection.fetchrow(statement, *values)


class PostgresPools:
    """A small pool per database and sign-in, for one event loop.

    ``resolve`` decides which IP addresses a host may be dialed at, and with ``verified_only`` an address that asks
    for less than TLS verified against its host name, or for a CA file on this machine, is refused: both are for
    addresses the host does not control.

    ``max_row_bytes`` bounds the rows held by all the calls under way together. Past it, the call holding the most ends
    with the tag ``busy``. None leaves them unbounded, for a server the host runs.

    ``max_pools`` bounds the sign-ins whose connections are kept, never the calls: refusing one would let whoever
    holds the rest open shut everyone else out.
    """

    def __init__(
        self,
        *,
        resolve: Resolver | None = None,
        verified_only: bool = False,
        max_connections: int = MAX_CONNECTIONS,
        idle_seconds: float = IDLE_SECONDS,
        max_pools: int = MAX_POOLS,
        max_row_bytes: int | None = None,
    ) -> None:
        self._rows = None if max_row_bytes is None else RowsInFlight(max_row_bytes)
        self._resolve = resolve
        self._verified_only = verified_only
        self._max_connections = max_connections
        self._idle_seconds = idle_seconds
        self._max_pools = max_pools
        self._entries: OrderedDict[PostgresServer, _Entry] = OrderedDict()
        self._goodbyes: set[asyncio.Task[None]] = set()
        self._closed = False

    @property
    def is_closed(self) -> bool:
        return self._closed

    def check(self, address: PostgresAddress) -> None:
        if self._verified_only and (address.sslmode != "verify-full" or address.sslrootcert is not None):
            raise ValueError("this PostgreSQL address must verify the server, with no sslmode or sslrootcert")

    async def run[T](
        self,
        provider: str,
        server: PostgresServer,
        work: Callable[[Session], Awaitable[T]],
        *,
        timeout: float,
        ends: float | None = None,
    ) -> T:
        """Run ``work`` in a transaction of its own, ended by ``timeout`` on both sides, or at ``ends`` on the event
        loop's clock when a call has several.

        ``work`` may run twice, though it is never sent to be committed twice: a connection kept from an earlier call
        can turn out to have been closed since, and is then replaced once. One lost during COMMIT is an error, since
        the work may have been kept.
        """
        self.check(server.address)
        if self._closed:
            raise ProviderError(provider, None, "network")
        entry = self._entries.setdefault(server, _Entry(server, self._max_connections))
        self._entries.move_to_end(server)
        entry.active += 1
        self._drop_unused()
        ends = asyncio.get_running_loop().time() + timeout if ends is None else ends
        allowance = Allowance(self._rows)
        failure: AnyVectorError | None = None
        try:
            for again in (False, True):
                # Each attempt ends, and lets go of what it read, before the next.
                failure, deadline = None, asyncio.timeout_at(ends)
                try:
                    async with deadline:
                        return await self._once(entry, work, ends, allowance, again)
                except (AnyVectorError, _SetupError):
                    raise
                except Exception as exc:
                    if allowance.refused is not None:
                        failure = ProviderError(provider, None, allowance.refused)
                    elif deadline.expired():
                        failure = ProviderTimeoutError(provider)
                    elif not isinstance(exc, _OnceMore):
                        # Everything the driver raises, down to a parsing error: any of it can quote the server's text.
                        failure = _failure(provider, exc)
                if failure is not None:
                    break
        finally:
            allowance.done()
            entry.active -= 1
            self._drop_unused()
        # Outside the handler, so the driver's exception is not kept as the context.
        raise failure or ProviderError(provider, None, "network")

    async def _once[T](
        self, entry: _Entry, work: Callable[[Session], Awaitable[T]], ends: float, allowance: Allowance, again: bool
    ) -> T:
        async with entry.slots:
            self._still_open()
            connection = entry.take()
            reused = connection is not None
            if connection is None:
                connection, replies = await self._dial(entry.server, allowance)
                if self._closed:
                    connection.terminate()
                self._still_open()
                entry.open[connection] = replies
            elif (replies := entry.open[connection]) is not None:
                replies.allowance = allowance
            allowance.cut = lambda: entry.end(connection)
            timeout = ends - asyncio.get_running_loop().time()
            # A second attempt relies on nothing from an earlier call, so what the server refuses then is its answer.
            remembered = None if again else entry.extension
            keep = committing = False
            # Cuts the socket at the deadline, so that nothing outlasts the call.
            cut = asyncio.get_running_loop().call_at(ends, entry.end, connection)
            try:
                # Named, since the role or the database can have another isolation level as its default, under which a
                # caller that waited for a lock does not see what its holder committed.
                await connection.execute(
                    "BEGIN ISOLATION LEVEL READ COMMITTED; "
                    f"SET LOCAL statement_timeout = {max(1, int(timeout * 1000))}; "
                    f"SET LOCAL lock_timeout = {_LOCK_TIMEOUT_MS}"
                )
                result = await work(Session(connection, entry, remembered))
                committing = True
                await connection.execute("COMMIT")
                keep = True
                return result
            except Exception as exc:
                code = getattr(exc, "sqlstate", None)
                closed = connection.is_closed()
                if not closed and (isinstance(exc, AnyVectorError) or code is not None):
                    # The server answered and is idle, so the connection is good for the next call.
                    try:
                        await connection.execute("ROLLBACK")
                        keep = True
                    except Exception:
                        keep = False
                    if remembered is not None and code in (*_UNKNOWN_NAME, _NOT_PERMITTED):
                        if entry.extension is remembered:
                            entry.extension = None
                        if code != _NOT_PERMITTED:
                            raise _OnceMore from None
                elif (
                    reused
                    and not committing
                    and (closed or isinstance(exc, OSError))
                    and not isinstance(exc, TimeoutError)
                ):
                    entry.end_free()
                    raise _OnceMore from None
                raise
            finally:
                cut.cancel()
                # A cancelled call's connection is never kept: the server may still be running its statement, which
                # ends by itself at statement_timeout and is then rolled back.
                if keep and not self._closed and not connection.is_closed():
                    timer = asyncio.get_running_loop().call_later(self._idle_seconds, self._expire, entry, connection)
                    entry.free.append((connection, timer))
                else:
                    entry.end(connection)

    def _still_open(self) -> None:
        if self._closed:
            raise ConnectionError("the pools were closed")

    def _expire(self, entry: _Entry, connection: Any) -> None:
        entry.free = [(kept, timer) for kept, timer in entry.free if kept is not connection]

        async def say_goodbye() -> None:
            try:
                # Bounded, since the server decides when it closes its side.
                await connection.close(timeout=_GOODBYE_SECONDS)
            except Exception:
                pass
            finally:
                entry.end(connection)

        task = asyncio.get_running_loop().create_task(say_goodbye())
        self._goodbyes.add(task)
        task.add_done_callback(self._goodbyes.discard)

    def _drop_unused(self) -> None:
        for server in [server for server, entry in self._entries.items() if entry.active == 0]:
            if len(self._entries) <= self._max_pools:
                return
            self._entries.pop(server).end_all()

    async def _dial(self, server: PostgresServer, allowance: Allowance) -> tuple[Any, Replies | None]:
        asyncpg = _driver()
        address = server.address
        context = tls_context(address, server.ca_certificate, allowance)
        hosts = [address.host] if self._resolve is None else list(await self._resolve(address.host, address.port))
        if not hosts:
            raise ConnectionError("the host has no address that may be dialed")
        connection = await asyncpg.connect(
            host=hosts,
            port=address.port,
            user=address.user,
            password=server.password,
            database=address.database,
            ssl=False if context is None else context,
            # Named, so that the PG* variables of this process change nothing about someone else's server.
            direct_tls=False,
            target_session_attrs="any",
            # A pooler in transaction mode hands each transaction to another session, which knows no statement
            # prepared before.
            statement_cache_size=0,
            server_settings={"application_name": "any-vector"},
        )
        return connection, None if context is None else context.replies

    async def aclose(self) -> None:
        self._closed = True
        entries = list(self._entries.values())
        self._entries.clear()
        for entry in entries:
            entry.end_all()
        for task in list(self._goodbyes):
            task.cancel()
        await asyncio.gather(*self._goodbyes, return_exceptions=True)


class _OnceMore(Exception):
    """What the call relied on from an earlier one is gone, before anything was committed."""


# An undefined type, operator or schema: the extension was moved to another one.
_UNKNOWN_NAME = ("42704", "42883", "3F000")
# Nearly always about a table. It can also be the schema the extension was in, so the next call looks for it again.
_NOT_PERMITTED = "42501"


def _driver() -> Any:
    try:
        import asyncpg  # type: ignore[import-untyped]
    except ImportError:
        raise _SetupError("PostgreSQL needs asyncpg: install any-vector[pgvector]") from None
    return asyncpg


_BY_CODE = {
    "3D000": "database_not_found",
    "25006": "read_only",
    "42501": "permission_denied",
    "53100": "server_error",
    "53200": "server_error",
    "55P03": "conflict",
}
_BY_CLASS = {
    "08": "network",
    "23": "conflict",
    "40": "conflict",
    "53": "rate_limited",
    "57": "server_error",
    "58": "server_error",
    "XX": "server_error",
}


def _failure(provider: str, exc: Exception) -> AnyVectorError:
    """Only the five-character code of a server's error is read: its message quotes rows, and is the server's to
    write."""
    code = getattr(exc, "sqlstate", None)
    if isinstance(exc, TimeoutError) or code == "57014":
        return ProviderTimeoutError(provider)
    if isinstance(exc, ssl.SSLCertVerificationError):
        return ProviderError(provider, None, "certificate_refused")
    if isinstance(code, str):
        if code.startswith("28"):
            return AuthenticationError(provider, None)
        if code in ("42P01", "3F000"):
            return NotFoundError(provider, None)
        return ProviderError(provider, None, _BY_CODE.get(code) or _BY_CLASS.get(code[:2], "bad_request"))
    if isinstance(exc, OSError | EOFError):
        return ProviderError(provider, None, "network")
    if type(exc).__module__.startswith("asyncpg"):
        return ProviderError(provider, None, "bad_request" if isinstance(exc, ValueError) else "network")
    return ProviderError(provider, None, "unexpected_response")
