"""A PostgreSQL server cut down to what connecting takes: the handshake, and a scripted answer to each query.

It knows no SQL, so it shows how connections are made, kept and closed; what the statements mean is tested against
a real server.
"""

import asyncio
import datetime
import ssl
import struct
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

_SSL_REQUEST = 80877103


class Refuse(Exception):
    """Raised by an ``answer`` to send the server's error, with this code and message."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(code)
        self.code, self.message = code, message


class HangUp(Exception):
    """Raised by an ``answer`` to close the connection without a word."""


class Silence(Exception):
    """Raised by an ``answer`` to leave the query without one."""


def _message(kind: bytes, body: bytes) -> bytes:
    return kind + struct.pack("!i", len(body) + 4) + body


def _error(code: str, message: str) -> bytes:
    fields = b"".join(kind + value.encode() + b"\0" for kind, value in ((b"S", "ERROR"), (b"C", code), (b"M", message)))
    return _message(b"E", fields + b"\0")


@dataclass
class FakePostgres:
    answer: Callable[[str], None] = lambda _query: None
    refuse_sign_in: Refuse | None = None
    instead_of_sign_in: bytes | None = None
    """Said in its place, with nothing after it."""
    tls: ssl.SSLContext | None = None
    ignores_goodbye: bool = False
    port: int = 0
    opened: int = 0
    goodbyes: int = 0
    queries: list[str] = field(default_factory=list)
    server_names: list[str | None] = field(default_factory=list)
    silent: asyncio.Event = field(default_factory=asyncio.Event)
    gone: asyncio.Event = field(default_factory=asyncio.Event)
    _writers: set[asyncio.StreamWriter] = field(default_factory=set)

    @property
    def connected(self) -> int:
        return len(self._writers)

    def hang_up(self) -> None:
        for writer in self._writers:
            writer.transport.abort()

    async def serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.opened += 1
        self._writers.add(writer)
        try:
            await self._talk(reader, writer)
        except (asyncio.IncompleteReadError, OSError, HangUp):
            writer.transport.abort()
        finally:
            self._writers.discard(writer)
            self.gone.set()

    async def _talk(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        length = struct.unpack("!i", await reader.readexactly(4))[0]
        body = await reader.readexactly(length - 4)
        if struct.unpack("!i", body[:4])[0] == _SSL_REQUEST:
            writer.write(b"N" if self.tls is None else b"S")
            await writer.drain()
            if self.tls is not None:
                await writer.start_tls(self.tls)
            length = struct.unpack("!i", await reader.readexactly(4))[0]
            await reader.readexactly(length - 4)
        if self.instead_of_sign_in is not None:
            writer.write(self.instead_of_sign_in)
            await writer.drain()
            self.silent.set()
            await reader.read()
            return
        if self.refuse_sign_in is not None:
            writer.write(_error(self.refuse_sign_in.code, self.refuse_sign_in.message))
            await writer.drain()
            writer.close()
            return
        settings = {"server_version": "17.0", "client_encoding": "UTF8", "standard_conforming_strings": "on"}
        writer.write(_message(b"R", struct.pack("!i", 0)))
        for name, value in settings.items():
            writer.write(_message(b"S", f"{name}\0{value}\0".encode()))
        writer.write(_message(b"K", struct.pack("!ii", 1, 1)) + _message(b"Z", b"I"))
        await writer.drain()
        in_transaction = False
        while True:
            kind = await reader.readexactly(1)
            length = struct.unpack("!i", await reader.readexactly(4))[0]
            body = await reader.readexactly(length - 4)
            if kind == b"X":
                self.goodbyes += 1
                if self.ignores_goodbye:
                    await reader.read()
                return
            query = body.rstrip(b"\0").decode()
            self.queries.append(query)
            try:
                self.answer(query)
                in_transaction = query.startswith("BEGIN") or (in_transaction and query not in ("COMMIT", "ROLLBACK"))
                writer.write(_message(b"C", b"OK\0"))
            except Refuse as refused:
                writer.write(_error(refused.code, refused.message))
            except Silence:
                self.silent.set()
                continue
            writer.write(_message(b"Z", b"T" if in_transaction else b"I"))
            await writer.drain()


@asynccontextmanager
async def serving(fake: FakePostgres) -> AsyncIterator[FakePostgres]:
    if fake.tls is not None:
        fake.tls.sni_callback = lambda _sock, name, _context: fake.server_names.append(name)
    server = await asyncio.start_server(fake.serve, "127.0.0.1", 0)
    fake.port = server.sockets[0].getsockname()[1]
    try:
        yield fake
    finally:
        server.close()
        fake.hang_up()


@asynccontextmanager
async def tls_relay(tls: ssl.SSLContext, host: str, port: int) -> AsyncIterator[int]:
    """The port of a relay that speaks TLS and passes everything on to a real server in the clear."""

    async def copy(source: asyncio.StreamReader, sink: asyncio.StreamWriter) -> None:
        try:
            while data := await source.read(65_536):
                sink.write(data)
                await sink.drain()
        except OSError:
            pass
        finally:
            sink.close()

    async def relay(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readexactly(8)
        writer.write(b"S")
        await writer.start_tls(tls)
        onward, back = await asyncio.open_connection(host, port)
        await asyncio.gather(copy(reader, back), copy(onward, writer))

    server = await asyncio.start_server(relay, "127.0.0.1", 0)
    try:
        yield server.sockets[0].getsockname()[1]
    finally:
        server.close()


@dataclass(frozen=True)
class Certificate:
    pem: str
    private_key: str
    server_context: ssl.SSLContext


def certificate_for(name: str, folder: Path) -> Certificate:
    """A self-signed certificate, which is its own CA."""
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    certificate = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime(2020, 1, 1))
        .not_valid_after(datetime.datetime(2120, 1, 1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(name)]), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(key.public_key()),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    pem = certificate.public_bytes(serialization.Encoding.PEM).decode()
    private_key = key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    ).decode()
    (folder / "cert.pem").write_text(pem)
    (folder / "key.pem").write_text(private_key)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(folder / "cert.pem", folder / "key.pem")
    return Certificate(pem=pem, private_key=private_key, server_context=context)
