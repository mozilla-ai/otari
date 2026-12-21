import contextlib
import io
import ipaddress
import os
import tempfile
import threading
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import maxminddb

from gateway.core.country_codes import COUNTRY_CODES
from gateway.log_config import logger
from gateway.services.providers import CountryGate

if TYPE_CHECKING:
    from maxminddb.reader import Reader

    from gateway.core.config import GatewayConfig


class CountryDatabaseError(ValueError): ...


@dataclass(frozen=True)
class CountryDatabaseFile:
    database_type: str
    built_at: datetime


def _country_code(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    code = value.strip().upper()
    return code if code in COUNTRY_CODES else None


def open_country_database(path: str) -> "Reader":
    try:
        reader: Reader = maxminddb.open_database(path)
    except (OSError, maxminddb.InvalidDatabaseError) as exc:
        msg = f"client_country_database {path!r} cannot be read as a MaxMind DB file: {type(exc).__name__}"
        raise CountryDatabaseError(msg) from exc
    return reader


def inspect_country_database(content: bytes) -> CountryDatabaseFile:
    try:
        metadata = maxminddb.open_database(io.BytesIO(content), maxminddb.MODE_FD).metadata()
        built_at = datetime.fromtimestamp(metadata.build_epoch, UTC)
    except (ValueError, TypeError, OverflowError, OSError, maxminddb.InvalidDatabaseError) as exc:
        msg = "The file cannot be read as a MaxMind DB file"
        raise CountryDatabaseError(msg) from exc
    database_type = str(metadata.database_type)
    # A city file holds countries too, at five times the size; the gate reads only the country.
    if "country" not in database_type.lower() or "city" in database_type.lower():
        msg = f"The file is a {database_type!r} database, not a country database"
        raise CountryDatabaseError(msg)
    return CountryDatabaseFile(database_type=database_type, built_at=built_at)


class _Database:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._opened: tuple[str, tuple[int, int, int], Reader] | None = None
        self._failed: tuple[str, tuple[int, int, int]] | None = None
        self._missing: str | None = None

    def get(self, path: str) -> "Reader | None":
        try:
            stat = os.stat(path)
        except OSError:
            if self._missing != path:
                self._missing = path
                logger.warning("client_country_database %r cannot be read; every address has no country", path)
            return None
        self._missing = None
        version = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        opened = self._opened
        if opened is not None and opened[0] == path and opened[1] == version:
            return opened[2]
        if self._failed == (path, version):
            return None
        with self._lock:
            opened = self._opened
            if opened is not None and opened[0] == path and opened[1] == version:
                return opened[2]
            if self._failed == (path, version):
                return None
            try:
                reader = open_country_database(path)
            except CountryDatabaseError as exc:
                self._failed = (path, version)
                logger.warning("%s; every address has no country", exc)
                return None
            self._failed = None
            self._opened = (path, version, reader)
            return reader


_database = _Database()


class _StoredDatabase:
    """Swapped whole; the old reader is left to close when unreferenced, since a lookup on another
    thread may still be reading it.
    """

    def __init__(self) -> None:
        self.opened: tuple[str, str, Reader] | None = None
        self.failed: str | None = None

    @property
    def sha256(self) -> str | None:
        return self.opened[0] if self.opened is not None else None

    @property
    def reader(self) -> "Reader | None":
        return self.opened[2] if self.opened is not None else None

    def swap(self, opened: "tuple[str, str, Reader] | None") -> None:
        previous, self.opened, self.failed = self.opened, opened, None
        if previous is not None:
            # Deleting an open file is safe on POSIX; elsewhere it stays until the temporary directory is cleared.
            with contextlib.suppress(OSError):
                os.unlink(previous[1])


_stored = _StoredDatabase()


def open_stored_country_database(sha256: str, content: bytes) -> "tuple[str, str, Reader]":
    file = tempfile.NamedTemporaryFile(prefix="otari-country-", suffix=".mmdb", delete=False)
    try:
        with file:
            file.write(content)
    except OSError:
        os.unlink(file.name)
        raise
    try:
        reader: Reader = maxminddb.open_database(file.name)
    except (OSError, ValueError, maxminddb.InvalidDatabaseError) as exc:
        os.unlink(file.name)
        msg = f"The stored country file cannot be read as a MaxMind DB file: {type(exc).__name__}"
        raise CountryDatabaseError(msg) from exc
    return sha256, file.name, reader


def stored_country_database_seen(sha256: str) -> bool:
    return sha256 in (_stored.sha256, _stored.failed)


def use_stored_country_database(opened: "tuple[str, str, Reader] | None") -> None:
    _stored.swap(opened)


def stored_country_database_failed(sha256: str) -> None:
    _stored.failed = sha256


def reset_stored_country_database() -> None:
    _stored.swap(None)


def _looked_up(database: str | None, client_host: str) -> str | None:
    try:
        address = ipaddress.ip_address(client_host)
    except ValueError:
        return None
    reader = _database.get(database) if database is not None else _stored.reader
    if reader is None:
        return None
    try:
        record: Any = reader.get(address)
    except ValueError:
        return None
    except maxminddb.InvalidDatabaseError as exc:
        source = f"client_country_database {database!r}" if database is not None else "The stored country file"
        logger.warning("%s: %s; the address has no country", source, exc)
        return None
    if not isinstance(record, Mapping):
        return None
    country = record.get("country")
    return _country_code(country.get("iso_code")) if isinstance(country, Mapping) else None


def client_country(
    headers: Mapping[str, str], client_host: str | None, *, header: str | None, database: str | None
) -> str | None:
    """A present header decides alone: a non-country value such as Cloudflare's ``T1`` or ``XX``
    gives None, not an address lookup.
    """
    if header is not None:
        value = headers.get(header.lower())
        if value is not None:
            return _country_code(value)
    if client_host is not None:
        return _looked_up(database, client_host)
    return None


def request_country_gate(
    config: "GatewayConfig",
    headers: Mapping[str, str],
    client_host: str | None,
    *,
    account_countries: Iterable[str] = (),
    account_unresolved: bool = False,
    account_lookup: Callable[[], Awaitable[CountryGate]] | None = None,
    recorded_country: tuple[str | None] | None = None,
    ip_consent_closes: frozenset[str] = frozenset(),
) -> CountryGate:
    country = (
        recorded_country[0]
        if recorded_country is not None
        else client_country(
            headers, client_host, header=config.client_country_header, database=config.client_country_database
        )
    )
    return CountryGate(
        country,
        account_countries=frozenset(code for code in map(_country_code, account_countries) if code is not None),
        account_unresolved=account_unresolved,
        account_lookup=account_lookup,
        ip_consent_closes=ip_consent_closes,
    )
