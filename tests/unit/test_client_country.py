"""The country a request comes from: a trusted proxy's header, else the address looked up in a local file."""

import tempfile
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from _mmdb_support import write_country_database
from gateway.core.config import GatewayConfig
from gateway.log_config import logger
from gateway.main import _validate_client_country_database
from gateway.services.inference import (
    CountryDatabaseError,
    _client_country,
    client_country,
    open_country_database,
    request_country_gate,
)


@pytest.fixture
def database(tmp_path: Path) -> str:
    return str(write_country_database(tmp_path / "countries.mmdb", {"192.0.2.0/24": "DE", "198.51.100.0/24": "US"}))


def test_the_address_is_looked_up_in_the_database(database: str) -> None:
    assert client_country({}, "192.0.2.7", header=None, database=database) == "DE"


def test_an_address_the_database_does_not_hold_has_no_country(database: str) -> None:
    assert client_country({}, "203.0.113.1", header=None, database=database) is None


def test_a_client_that_is_not_an_address_has_no_country(database: str) -> None:
    assert client_country({}, "testclient", header=None, database=database) is None
    assert client_country({}, None, header=None, database=database) is None


def test_the_trusted_header_wins_over_the_database(database: str) -> None:
    headers = {"cf-ipcountry": "fr"}

    assert client_country(headers, "192.0.2.7", header="CF-IPCountry", database=database) == "FR"


def test_a_missing_header_falls_back_to_the_database(database: str) -> None:
    assert client_country({}, "198.51.100.1", header="CF-IPCountry", database=database) == "US"


@pytest.mark.parametrize("value", ["T1", "XX", "", "DEU", "1"])
def test_a_header_value_that_is_no_country_code_is_no_country(value: str) -> None:
    assert client_country({"cf-ipcountry": value}, "192.0.2.7", header="CF-IPCountry", database=None) is None


def test_a_code_the_database_gives_no_country_is_no_country(tmp_path: Path) -> None:
    # DB-IP gives ZZ to an address it cannot place.
    path = write_country_database(tmp_path / "countries.mmdb", {"192.0.2.0/24": "ZZ"})

    assert client_country({}, "192.0.2.7", header=None, database=str(path)) is None


def test_no_source_gives_no_country() -> None:
    assert client_country({"cf-ipcountry": "DE"}, "192.0.2.7", header=None, database=None) is None


def test_a_replaced_file_is_read_again(tmp_path: Path) -> None:
    path = tmp_path / "countries.mmdb"
    write_country_database(path, {"192.0.2.0/24": "DE"})
    assert client_country({}, "192.0.2.7", header=None, database=str(path)) == "DE"

    write_country_database(tmp_path / "next.mmdb", {"192.0.2.0/24": "NL"}).replace(path)

    assert client_country({}, "192.0.2.7", header=None, database=str(path)) == "NL"


def test_a_file_that_failed_is_not_opened_again_until_it_is_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "countries.mmdb"
    path.write_bytes(b"not a database")
    opened: list[str] = []

    def counting_open(database: str) -> object:
        opened.append(database)
        return open_country_database(database)

    monkeypatch.setattr(_client_country, "open_country_database", counting_open)

    assert client_country({}, "192.0.2.7", header=None, database=str(path)) is None
    assert client_country({}, "192.0.2.7", header=None, database=str(path)) is None
    assert len(opened) == 1

    write_country_database(tmp_path / "next.mmdb", {"192.0.2.0/24": "NL"}).replace(path)

    assert client_country({}, "192.0.2.7", header=None, database=str(path)) == "NL"
    assert len(opened) == 2


def test_a_missing_file_is_logged_once_until_it_is_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    warnings: list[object] = []
    monkeypatch.setattr(logger, "warning", lambda *args: warnings.append(args))
    path = tmp_path / "countries.mmdb"

    assert client_country({}, "192.0.2.7", header=None, database=str(path)) is None
    assert client_country({}, "192.0.2.7", header=None, database=str(path)) is None
    assert len(warnings) == 1

    write_country_database(path, {"192.0.2.0/24": "DE"})
    assert client_country({}, "192.0.2.7", header=None, database=str(path)) == "DE"
    path.unlink()

    assert client_country({}, "192.0.2.7", header=None, database=str(path)) is None
    assert len(warnings) == 2


def test_a_damaged_record_has_no_country(tmp_path: Path) -> None:
    path = write_country_database(tmp_path / "countries.mmdb", {"192.0.2.0/24": "DE"})
    raw = path.read_bytes()
    # The record's first bytes, after the 16-byte separator, become an extended type that does not exist.
    record = raw.index(b"\x00" * 16 + b"\xe1") + 16
    path.write_bytes(raw[:record] + b"\x00\xff" + raw[record + 2 :])

    assert client_country({}, "192.0.2.7", header=None, database=str(path)) is None


def test_opening_a_missing_file_says_which_setting(tmp_path: Path) -> None:
    with pytest.raises(CountryDatabaseError, match="client_country_database"):
        open_country_database(str(tmp_path / "missing.mmdb"))


def test_opening_a_file_that_is_no_database_fails(tmp_path: Path) -> None:
    path = tmp_path / "countries.mmdb"
    path.write_bytes(b"not a database")

    with pytest.raises(CountryDatabaseError, match="client_country_database"):
        open_country_database(str(path))


def test_the_sources_are_off_by_default() -> None:
    config = GatewayConfig()

    assert config.client_country_header is None
    assert config.client_country_database is None


def test_a_blank_source_is_off() -> None:
    config = GatewayConfig(client_country_header="  ", client_country_database="")

    assert config.client_country_header is None
    assert config.client_country_database is None


def test_a_header_that_is_no_header_name_is_refused() -> None:
    with pytest.raises(ValidationError, match="client_country_header"):
        GatewayConfig(client_country_header="CF IPCountry")


def test_startup_refuses_a_database_it_cannot_read(tmp_path: Path) -> None:
    config = GatewayConfig(client_country_database=str(tmp_path / "missing.mmdb"))

    with pytest.raises(ValueError, match="client_country_database"):
        _validate_client_country_database(config)


def test_startup_accepts_a_readable_database(database: str) -> None:
    _validate_client_country_database(GatewayConfig(client_country_database=database))


def test_a_country_file_is_inspected_from_its_metadata(tmp_path: Path) -> None:
    path = write_country_database(
        tmp_path / "countries.mmdb", {"192.0.2.0/24": "DE"}, database_type="DBIP-Country-Lite"
    )

    inspected = _client_country.inspect_country_database(path.read_bytes())

    assert inspected.database_type == "DBIP-Country-Lite"
    assert inspected.built_at == datetime.fromtimestamp(1, UTC)


@pytest.mark.parametrize("database_type", ["GeoLite2-City", "DBIP-City-Lite", "GeoLite2-ASN"])
def test_a_file_that_is_no_country_file_is_refused(tmp_path: Path, database_type: str) -> None:
    path = write_country_database(tmp_path / "other.mmdb", {"192.0.2.0/24": "DE"}, database_type=database_type)

    with pytest.raises(CountryDatabaseError, match="not a country database"):
        _client_country.inspect_country_database(path.read_bytes())


@pytest.mark.parametrize("content", [b"", b"not a database", b"\xab\xcd\xefMaxMind.com"])
def test_bytes_that_are_no_database_are_refused(content: bytes) -> None:
    with pytest.raises(CountryDatabaseError, match="MaxMind DB"):
        _client_country.inspect_country_database(content)


def test_a_stored_file_that_cannot_be_flushed_leaves_no_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The buffered tail is written on close, so a full disk can fail there rather than in ``write``."""
    real = tempfile.NamedTemporaryFile

    class _FullDisk:
        def __init__(self, *, prefix: str, suffix: str, delete: bool) -> None:
            self._file = real(dir=tmp_path, prefix=prefix, suffix=suffix, delete=delete)
            self.name = self._file.name

        def __enter__(self) -> "_FullDisk":
            return self

        def __exit__(self, *_: object) -> None:
            self._file.close()
            raise OSError(28, "No space left on device")

        def write(self, content: bytes) -> int:
            return len(content)

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", _FullDisk)

    with pytest.raises(OSError, match="No space left"):
        _client_country.open_stored_country_database("sha", b"content")

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("answer", "countries"),
    [({"de"}, {"DE"}), (set(), set()), ({"XX"}, set()), ({"Germany", "gr", "US"}, {"GR", "US"})],
)
def test_the_gate_holds_the_accounts_countries_as_codes_or_not_at_all(answer: set[str], countries: set[str]) -> None:
    config = GatewayConfig(client_country_header="CF-IPCountry")

    gate = request_country_gate(config, {"cf-ipcountry": "US"}, None, account_countries=answer)

    assert (gate.country, gate.account_countries, gate.account_unresolved) == ("US", frozenset(countries), False)


def test_the_gate_records_an_account_the_port_could_not_resolve() -> None:
    config = GatewayConfig(client_country_header="CF-IPCountry")

    gate = request_country_gate(config, {"cf-ipcountry": "US"}, None, account_unresolved=True)

    assert (gate.country, gate.account_countries, gate.account_unresolved) == ("US", frozenset(), True)
