from __future__ import annotations

import uuid
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pytest
from any_llm import LLMProvider

from gateway.core.config import GatewayConfig
from gateway.core.unit_of_work import UnitOfWork
from gateway.exceptions.files_exceptions import (
    AttachedFileExpiresTooSoonError,
    ProviderUploadDisabledError,
    ProviderUploadFailedError,
)
from gateway.models.files import FileProviderCopy
from gateway.ports.file_storage_port import FileStoragePort
from gateway.ports.provider_file_port import ProviderFilePort
from gateway.repositories.files import FileProviderCopyRepository
from gateway.services.files import FileBackends, StagedFile
from gateway.services.files._provider_uploads import ProviderCopies
from gateway.types.provider_account import ProviderAccount, ResolvedCredential
from gateway.types.provider_file import ProviderCopyReceipt

_STAGED = StagedFile(file_id="file-1", filename="report.csv", mime_type="text/csv", storage_ref="ref-1")
_WORKSPACE = uuid.uuid4()
_ACCOUNT = ProviderAccount(provider=LLMProvider.ANTHROPIC, instance="anthropic", workspace_id=_WORKSPACE, identity="a1")
_CREDENTIAL = ResolvedCredential(api_key="sk-test")


class _Copies:
    def __init__(self, *rows: FileProviderCopy, confirms: bool = True) -> None:
        self.rows = list(rows)
        self.events: list[str] = []
        self.lookups: list[tuple[list[str], str]] = []
        self._confirms = confirms

    async def usable(
        self, file_ids: list[str], account_identity: str, *, expiring_after: datetime
    ) -> dict[str, FileProviderCopy]:
        self.lookups.append((list(file_ids), account_identity))
        return {
            row.file_id: row
            for row in self.rows
            if row.file_id in file_ids
            and row.account_identity == account_identity
            and row.pending_since is None
            and row.expires_at is not None
            and row.expires_at > expiring_after
        }

    async def reserve(self, copy: FileProviderCopy) -> None:
        self.events.append("reserve")
        self.rows.append(copy)

    async def confirm(self, copy_id: uuid.UUID, *, provider_file_id: str, expires_at: datetime) -> bool:
        self.events.append("confirm")
        if not self._confirms:
            return False
        row = self._row(copy_id)
        row.provider_file_id, row.expires_at, row.pending_since = provider_file_id, expires_at, None
        return True

    async def cancel(self, copy_id: uuid.UUID) -> None:
        self.events.append("cancel")
        self.rows = [row for row in self.rows if row.id != copy_id]

    def _row(self, copy_id: uuid.UUID) -> FileProviderCopy:
        return next(row for row in self.rows if row.id == copy_id)

    @property
    def confirmed(self) -> list[FileProviderCopy]:
        return [row for row in self.rows if row.pending_since is None]


class _Uow:
    async def __aenter__(self) -> _Uow:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None


class _Store:
    def __init__(self) -> None:
        self.reads = 0

    async def get(self, storage_ref: str) -> bytes:
        self.reads += 1
        return b"id,value\n1,2\n"


class _Client:
    def __init__(
        self,
        metadata: ProviderCopyReceipt | None = None,
        error: Exception | None = None,
        accept_delay: timedelta | None = None,
    ) -> None:
        self._metadata = metadata
        self._error = error
        self._accept_delay = accept_delay
        self.uploads: list[dict[str, Any]] = []
        self.discarded: list[str] = []
        self.gone: set[str] = set()
        self.asked_held: list[str] = []
        self.closed = False
        self.provider = "anthropic"

    async def upload(self, data: bytes, *, filename: str, mime_type: str, expires_in: int) -> ProviderCopyReceipt:
        self.uploads.append({"data": data, "filename": filename, "mime_type": mime_type, "expires_in": expires_in})
        if self._error is not None:
            raise self._error
        if self._accept_delay is not None:
            accepted = datetime.now(UTC) + self._accept_delay
            return ProviderCopyReceipt(file_id="file_new", expires_at=accepted + timedelta(seconds=expires_in))
        if self._metadata is not None:
            return self._metadata
        return ProviderCopyReceipt(file_id=f"file_new_{len(self.uploads)}")

    async def discard(self, provider_file_id: str) -> bool:
        self.discarded.append(provider_file_id)
        return True

    async def holds(self, provider_file_id: str) -> bool:
        self.asked_held.append(provider_file_id)
        return provider_file_id not in self.gone

    async def aclose(self) -> None:
        self.closed = True


def _confirmed(expires_at: datetime, *, identity: str = "a1", provider_file_id: str = "file_old") -> FileProviderCopy:
    return FileProviderCopy(
        id=uuid.uuid4(),
        file_id=_STAGED.file_id,
        account_identity=identity,
        provider="anthropic",
        provider_instance="anthropic",
        credential_workspace_id=_WORKSPACE,
        provider_file_id=provider_file_id,
        expires_at=expires_at,
    )


def _copies_service(
    monkeypatch: pytest.MonkeyPatch,
    *,
    copies: _Copies,
    store: _Store | None = None,
    client: _Client | None = None,
    config: GatewayConfig | None = None,
) -> ProviderCopies:
    ready = client or _Client()

    class _ProviderFiles:
        def serves(self, provider: LLMProvider) -> bool:
            return True

        def open_session(self, **_kwargs: object) -> _Client:
            return ready

    backends = FileBackends(
        storage=cast(FileStoragePort, store or _Store()), provider_files=cast(ProviderFilePort, _ProviderFiles())
    )
    return ProviderCopies(
        cast(UnitOfWork, _Uow()), cast(FileProviderCopyRepository, copies), backends, config or GatewayConfig()
    )


async def _file_ids(service: ProviderCopies, *files: StagedFile, account: ProviderAccount = _ACCOUNT) -> dict[str, str]:
    return await service.file_ids_for(list(files) or [_STAGED], account, _CREDENTIAL)


@pytest.mark.asyncio
async def test_a_copy_with_time_left_in_the_same_account_is_reused(monkeypatch: pytest.MonkeyPatch) -> None:
    copies = _Copies(_confirmed(datetime.now(UTC) + timedelta(hours=1)))
    store = _Store()

    ids = await _file_ids(_copies_service(monkeypatch, copies=copies, store=store))

    assert ids == {"file-1": "file_old"}
    assert store.reads == 0
    assert copies.events == []


@pytest.mark.asyncio
async def test_a_copy_in_another_account_is_not_reused(monkeypatch: pytest.MonkeyPatch) -> None:
    copies = _Copies(_confirmed(datetime.now(UTC) + timedelta(hours=1), identity="a0"))
    client = _Client(ProviderCopyReceipt(file_id="file_new"))

    ids = await _file_ids(_copies_service(monkeypatch, copies=copies, client=client))

    assert ids == {"file-1": "file_new"}
    assert copies.lookups == [(["file-1"], "a1")]


@pytest.mark.asyncio
async def test_a_copy_about_to_expire_is_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    copies = _Copies(_confirmed(datetime.now(UTC) + timedelta(minutes=1)))
    client = _Client(ProviderCopyReceipt(file_id="file_new"))

    ids = await _file_ids(_copies_service(monkeypatch, copies=copies, client=client))

    assert ids == {"file-1": "file_new"}


@pytest.mark.asyncio
async def test_a_copy_is_reserved_before_it_is_uploaded_and_confirmed_after(monkeypatch: pytest.MonkeyPatch) -> None:
    copies = _Copies()
    client = _Client(ProviderCopyReceipt(file_id="file_new"))

    await _file_ids(_copies_service(monkeypatch, copies=copies, client=client))

    assert copies.events == ["reserve", "confirm"]
    [row] = copies.confirmed
    assert (row.account_identity, row.provider_instance, row.credential_workspace_id) == ("a1", "anthropic", _WORKSPACE)
    assert row.provider_file_id == "file_new"
    assert client.closed


@pytest.mark.asyncio
async def test_several_files_are_looked_up_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    copies = _Copies(_confirmed(datetime.now(UTC) + timedelta(hours=1)))
    second = replace(_STAGED, file_id="file-2", storage_ref="ref-2")

    ids = await _file_ids(_copies_service(monkeypatch, copies=copies), _STAGED, second)

    assert copies.lookups == [(["file-1", "file-2"], "a1")]
    assert ids["file-1"] == "file_old"
    assert ids["file-2"].startswith("file_new")


@pytest.mark.asyncio
async def test_an_upload_asks_for_the_configured_lifetime(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _Client(ProviderCopyReceipt(file_id="file_new"))
    config = GatewayConfig(files_provider_upload_ttl_hours=6)

    await _file_ids(_copies_service(monkeypatch, copies=_Copies(), client=client, config=config))

    assert client.uploads[0]["expires_in"] == 6 * 3600
    assert client.uploads[0]["filename"] == "report.csv"


@pytest.mark.asyncio
async def test_the_row_keeps_an_earlier_expiry_the_provider_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    copies = _Copies()
    reported = datetime.now(UTC) + timedelta(minutes=30)
    client = _Client(ProviderCopyReceipt(file_id="file_new", expires_at=reported))

    await _file_ids(_copies_service(monkeypatch, copies=copies, client=client))

    assert copies.confirmed[0].expires_at == reported
    assert client.discarded == []


@pytest.mark.asyncio
async def test_a_deployment_that_makes_no_copies_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _Store()
    copies = _Copies()
    config = GatewayConfig(files_provider_upload_enabled=False)

    with pytest.raises(ProviderUploadDisabledError):
        await _file_ids(_copies_service(monkeypatch, copies=copies, store=store, config=config))

    assert store.reads == 0
    assert copies.events == []


@pytest.mark.asyncio
async def test_a_provider_that_will_not_take_the_copy_leaves_no_reservation(monkeypatch: pytest.MonkeyPatch) -> None:
    copies = _Copies()
    client = _Client(error=ProviderUploadFailedError())

    with pytest.raises(ProviderUploadFailedError):
        await _file_ids(_copies_service(monkeypatch, copies=copies, client=client))

    assert copies.events == ["reserve", "cancel"]
    assert copies.rows == []
    assert client.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("read_error", [OSError("blob missing"), ValueError("ref escapes the store")])
async def test_bytes_that_will_not_read_back_leave_no_reservation(
    monkeypatch: pytest.MonkeyPatch, read_error: Exception
) -> None:
    class _UnreadableStore(_Store):
        async def get(self, storage_ref: str) -> bytes:
            raise read_error

    copies = _Copies()
    client = _Client(ProviderCopyReceipt(file_id="file_new"))

    with pytest.raises(ProviderUploadFailedError):
        await _file_ids(_copies_service(monkeypatch, copies=copies, store=_UnreadableStore(), client=client))

    assert copies.events == ["reserve", "cancel"]
    assert client.uploads == []


@pytest.mark.asyncio
async def test_a_reservation_reclaimed_before_it_is_confirmed_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    copies = _Copies(confirms=False)
    client = _Client(ProviderCopyReceipt(file_id="file_new"))

    with pytest.raises(ProviderUploadFailedError):
        await _file_ids(_copies_service(monkeypatch, copies=copies, client=client))

    assert client.discarded == ["file_new"], "the provider kept a copy nothing names"


@pytest.mark.asyncio
async def test_a_copy_never_outlives_the_files_expiry(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _Client(ProviderCopyReceipt(file_id="file_new"))
    staged = replace(_STAGED, expires_at=datetime.now(UTC) + timedelta(hours=2))
    config = GatewayConfig(files_provider_upload_ttl_hours=48)

    await _file_ids(_copies_service(monkeypatch, copies=_Copies(), client=client, config=config), staged)

    asked = client.uploads[0]["expires_in"]
    assert 0 < asked <= 2 * 3600, "the copy was asked for more life than the file has"


@pytest.mark.asyncio
async def test_a_copy_capped_by_the_files_expiry_survives_a_slow_upload(monkeypatch: pytest.MonkeyPatch) -> None:
    """The provider counts the life it was asked for from when it accepts the upload, not from when it was asked."""
    copies = _Copies()
    client = _Client(accept_delay=timedelta(seconds=5))
    staged = replace(_STAGED, expires_at=datetime.now(UTC) + timedelta(hours=2))
    config = GatewayConfig(files_provider_upload_ttl_hours=48)

    ids = await _file_ids(_copies_service(monkeypatch, copies=copies, client=client, config=config), staged)

    assert ids == {"file-1": "file_new"}
    assert client.discarded == []
    recorded = copies.confirmed[0].expires_at
    assert staged.expires_at is not None
    assert recorded is not None
    assert recorded <= staged.expires_at


@pytest.mark.asyncio
async def test_a_file_expiring_sooner_than_the_provider_will_hold_a_copy_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Anthropic's shortest storable life is an hour, so a copy of this file would outlive it."""
    store = _Store()
    copies = _Copies()
    staged = replace(_STAGED, expires_at=datetime.now(UTC) + timedelta(minutes=10))

    with pytest.raises(AttachedFileExpiresTooSoonError):
        await _file_ids(_copies_service(monkeypatch, copies=copies, store=store), staged)

    assert store.reads == 0
    assert copies.events == []


@pytest.mark.asyncio
async def test_one_file_expiring_too_soon_leaves_no_copy_of_the_others(monkeypatch: pytest.MonkeyPatch) -> None:
    copies = _Copies()
    soon = replace(_STAGED, file_id="file-2", expires_at=datetime.now(UTC) + timedelta(minutes=10))

    with pytest.raises(AttachedFileExpiresTooSoonError):
        await _file_ids(_copies_service(monkeypatch, copies=copies), _STAGED, soon)

    assert copies.events == []


@pytest.mark.asyncio
async def test_a_provider_holding_the_copy_too_long_has_it_taken_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """Otari cannot make a provider honor an expiry, so a copy that outlives the file is removed."""
    copies = _Copies()
    client = _Client(ProviderCopyReceipt(file_id="file_new", expires_at=datetime.now(UTC) + timedelta(days=30)))
    staged = replace(_STAGED, expires_at=datetime.now(UTC) + timedelta(hours=2))

    with pytest.raises(ProviderUploadFailedError):
        await _file_ids(_copies_service(monkeypatch, copies=copies, client=client), staged)

    assert client.discarded == ["file_new"], "the copy was left at the provider"
    assert copies.events == ["reserve", "cancel"]


@pytest.mark.asyncio
async def test_a_usable_recorded_copy_is_reused_when_the_file_has_less_than_the_provider_minimum_life_left(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime.now(UTC)
    staged = replace(_STAGED, expires_at=now + timedelta(minutes=20))
    copies = _Copies(_confirmed(now + timedelta(minutes=15)))
    client = _Client()

    ids = await _file_ids(_copies_service(monkeypatch, copies=copies, client=client), staged)

    assert ids == {staged.file_id: "file_old"}
    assert client.asked_held == ["file_old"]
    assert client.uploads == []
    assert copies.events == []


@pytest.mark.asyncio
async def test_a_dropped_copy_too_short_to_replace_refuses_before_any_upload(monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime.now(UTC)
    fresh = replace(_STAGED, file_id="file-0")
    short = replace(_STAGED, expires_at=now + timedelta(minutes=20))
    copies = _Copies(_confirmed(now + timedelta(minutes=15)))
    client = _Client()
    client.gone = {"file_old"}

    with pytest.raises(AttachedFileExpiresTooSoonError):
        await _file_ids(_copies_service(monkeypatch, copies=copies, client=client), fresh, short)

    assert client.uploads == []
    assert copies.events == ["cancel"]


class _DroppingClient(_Client):
    """Drops the recorded copy while the first new copy is being uploaded."""

    async def upload(self, data: bytes, *, filename: str, mime_type: str, expires_in: int) -> ProviderCopyReceipt:
        self.gone.add("file_old")
        return await super().upload(data, filename=filename, mime_type=mime_type, expires_in=expires_in)


@pytest.mark.asyncio
async def test_a_copy_dropped_while_an_earlier_file_uploads_is_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    fresh = replace(_STAGED, file_id="file-0")
    copies = _Copies(_confirmed(datetime.now(UTC) + timedelta(hours=1)))
    client = _DroppingClient()

    ids = await _file_ids(_copies_service(monkeypatch, copies=copies, client=client), fresh, _STAGED)

    assert ids == {"file-0": "file_new_1", _STAGED.file_id: "file_new_2"}
    assert len(client.uploads) == 2


@pytest.mark.asyncio
async def test_a_copy_too_short_to_replace_is_passed_on_after_an_earlier_upload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime.now(UTC)
    fresh = replace(_STAGED, file_id="file-0")
    short = replace(_STAGED, expires_at=now + timedelta(minutes=20))
    copies = _Copies(_confirmed(now + timedelta(minutes=15)))
    client = _DroppingClient()

    ids = await _file_ids(_copies_service(monkeypatch, copies=copies, client=client), fresh, short)

    assert ids == {"file-0": "file_new_1", short.file_id: "file_old"}
    assert len(client.uploads) == 1


@pytest.mark.asyncio
async def test_a_recorded_copy_is_checked_with_the_provider_before_it_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    copies = _Copies(_confirmed(datetime.now(UTC) + timedelta(hours=1)))
    client = _Client()

    ids = await _file_ids(_copies_service(monkeypatch, copies=copies, client=client))

    assert ids == {"file-1": "file_old"}
    assert client.asked_held == ["file_old"]
    assert client.uploads == []


@pytest.mark.asyncio
async def test_a_copy_the_provider_no_longer_holds_is_made_again_once(monkeypatch: pytest.MonkeyPatch) -> None:
    old = _confirmed(datetime.now(UTC) + timedelta(hours=1))
    copies = _Copies(old)
    client = _Client(ProviderCopyReceipt(file_id="file_new"))
    client.gone = {"file_old"}

    ids = await _file_ids(_copies_service(monkeypatch, copies=copies, client=client))

    assert ids == {"file-1": "file_new"}
    assert copies.events == ["cancel", "reserve", "confirm"]
    assert [row.provider_file_id for row in copies.rows] == ["file_new"]
    assert len(client.uploads) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("hours,expected", [(1, 3600), (24 * 90, 2592000)])
async def test_openai_copy_lifetime_bounds(monkeypatch: pytest.MonkeyPatch, hours: int, expected: int) -> None:
    client = _Client()
    service = _copies_service(
        monkeypatch, copies=_Copies(), client=client, config=GatewayConfig(files_provider_upload_ttl_hours=hours)
    )
    await _file_ids(service, account=replace(_ACCOUNT, provider=LLMProvider.OPENAI))
    assert client.uploads[0]["expires_in"] == expected


@pytest.mark.asyncio
async def test_openai_refuses_original_with_less_than_minimum_life(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _Client()
    service = _copies_service(monkeypatch, copies=_Copies(), client=client)
    with pytest.raises(AttachedFileExpiresTooSoonError):
        await _file_ids(
            service,
            replace(_STAGED, expires_at=datetime.now(UTC) + timedelta(hours=1)),
            account=replace(_ACCOUNT, provider=LLMProvider.OPENAI),
        )
    assert not client.uploads
