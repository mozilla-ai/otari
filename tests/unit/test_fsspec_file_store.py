"""Unit tests for the fsspec-backed file store.

Runs on fsspec's built-in ``memory://`` and ``file://`` filesystems, so the
suite needs no cloud implementation package and no network. What it proves is
the adapter's own contract (refs, streaming, cleanup, error translation); the
cloud implementations are fsspec's to keep working.
"""

from __future__ import annotations

import asyncio
import sys
import threading
import weakref
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from gateway.adapters.file_storage_adapter import FsspecFileStore, build_file_storage_port
from gateway.core.config import GatewayConfig

# The backend is an optional extra; the store module itself imports it lazily.
fsspec = pytest.importorskip("fsspec")


async def _iter(chunks: list[bytes]) -> AsyncIterator[bytes]:
    for chunk in chunks:
        yield chunk


@pytest.fixture
def memory_root() -> str:
    # The memory filesystem is process-global; give each test its own prefix
    # and clear it afterwards so one test's blobs never show up in another.
    root = "memory://otari-test"
    fs = fsspec.filesystem("memory")
    if fs.exists("otari-test"):
        fs.rm("otari-test", recursive=True)
    return root


@pytest.mark.asyncio
async def test_put_get_roundtrip(memory_root: str) -> None:
    store = FsspecFileStore(memory_root)
    ref = await store.allocate("file-abcdef0123")
    await store.put(ref, b"hello bytes")
    assert ref == "ab/file-abcdef0123"
    assert await store.get(ref) == b"hello bytes"


@pytest.mark.asyncio
async def test_put_stream_and_get_stream_roundtrip(memory_root: str) -> None:
    store = FsspecFileStore(memory_root)
    payload = b"x" * (2 * 1024 * 1024 + 5)
    ref = await store.allocate("file-streamtest01")
    size = await store.put_stream(ref, _iter([payload[:1000], payload[1000:]]))
    assert size == len(payload)
    collected = bytearray()
    async for chunk in store.get_stream(ref):
        collected.extend(chunk)
    assert bytes(collected) == payload


@pytest.mark.asyncio
async def test_put_stream_removes_partial_blob_on_failure(memory_root: str) -> None:
    store = FsspecFileStore(memory_root)

    async def _failing() -> AsyncIterator[bytes]:
        yield b"partial"
        raise RuntimeError("client went away")

    ref = await store.allocate("file-partial00001")
    with pytest.raises(RuntimeError):
        await store.put_stream(ref, _failing())
    assert not fsspec.filesystem("memory").exists("otari-test/pa/file-partial00001")


@pytest.mark.asyncio
async def test_put_stream_removes_partial_blob_on_cancellation(memory_root: str) -> None:
    store = FsspecFileStore(memory_root)
    started = asyncio.Event()

    async def _slow() -> AsyncIterator[bytes]:
        yield b"first"
        started.set()
        await asyncio.sleep(30)
        yield b"never"

    ref = await store.allocate("file-cancel000001")
    task = asyncio.create_task(store.put_stream(ref, _slow()))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not fsspec.filesystem("memory").exists("otari-test/ca/file-cancel000001")


@pytest.mark.asyncio
async def test_missing_blob_is_file_not_found(memory_root: str) -> None:
    store = FsspecFileStore(memory_root)
    with pytest.raises(FileNotFoundError):
        await store.get("no/file-nope")
    with pytest.raises(FileNotFoundError):
        async for _ in store.get_stream("no/file-nope"):
            pass


@pytest.mark.asyncio
async def test_delete_is_idempotent(memory_root: str) -> None:
    store = FsspecFileStore(memory_root)
    ref = await store.allocate("file-deleteme0001")
    await store.put(ref, b"x")
    await store.delete(ref)
    await store.delete(ref)
    with pytest.raises(FileNotFoundError):
        await store.get(ref)


@pytest.mark.asyncio
async def test_rejects_refs_that_could_leave_the_root(memory_root: str) -> None:
    store = FsspecFileStore(memory_root)
    for bad in ("../escape", "/absolute", "a//b", "a/./b", ""):
        with pytest.raises(ValueError):
            await store.get(bad)


@pytest.mark.asyncio
async def test_backend_client_errors_become_oserror(memory_root: str) -> None:
    store = FsspecFileStore(memory_root)

    def _boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("some client's own exception class")

    store._fs.cat_file = _boom
    with pytest.raises(OSError, match="fsspec operation failed"):
        await store.get("ab/file-abcdef0123")


@pytest.mark.asyncio
async def test_local_file_protocol_writes_under_the_root(tmp_path: Path) -> None:
    store = FsspecFileStore(f"file://{tmp_path}")
    ref = await store.allocate("file-abcdef0123")
    await store.put(ref, b"on disk")
    assert (tmp_path / "ab" / "file-abcdef0123").read_bytes() == b"on disk"
    assert await store.get(ref) == b"on disk"


def test_build_file_storage_port_fsspec_requires_url() -> None:
    cfg = GatewayConfig(files_backend="fsspec")
    with pytest.raises(ValueError, match="files_url"):
        build_file_storage_port(cfg)


def test_build_file_storage_port_fsspec(tmp_path: Path) -> None:
    cfg = GatewayConfig(
        files_backend="fsspec", files_url=f"file://{tmp_path}", files_storage_options={"auto_mkdir": True}
    )
    assert isinstance(build_file_storage_port(cfg), FsspecFileStore)


class _UploadingHandle:
    """A handle whose close performs the object-store upload, as s3fs and gcsfs do."""

    def __init__(self, fs: _CloseUploads, path: str) -> None:
        self._fs = fs
        self._path = path
        self._data = bytearray()

    def write(self, chunk: bytes) -> int:
        self._data.extend(chunk)
        return len(chunk)

    def close(self) -> None:
        self._fs.close_started.set()
        self._fs.release_close.wait(timeout=5)
        self._fs.blobs[self._path] = bytes(self._data)
        self._fs.close_finished.set()


class _CloseUploads:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}
        self.close_started = threading.Event()
        self.release_close = threading.Event()
        self.close_finished = threading.Event()
        self.discarded = threading.Event()

    def makedirs(self, path: str, exist_ok: bool = False) -> None:
        del path, exist_ok

    def open(self, path: str, mode: str) -> _UploadingHandle:
        del mode
        return _UploadingHandle(self, path)

    def rm(self, path: str) -> None:
        self.discarded.set()
        self.blobs.pop(path, None)


@pytest.mark.asyncio
async def test_a_cancelled_fsspec_upload_removes_the_blob_after_its_close_upload_finishes() -> None:
    store = FsspecFileStore("memory://cancelled-close")
    fs = _CloseUploads()
    store._fs = fs
    ref = await store.allocate("file-closecancel01")

    async def _chunks() -> AsyncIterator[bytes]:
        yield b"secret bytes"

    task = asyncio.create_task(store.put_stream(ref, _chunks()))
    assert await asyncio.to_thread(fs.close_started.wait, 5)

    # Canceling detaches the wait on close. The upload thread keeps running.
    task.cancel()
    await asyncio.to_thread(fs.discarded.wait, 0.2)
    fs.release_close.set()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert await asyncio.to_thread(fs.close_finished.wait, 5)
    assert not fs.blobs


@pytest.mark.asyncio
async def test_aclose_finalizes_the_filesystem_and_leaves_another_store_alone(memory_root: str) -> None:
    store, other = FsspecFileStore(memory_root), FsspecFileStore(memory_root)
    # The cycle stands in for the ones an implementation with a client has.
    store._fs.cycle = store._fs
    released: list[bool] = []
    weakref.finalize(store._fs, released.append, True)

    await store.aclose()

    assert released == [True]
    await other.put("ab/file-abcdef0123", b"still open")
    assert await other.get("ab/file-abcdef0123") == b"still open"


def test_missing_fsspec_names_the_extra_to_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "fsspec.core", None)

    with pytest.raises(ImportError, match=r"uv sync --extra fsspec"):
        FsspecFileStore("memory://otari-test")
