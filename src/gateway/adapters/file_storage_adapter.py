"""Otari's own file-storage adapters: a local directory, S3, and any fsspec filesystem.

Each satisfies :class:`gateway.ports.file_storage_port.FileStoragePort`.
:class:`FsspecFileStore` is the general one: it reaches whatever filesystem
`fsspec <https://filesystem-spec.readthedocs.io>`_ has an implementation for
(GCS, Azure, SFTP, HDFS, WebDAV, and S3 again) from a single ``files_url``, so
a deployment on a store the other two do not name still has a backend.

:func:`build_file_storage_port` picks the one ``files_backend`` selects.
"""

from __future__ import annotations

import asyncio
import gc
import tempfile
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

from gateway.core.config import GatewayConfig
from gateway.log_config import logger
from gateway.ports.file_storage_port import FileStoragePort

if TYPE_CHECKING:
    from mypy_boto3_s3 import S3Client

_STREAM_CHUNK_BYTES = 1024 * 1024
# Incoming upload chunks spool here before handing the whole thing to boto3's
# upload_fileobj (sync boto3 has no streaming-from-async-iterator primitive).
# Small uploads never touch disk; past this threshold SpooledTemporaryFile
# transparently rolls over to a real temp file, so memory stays bounded. This
# is a per-upload budget, not a global one: N concurrent put_stream calls can
# hold up to N * this many bytes in memory before any of them spill to disk.
_SPOOL_MAX_MEMORY_BYTES = 10 * 1024 * 1024
# How long put_stream's cleanup waits, for the in-flight upload and again for
# the compensating delete, before giving up on a thread that stopped making
# progress so the request is not left uncancellable.
_ORPHAN_CLEANUP_TIMEOUT_SECONDS = 30.0
# Attempts at opening a new file, since a delete can remove its shard directory in between.
_MKDIR_OPEN_ATTEMPTS = 3


def _shard_key(file_id: str) -> str:
    """Shard ``file_id`` into 256 buckets by the first two hex characters.

    Shared by every backend that benefits from not dumping every object into
    one flat namespace (local avoids pathologically large directories; S3
    avoids a hot-prefix pattern under high request rates).
    """
    # file IDs look like ``file-<hex>``; shard on the first two hex chars.
    token = file_id.split("-", 1)[-1] or file_id
    prefix = (token[:2] or "00").lower()
    return f"{prefix}/{file_id}"


@asynccontextmanager
async def _open_handle(path: Path, mode: str) -> AsyncIterator[IO[bytes]]:
    """Open ``path`` off the event loop, guaranteeing the handle is closed.

    The close itself is shielded: it can run while unwinding a cancellation
    (client disconnect), and an unshielded ``await`` there could be cut off by
    a repeated cancel() before the handle actually closes.
    """
    handle = await (asyncio.to_thread(_open_new, path) if mode == "wb" else asyncio.to_thread(path.open, mode))
    try:
        yield handle
    except BaseException:
        try:
            await asyncio.shield(asyncio.to_thread(handle.close))
        except Exception as close_exc:
            logger.warning("_open_handle: failed to close %s: %s", path, close_exc)
        raise
    # A buffered write can report its failure only here.
    await asyncio.shield(asyncio.to_thread(handle.close))


def _open_new(path: Path) -> IO[bytes]:
    for _ in range(_MKDIR_OPEN_ATTEMPTS - 1):
        try:
            return path.open("wb")
        except FileNotFoundError:
            path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("wb")


class LocalDirFileStore(FileStoragePort):
    """Filesystem-backed :class:`FileStoragePort`.

    Files are sharded into 256 subdirectories by the first two hex characters of
    the file ID to avoid pathologically large directories. The ``storage_ref``
    is the POSIX-relative path under the root, so it survives a root relocation.
    """

    def __init__(self, root: str) -> None:
        self._root = Path(root)

    def _resolve(self, storage_ref: str) -> Path:
        """Resolve ``storage_ref`` under the root, rejecting any escape.

        ``storage_ref`` is server-generated today, but this is defense-in-depth:
        if a value ever came from elsewhere, a ``../`` traversal must not read or
        delete outside the store root.
        """
        root = self._root.resolve()
        path = (root / storage_ref).resolve()
        if not path.is_relative_to(root):
            msg = f"Invalid storage_ref escapes the file store root: {storage_ref!r}"
            raise ValueError(msg)
        return path

    async def allocate(self, file_id: str) -> str:
        return _shard_key(file_id)

    async def put(self, storage_ref: str, data: bytes) -> None:
        path = self._resolve(storage_ref)

        def _write() -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

        await asyncio.to_thread(_write)

    async def get(self, storage_ref: str) -> bytes:
        path = self._resolve(storage_ref)
        return await asyncio.to_thread(path.read_bytes)

    async def put_stream(self, storage_ref: str, chunks: AsyncIterator[bytes]) -> int:
        path = self._resolve(storage_ref)

        def _mkparent() -> None:
            path.parent.mkdir(parents=True, exist_ok=True)

        def _unlink_partial() -> None:
            path.unlink(missing_ok=True)

        await asyncio.to_thread(_mkparent)
        total = 0
        try:
            async with _open_handle(path, "wb") as handle:
                async for chunk in chunks:
                    total += len(chunk)
                    await asyncio.to_thread(handle.write, chunk)
        except BaseException:
            # The chunk source (the files service's size cap, or a client
            # disconnect) failed partway through, so drop the truncated blob
            # rather than leave the caller to reclaim it. BaseException
            # includes CancelledError, so this cleanup runs inside an
            # already-cancelling task; shield it so a repeated cancel() cannot
            # cut it off before the unlink completes, and do not let a cleanup
            # failure mask the original error.
            try:
                await asyncio.shield(asyncio.to_thread(_unlink_partial))
            except Exception as cleanup_exc:
                logger.warning("put_stream: failed to remove partial blob %s: %s", storage_ref, cleanup_exc)
            raise
        return total

    async def get_stream(self, storage_ref: str) -> AsyncGenerator[bytes, None]:
        path = self._resolve(storage_ref)
        async with _open_handle(path, "rb") as handle:
            while chunk := await asyncio.to_thread(handle.read, _STREAM_CHUNK_BYTES):
                yield chunk

    async def delete(self, storage_ref: str) -> None:
        path = self._resolve(storage_ref)

        def _unlink() -> None:
            try:
                path.unlink()
            except FileNotFoundError:
                logger.debug("file_store delete: %s already absent", storage_ref)
                return
            # Best-effort: if this was the last file in its shard dir (e.g. a
            # zero-byte upload rejected right after being written), don't leave
            # an empty shard directory behind. rmdir fails harmlessly if the
            # shard still has other files in it, or on an unlikely concurrent
            # write race.
            try:
                path.parent.rmdir()
            except OSError:
                pass

        await asyncio.to_thread(_unlink)

    async def aclose(self) -> None:
        return None


@contextmanager
def _translate_s3_errors(storage_ref: str) -> Iterator[None]:
    """Re-raise boto3/botocore failures as the ``OSError`` family callers expect.

    The local backend surfaces storage failures as ``OSError`` (a missing blob
    is ``FileNotFoundError``), and the route/service callers catch ``OSError``
    accordingly: the download route maps it to a clean 500 and the delete
    route's best-effort cleanup swallows it so a committed soft-delete never
    becomes a 500. Those callers live in the default local-only install and
    cannot import ``botocore`` (it ships behind the optional ``s3``
    extra), so translating here keeps them backend-agnostic. A missing object
    maps to ``FileNotFoundError`` to mirror the local backend; every other S3
    failure maps to ``OSError``.
    """
    from boto3.exceptions import S3UploadFailedError
    from botocore.exceptions import BotoCoreError, ClientError
    from urllib3.exceptions import HTTPError as Urllib3HTTPError

    try:
        yield
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code in {"NoSuchKey", "NoSuchBucket", "404", "NotFound"}:
            raise FileNotFoundError(storage_ref) from exc
        msg = f"S3 operation failed for {storage_ref!r}: {exc}"
        raise OSError(msg) from exc
    except (BotoCoreError, S3UploadFailedError, Urllib3HTTPError) as exc:
        # S3UploadFailedError (from upload_fileobj) is neither a ClientError nor a BotoCoreError, and
        # StreamingBody.read converts only urllib3's timeout and protocol errors, so e.g. an SSLError escapes raw.
        msg = f"S3 operation failed for {storage_ref!r}: {exc}"
        raise OSError(msg) from exc


async def _settle(task: asyncio.Future[Any], timeout: float) -> bool:
    """Wait up to ``timeout`` seconds for ``task``, through repeated cancellation; return whether it finished.

    A cancel arriving meanwhile is not lost: the caller only waits while it is
    already unwinding from a ``CancelledError``, and re-raises that one when it
    is done, which is the one an outer ``asyncio.timeout()`` or ``TaskGroup``
    is looking for.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not task.done():
        remaining = deadline - loop.time()
        if remaining <= 0:
            return False
        try:
            await asyncio.wait({task}, timeout=remaining)
        except asyncio.CancelledError:
            pass
    return True


class S3FileStore(FileStoragePort):
    """S3-compatible object-storage :class:`FileStoragePort` (AWS S3, MinIO, or any
    S3 API-compatible endpoint via ``endpoint_url``).

    Uses the synchronous ``boto3`` client via :func:`asyncio.to_thread` rather
    than ``aioboto3``: the latter pins an older ``botocore`` range that
    conflicts with the version already required elsewhere for Bedrock support
    (see #156). Credentials resolve through boto3's standard chain
    (environment variables, ``~/.aws/credentials``, IAM role); this class
    never handles them directly.

    Objects are written with no ``ServerSideEncryption`` set, so they inherit
    whatever default encryption (or lack of it) the bucket itself is
    configured with; enabling encryption at rest is the bucket operator's
    responsibility, not something this class enforces.
    """

    def __init__(self, bucket: str, endpoint_url: str | None, region: str | None) -> None:
        try:
            import boto3
        except ImportError as exc:
            msg = "S3FileStore requires boto3. Install the s3 extra: uv sync --extra s3"
            raise ImportError(msg) from exc

        self._bucket = bucket
        self._client: S3Client = boto3.client("s3", endpoint_url=endpoint_url, region_name=region or "us-east-1")

    async def allocate(self, file_id: str) -> str:
        return _shard_key(file_id)

    async def put(self, storage_ref: str, data: bytes) -> None:
        # Intentionally mirrors LocalDirFileStore.put: the caller already has
        # the full blob in memory here, same as the local backend's put, so
        # this isn't a new memory regression (put_stream is the streaming
        # path for both). Not a priority to stream, since files_max_bytes
        # already bounds the worst case the same way it does for local.
        with _translate_s3_errors(storage_ref):
            await asyncio.to_thread(self._client.put_object, Bucket=self._bucket, Key=storage_ref, Body=data)

    async def get(self, storage_ref: str) -> bytes:
        # Same intentional symmetry with LocalDirFileStore.get: full-buffer by
        # design (get_stream is the streaming download path).
        def _get() -> bytes:
            response = self._client.get_object(Bucket=self._bucket, Key=storage_ref)
            body = response["Body"]
            try:
                return body.read()
            finally:
                body.close()

        with _translate_s3_errors(storage_ref):
            return await asyncio.to_thread(_get)

    async def put_stream(self, storage_ref: str, chunks: AsyncIterator[bytes]) -> int:
        total = 0
        spool: IO[bytes] = tempfile.SpooledTemporaryFile(max_size=_SPOOL_MAX_MEMORY_BYTES)
        upload_task: asyncio.Task[None] | None = None
        try:
            try:
                async for chunk in chunks:
                    total += len(chunk)
                    await asyncio.to_thread(spool.write, chunk)
                await asyncio.to_thread(spool.seek, 0)
                # upload_fileobj runs in a worker thread and, once started,
                # keeps running there even if *we* get cancelled while
                # awaiting it: to_thread's cancellation only detaches us from
                # waiting, it does not stop the thread. Wrapping it in a real
                # Task lets us find out what actually happened even after
                # being cancelled, instead of assuming "cancelled" means
                # "nothing was uploaded".
                upload_task = asyncio.create_task(
                    asyncio.to_thread(self._client.upload_fileobj, spool, self._bucket, storage_ref)
                )
                # upload_fileobj manages multipart upload internally,
                # including aborting an incomplete multipart upload if it
                # fails partway, so no manual abort_multipart_upload is
                # needed here.
                with _translate_s3_errors(storage_ref):
                    await asyncio.shield(upload_task)
            except BaseException:
                if upload_task is not None:
                    await self._discard_orphaned_upload(upload_task, storage_ref)
                raise
        finally:
            # Shielded like _open_handle: this runs during unwind on a
            # cancelled upload too, and an unshielded await here could be cut
            # off by a repeated cancel() before the spool file actually closes.
            try:
                await asyncio.shield(asyncio.to_thread(spool.close))
            except Exception as cleanup_exc:
                logger.warning("put_stream: failed to close spool file for %s: %s", storage_ref, cleanup_exc)
        return total

    async def _discard_orphaned_upload(self, upload_task: asyncio.Task[None], storage_ref: str) -> None:
        """Remove the object ``upload_task`` left behind, if it finished uploading.

        Our await on the upload may have been cancelled while its thread was
        still running (shield keeps the task itself alive), so wait for it to
        settle. If it succeeded, the object landed in S3 with nothing that
        will ever reference it, so delete it. A failed upload needs nothing:
        s3transfer already aborts its multipart upload. Both waits ride out
        repeated cancellation so the delete is never skipped, and both are
        bounded so a stuck thread cannot make the request uncancellable.
        """
        if not await _settle(upload_task, _ORPHAN_CLEANUP_TIMEOUT_SECONDS):
            logger.warning("put_stream: gave up waiting for upload %s; it may remain in the bucket", storage_ref)
            return
        if upload_task.cancelled() or upload_task.exception() is not None:
            return
        delete_task = asyncio.ensure_future(
            asyncio.to_thread(self._client.delete_object, Bucket=self._bucket, Key=storage_ref)
        )
        if not await _settle(delete_task, _ORPHAN_CLEANUP_TIMEOUT_SECONDS):
            logger.warning("put_stream: gave up removing orphaned upload %s", storage_ref)
        elif delete_task.exception() is not None:
            logger.warning("put_stream: failed to remove orphaned upload %s: %s", storage_ref, delete_task.exception())

    async def get_stream(self, storage_ref: str) -> AsyncGenerator[bytes, None]:
        with _translate_s3_errors(storage_ref):
            response = await asyncio.to_thread(self._client.get_object, Bucket=self._bucket, Key=storage_ref)
        body = response["Body"]
        try:
            while True:
                with _translate_s3_errors(storage_ref):
                    chunk = await asyncio.to_thread(body.read, _STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                yield chunk
        finally:
            try:
                await asyncio.shield(asyncio.to_thread(body.close))
            except Exception as close_exc:
                logger.warning("get_stream: failed to close S3 response body for %s: %s", storage_ref, close_exc)

    async def delete(self, storage_ref: str) -> None:
        with _translate_s3_errors(storage_ref):
            await asyncio.to_thread(self._client.delete_object, Bucket=self._bucket, Key=storage_ref)

    async def aclose(self) -> None:
        await asyncio.to_thread(self._client.close)


@contextmanager
def _translate_fsspec_errors(storage_ref: str) -> Iterator[None]:
    """Re-raise whatever an fsspec implementation threw as the ``OSError`` family.

    fsspec's own filesystems raise ``FileNotFoundError`` and ``PermissionError``
    for the common cases, but a third-party implementation may surface its
    client's exception class instead (a botocore or google-api error), and the
    route and sweep callers only know ``OSError``, exactly as they do for the S3
    backend. A missing object stays ``FileNotFoundError`` so callers can tell
    "already gone" from "broken".
    """
    try:
        yield
    except FileNotFoundError:
        raise
    except OSError as exc:
        msg = f"fsspec operation failed for {storage_ref!r}: {exc}"
        raise OSError(msg) from exc
    except Exception as exc:  # noqa: BLE001 - a backend's own client error
        msg = f"fsspec operation failed for {storage_ref!r}: {exc}"
        raise OSError(msg) from exc


class FsspecFileStore(FileStoragePort):
    """A :class:`FileStoragePort` over any `fsspec <https://filesystem-spec.readthedocs.io>`_ filesystem.

    ``url`` names the root the store writes under, ``s3://bucket/otari-files``,
    ``gcs://bucket/prefix``, ``abfs://container/prefix``, ``file:///var/otari``,
    ``memory://`` and so on; whatever protocol fsspec can resolve with the
    implementation packages installed (``s3fs``, ``gcsfs``, ``adlfs``, ...).
    ``storage_options`` go to that implementation as its constructor keyword
    arguments, which is where credentials, endpoints and regions live, so they
    are never logged here.

    Every call goes through fsspec's synchronous API on a worker thread, the way
    the S3 backend drives boto3: the async implementations exist only for a few
    protocols, and the sync API is the one every implementation has.
    """

    def __init__(self, url: str, storage_options: Mapping[str, Any] | None = None) -> None:
        try:
            from fsspec.core import url_to_fs
        except ImportError as exc:
            msg = "FsspecFileStore requires fsspec. Install the fsspec extra: uv sync --extra fsspec"
            raise ImportError(msg) from exc

        # fsspec caches instances for the life of the process and shares them, so a cached one
        # could be neither released nor safely closed by this store. In a chained URL this covers
        # the outer filesystem only; the inner one stays cached until the process exits.
        fs, root = url_to_fs(url, **{**(storage_options or {}), "skip_instance_cache": True})
        self._fs: Any = fs
        self._root = root.rstrip("/")

    def _resolve(self, storage_ref: str) -> str:
        """Join ``storage_ref`` under the root, rejecting anything that could leave it.

        A server-generated ref has no ``..`` in it; this is defense-in-depth for
        the day one comes from elsewhere, matching the local backend.
        """
        parts = storage_ref.split("/")
        if not storage_ref or storage_ref.startswith("/") or any(part in ("", ".", "..") for part in parts):
            msg = f"Invalid storage_ref escapes the file store root: {storage_ref!r}"
            raise ValueError(msg)
        return f"{self._root}/{storage_ref}" if self._root else storage_ref

    def _mkparent(self, path: str) -> None:
        # Object stores have no directories and treat this as a no-op; a
        # filesystem-like backend needs it before the first write into a shard.
        self._fs.makedirs(path.rsplit("/", 1)[0], exist_ok=True)

    async def allocate(self, file_id: str) -> str:
        return _shard_key(file_id)

    async def put(self, storage_ref: str, data: bytes) -> None:
        path = self._resolve(storage_ref)

        def _write() -> None:
            self._mkparent(path)
            self._fs.pipe_file(path, data)

        with _translate_fsspec_errors(storage_ref):
            await asyncio.to_thread(_write)

    async def get(self, storage_ref: str) -> bytes:
        path = self._resolve(storage_ref)
        with _translate_fsspec_errors(storage_ref):
            data: bytes = await asyncio.to_thread(self._fs.cat_file, path)
        return data

    async def put_stream(self, storage_ref: str, chunks: AsyncIterator[bytes]) -> int:
        path = self._resolve(storage_ref)
        total = 0

        def _open() -> IO[bytes]:
            self._mkparent(path)
            handle: IO[bytes] = self._fs.open(path, "wb")
            return handle

        def _discard_partial() -> None:
            try:
                self._fs.rm(path)
            except FileNotFoundError:
                pass

        with _translate_fsspec_errors(storage_ref):
            handle = await asyncio.to_thread(_open)
        close_task: asyncio.Task[None] | None = None
        try:
            try:
                async for chunk in chunks:
                    total += len(chunk)
                    with _translate_fsspec_errors(storage_ref):
                        await asyncio.to_thread(handle.write, chunk)
            finally:
                # Object-store handles upload on close. Cancellation only stops
                # the wait, so cleanup has to see the close finish before it deletes.
                close_task = asyncio.ensure_future(asyncio.to_thread(handle.close))
                with _translate_fsspec_errors(storage_ref):
                    await asyncio.shield(close_task)
        except BaseException:
            await self._discard_after_close(close_task, _discard_partial, storage_ref)
            raise
        return total

    async def _discard_after_close(
        self, close_task: asyncio.Task[None] | None, discard: Callable[[], None], storage_ref: str
    ) -> None:
        """Delete the blob only after close finishes uploading it, or the delete misses it."""
        if close_task is not None and not await _settle(close_task, _ORPHAN_CLEANUP_TIMEOUT_SECONDS):
            logger.warning("put_stream: gave up waiting for the close of %s; the blob may remain", storage_ref)
            return
        if close_task is not None and not close_task.cancelled() and (exc := close_task.exception()) is not None:
            logger.warning("put_stream: close of %s failed: %s", storage_ref, exc)
        delete_task = asyncio.ensure_future(asyncio.to_thread(discard))
        if not await _settle(delete_task, _ORPHAN_CLEANUP_TIMEOUT_SECONDS):
            logger.warning("put_stream: gave up removing partial blob %s", storage_ref)
        elif (exc := delete_task.exception()) is not None:
            logger.warning("put_stream: failed to remove partial blob %s: %s", storage_ref, exc)

    async def get_stream(self, storage_ref: str) -> AsyncGenerator[bytes, None]:
        path = self._resolve(storage_ref)
        with _translate_fsspec_errors(storage_ref):
            handle: IO[bytes] = await asyncio.to_thread(self._fs.open, path, "rb")
        try:
            while True:
                with _translate_fsspec_errors(storage_ref):
                    chunk = await asyncio.to_thread(handle.read, _STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                yield chunk
        finally:
            try:
                await asyncio.shield(asyncio.to_thread(handle.close))
            except Exception as close_exc:  # noqa: BLE001
                logger.warning("get_stream: failed to close handle for %s: %s", storage_ref, close_exc)

    async def delete(self, storage_ref: str) -> None:
        path = self._resolve(storage_ref)

        def _rm() -> None:
            try:
                self._fs.rm(path)
            except FileNotFoundError:
                logger.debug("file_store delete: %s already absent", storage_ref)

        with _translate_fsspec_errors(storage_ref):
            await asyncio.to_thread(_rm)

    async def aclose(self) -> None:
        """fsspec has no common close: an implementation closes its client when its filesystem is
        finalized, and those filesystems hold reference cycles, so only a collection finalizes one.
        """
        self._fs = None
        await asyncio.to_thread(gc.collect)


def build_file_storage_port(config: GatewayConfig) -> FileStoragePort:
    """Build the file store this deployment's ``files_backend`` selects.

    Raises:
        ValueError: If ``files_backend`` names no backend that exists, or names
            one whose required setting is unset.

    """
    backend = config.files_backend.strip().lower()
    if backend == "local":
        return LocalDirFileStore(config.files_local_dir)
    if backend == "s3":
        if not config.files_s3_bucket:
            msg = "files_s3_bucket is required when files_backend is 's3'"
            raise ValueError(msg)
        return S3FileStore(config.files_s3_bucket, config.files_s3_endpoint_url, config.files_s3_region)
    if backend == "fsspec":
        if not config.files_url:
            msg = "files_url is required when files_backend is 'fsspec'"
            raise ValueError(msg)
        return FsspecFileStore(config.files_url, config.files_storage_options)
    msg = f"Unsupported files_backend: {config.files_backend!r} (supported: 'local', 's3', 'fsspec')"
    raise ValueError(msg)
