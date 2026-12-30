"""A browser recorder (MediaRecorder) writes no Duration, so the length is counted from block
timestamps: first start to last end. A Duration the file states is read only against them.
"""

import errno
import io
import struct
from decimal import Decimal
from typing import BinaryIO

# A 20 ms Opus frame is one element, so this covers a two-hour recording; a crafted file of tiny
# elements stops here.
MAX_ELEMENTS = 400_000

_READ_SIZE = 64 * 1024
_MAX_READ = 64 * 1024
_NANOSECONDS = Decimal(1_000_000_000)
_DEFAULT_TIMESTAMP_SCALE = 1_000_000

_SEGMENT = 0x18538067
_INFO = 0x1549A966
_TIMESTAMP_SCALE = 0x2AD7B1
_DURATION = 0x4489
_CLUSTER = 0x1F43B675
_CLUSTER_TIMESTAMP = 0xE7
_SIMPLE_BLOCK = 0xA3
_BLOCK_GROUP = 0xA0
_BLOCK = 0xA1
_BLOCK_DURATION = 0x9B
# Walked where they stand rather than skipped, which is how a Segment or Cluster of unknown size is
# read.
_WALKED = frozenset({_SEGMENT, _CLUSTER, _BLOCK_GROUP})


class _MalformedError(Exception):
    pass


class _OverBudgetError(Exception):
    """Raised by the reader's operation bound, which a walk only sees through its reads."""


class _Budget:
    def __init__(self) -> None:
        self._left = MAX_ELEMENTS

    def spend(self) -> None:
        self._left -= 1
        if self._left < 0:
            raise _MalformedError


class _Cursor:
    def __init__(self, audio: BinaryIO, budget: _Budget) -> None:
        self._audio = audio
        self.budget = budget
        self._buffer = b""
        self._at = 0

    def take(self, size: int) -> bytes:
        if size > _MAX_READ:
            raise _MalformedError
        if len(self._buffer) - self._at < size:
            self._buffer = self._buffer[self._at :] + self._audio.read(max(_READ_SIZE, size))
            self._at = 0
        taken = self._buffer[self._at : self._at + size]
        self._at += len(taken)
        return taken

    def skip(self, size: int) -> None:
        left = len(self._buffer) - self._at
        if size <= left:
            self._at += size
            return
        try:
            self._audio.seek(size - left, io.SEEK_CUR)
        except OSError as exc:
            # A damaged size can lie past what the file system allows.
            if exc.errno != errno.EINVAL:
                raise
            raise _MalformedError from exc
        self._buffer, self._at = b"", 0

    def vint(self, *, keep_marker: bool) -> tuple[int, int] | None:
        first = self.take(1)
        if not first:
            return None
        if first[0] == 0:
            raise _MalformedError
        width = 9 - first[0].bit_length()
        value = first[0] if keep_marker else first[0] & (0xFF >> width)
        rest = self.take(width - 1)
        if len(rest) < width - 1:
            return None
        return int.from_bytes(bytes([value]) + rest, "big"), width

    def header(self) -> tuple[int, int | None] | None:
        element_id = self.vint(keep_marker=True)
        if element_id is None:
            return None
        self.budget.spend()
        if element_id[1] > 4:
            raise _MalformedError
        size = self.vint(keep_marker=False)
        if size is None:
            return None
        value, width = size
        return element_id[0], None if value == (1 << (7 * width)) - 1 else value


def _uint(body: bytes) -> int:
    if len(body) > 8:
        raise _MalformedError
    return int.from_bytes(body, "big")


def _info(body: bytes, budget: _Budget) -> tuple[int, Decimal | None]:
    cursor = _Cursor(io.BytesIO(body), budget)
    scale, duration = _DEFAULT_TIMESTAMP_SCALE, None
    while (header := cursor.header()) is not None:
        element_id, size = header
        if size is None:
            raise _MalformedError
        if element_id == _TIMESTAMP_SCALE:
            scale = _uint(cursor.take(size)) or _DEFAULT_TIMESTAMP_SCALE
        elif element_id == _DURATION and size in (4, 8):
            body = cursor.take(size)
            if len(body) < size:
                raise _MalformedError
            duration = Decimal(str(struct.unpack(">f" if size == 4 else ">d", body)[0]))
        else:
            cursor.skip(size)
    if duration is not None and not (duration.is_finite() and duration > 0):
        duration = None
    return scale, duration


def webm_seconds(audio: BinaryIO) -> Decimal | None:
    walk = _Walk()
    try:
        return _walk(_Cursor(audio, _Budget()), walk)
    except (_MalformedError, _OverBudgetError):
        # Blocks counted by a walk cut short are a floor, so they only answer beside a stated length.
        if walk.declared is None:
            return None
        return walk.seconds()


class _Span:
    def __init__(self) -> None:
        self.first: int | None = None
        self.end: int | None = None

    def add(self, start: int, end: int) -> None:
        self.first = start if self.first is None else min(self.first, start)
        self.end = end if self.end is None else max(self.end, end)


class _Walk:
    """What a walk has read so far. The Info Duration may overstate or understate the blocks, so
    the longer of the two is read.
    """

    def __init__(self) -> None:
        self.scale: int | None = None
        self.declared: Decimal | None = None
        self.file = _Span()
        # A Cluster's blocks are held until it ends since its Timestamp may follow them.
        self.cluster = _Span()
        self.cluster_start: int | None = None

    def read_info(self, scale: int, duration: Decimal | None) -> None:
        """Decoders differ on which Info they follow, so the largest of each is taken."""
        self.scale = scale if self.scale is None else max(self.scale, scale)
        if duration is not None:
            stated = duration * scale / _NANOSECONDS
            self.declared = stated if self.declared is None else max(self.declared, stated)

    def fold(self) -> None:
        cluster = self.cluster
        if cluster.first is not None and cluster.end is not None:
            start = self.cluster_start or 0
            self.file.add(start + cluster.first, start + cluster.end)
        self.cluster, self.cluster_start = _Span(), None

    def seconds(self) -> Decimal | None:
        # A file cut off in its last Cluster may have lost the Timestamp, without which its blocks
        # would count from 0; a stated length answers for them.
        if self.declared is not None and self.cluster_start is None:
            self.cluster = _Span()
        self.fold()
        if self.file.first is None or self.file.end is None:
            return self.declared
        scale = self.scale or _DEFAULT_TIMESTAMP_SCALE
        blocks = Decimal(self.file.end - self.file.first) * scale / _NANOSECONDS
        return blocks if self.declared is None else max(self.declared, blocks)


def _walk(cursor: _Cursor, walk: _Walk) -> Decimal | None:
    # A Block and its duration may come in either order.
    group_offset: int | None = None
    group_duration: int | None = None
    while (header := cursor.header()) is not None:
        element_id, size = header
        if element_id in _WALKED:
            if element_id == _CLUSTER:
                walk.fold()
            elif element_id == _BLOCK_GROUP:
                group_offset = group_duration = None
            continue
        if size is None:
            raise _MalformedError
        if element_id == _INFO:
            walk.read_info(*_info(cursor.take(size), cursor.budget))
        elif element_id == _CLUSTER_TIMESTAMP:
            timestamp = cursor.take(size)
            if len(timestamp) < size:
                break
            walk.cluster_start = _uint(timestamp)
        elif element_id in (_SIMPLE_BLOCK, _BLOCK):
            track = cursor.vint(keep_marker=False)
            if track is None:
                break
            # The header is the track number, a 2-byte timestamp and a flags byte.
            if size < track[1] + 3:
                raise _MalformedError
            offset_bytes = cursor.take(2)
            if len(offset_bytes) < 2:
                break
            cursor.skip(size - track[1] - 2)
            offset = int.from_bytes(offset_bytes, "big", signed=True)
            if element_id == _BLOCK:
                group_offset = offset
                walk.cluster.add(offset, offset + (group_duration or 0))
            else:
                walk.cluster.add(offset, offset)
        elif element_id == _BLOCK_DURATION:
            group_duration = _uint(cursor.take(size))
            if group_offset is not None:
                walk.cluster.add(group_offset, group_offset + group_duration)
        else:
            cursor.skip(size)
    return walk.seconds()
