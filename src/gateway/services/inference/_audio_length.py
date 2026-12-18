from decimal import Decimal
from typing import BinaryIO, cast

from tinytag import TinyTag, TinyTagException

from gateway.services.inference._webm_length import webm_seconds

_EBML_MAGIC = b"\x1a\x45\xdf\xa3"

# A crafted file could make the parser hunt for a frame header byte by byte; the operation bound
# stops that.
MAX_FILE_OPERATIONS = 100_000


class _OverBudgetError(Exception):
    pass


class _BoundedReader:
    def __init__(self, audio: BinaryIO) -> None:
        self._audio = audio
        self._left = MAX_FILE_OPERATIONS

    def _spend(self) -> None:
        self._left -= 1
        if self._left < 0:
            raise _OverBudgetError

    def read(self, size: int = -1) -> bytes:
        self._spend()
        return self._audio.read(size)

    def seek(self, offset: int, whence: int = 0) -> int:
        self._spend()
        return self._audio.seek(offset, whence)

    def tell(self) -> int:
        return self._audio.tell()


def audio_seconds(audio: BinaryIO) -> Decimal | None:
    """Blocking; run it off the event loop."""
    reader = cast("BinaryIO", _BoundedReader(audio))
    try:
        is_webm = reader.read(len(_EBML_MAGIC)) == _EBML_MAGIC
        reader.seek(0)
        if is_webm:
            seconds = webm_seconds(reader)
        else:
            # tinytag raises any error its parser meets, the budget's included, as its own.
            duration = TinyTag.get(file_obj=reader, tags=False, duration=True).duration
            seconds = None if duration is None else Decimal(str(duration))
    except (_OverBudgetError, TinyTagException):
        return None
    if seconds is None:
        return None
    return seconds if seconds.is_finite() and seconds > 0 else None
