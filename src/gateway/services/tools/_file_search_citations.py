"""Citations of file search passages in a Responses answer, placed where the answer uses them.

Each passage the model reads is labeled with a marker, ``【tag†n】``, which the model is asked to copy
right after what it took from the passage. The marker, after OpenAI's own ``【4:0†source】``, is a
full-width bracket pair around the request's own tag, a dagger and the passage's number: no prose,
code, Markdown or CJK text writes it by accident, unlike ``[n]`` (web search's own) or ``【n】``.

Every marker is taken out of the text, with one space or tab right before it when punctuation,
whitespace or the end follows, so a marker between two words leaves them apart. A marker of this
request naming a shown passage becomes a ``file_citation`` annotation at the place it stood, as
OpenAI's file search returns them; one from an earlier response (another tag) or naming no shown
passage is dropped without one. A model that writes no marker gets no annotation. An ``index``
counts characters (code points) of the text the client receives, and an annotation the provider
added has its positions moved to match.
"""

from __future__ import annotations

import re
import secrets
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from openai.types.responses import ResponseOutputTextAnnotationAddedEvent, ResponseTextDeltaEvent
from openai.types.responses.response_output_text import AnnotationFileCitation
from openai.types.responses.response_output_text_annotation_added_event import (
    AnnotationFileCitation as _AddedFileCitation,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from gateway.services.tools._file_search_seam import FileSearchHit

_OPENER = "【"
# Starts with a literal, so a search over any text is linear.
_MARKER = re.compile(r"【([0-9a-f]{4})†([0-9]{1,6})】")
# What streamed text can end in that waits for the next delta: the start of a marker, or a whole one,
# whose space goes with it only if what follows allows.
_MARKER_START = re.compile(r"【(?:[0-9a-f]{0,3}|[0-9a-f]{4}(?:†(?:[0-9]{0,6}|[0-9]{1,6}】))?)")
_MARKER_MAX_CHARS = 13
_SPACES = " \t"
_POSITION_FIELDS = ("index", "start_index", "end_index")
_TERMINAL_EVENTS = frozenset({"response.completed", "response.incomplete", "response.failed"})


@dataclass(frozen=True)
class _CitedFile:
    file_id: str
    filename: str


class FileSearchCitations:
    """The passages one request's model was shown, by the number it read each under, and the request's tag."""

    def __init__(self, tag: str | None = None) -> None:
        self.tag = tag or secrets.token_hex(2)
        self._shown: dict[int, _CitedFile] = {}
        self._read: dict[int, _CitedFile] = {}

    def marker(self, number: int) -> str:
        """The marker the model reads passage ``number`` under and copies to cite it."""
        return f"【{self.tag}†{number}】"

    def instruction(self) -> str:
        return (
            "When you use a passage, cite it by copying its marker, such as "
            f"{self.marker(1)}, right after the claim, with no space before it."
        )

    def keep(self, shown: Iterable[tuple[int, FileSearchHit]]) -> None:
        """Hold ``shown``, passages a call's result gives the model by their numbers, until it is sent."""
        for number, hit in shown:
            self._shown[number] = _CitedFile(hit.file_id, hit.filename)

    def sent(self) -> None:
        """Make the passages kept so far citable: the results holding them go to the model's next round."""
        self._read.update(self._shown)

    def file_for(self, tag: str, number: int) -> _CitedFile | None:
        """The file a marker cites; ``None`` for one of another response or naming no passage the model read."""
        return self._read.get(number) if tag == self.tag else None


def _held_length(text: str) -> int:
    """How much of ``text``'s end could still be part of a marker, with the space a marker would take."""
    held = 0
    start = text.rfind(_OPENER, max(0, len(text) - _MARKER_MAX_CHARS))
    if start >= 0 and _MARKER_START.fullmatch(text, start):
        held = len(text) - start
    before = len(text) - held - 1
    if before >= 0 and text[before] in _SPACES:
        held += 1
    return held


class _PartCitations:
    """One ``output_text`` part's text as it arrives, its markers taken out and their citations made."""

    def __init__(self, citations: FileSearchCitations) -> None:
        self._citations = citations
        self._pending = ""
        self._raw_settled = 0
        # Where markers were taken out, in positions of the text as the model wrote it.
        self._removed: list[tuple[int, int]] = []
        # A provider's annotations that came before the text they cover settled, placed once it has.
        self._waiting: list[Any] = []
        self._last_cited: AnnotationFileCitation | None = None
        # Our citations, each with where its marker began in the text as the model wrote it.
        self._cited: list[tuple[AnnotationFileCitation, int]] = []
        # The provider's annotations as it sent them, positions as the model wrote the text.
        self._provider_sent: list[Any] = []
        self.text = ""
        # In the order they were sent.
        self.annotations: list[Any] = []

    @property
    def holding(self) -> bool:
        return bool(self._pending or self._waiting)

    @property
    def seen(self) -> bool:
        return bool(self._raw_settled or self._pending)

    def feed(self, delta: str) -> tuple[str, list[Any]]:
        """The text the client can be sent now, and the annotations it brings; a possible marker waits."""
        pending = self._pending + delta
        held = _held_length(pending)
        self._pending = pending[len(pending) - held :]
        return self._settle(pending[: len(pending) - held], self._pending, ended=False)

    def finish(self) -> tuple[str, list[Any]]:
        """Whatever was held back, settled: the text has ended."""
        pending, self._pending = self._pending, ""
        return self._settle(pending, "", ended=True)

    def provider_annotation(self, annotation: Any) -> list[Any]:
        """``annotation`` with its positions moved past the markers taken out, once the text it covers settles."""
        self._provider_sent.append(annotation)
        self._waiting.append(annotation)
        placed = self._released([], everything=False)
        self.annotations.extend(placed)
        return placed

    def assembled(self, snapshot: Iterable[Any]) -> list[Any]:
        """The part's annotations for a finished snapshot of it, in position order: ours, those the snapshot
        holds, and any the provider sent as events alone; a stream may have sent them in another order."""
        provider = list(snapshot)
        known = [_dumped(note) for note in provider]
        for note in self._provider_sent:
            if _dumped(note) not in known:
                place = next((at for at, held in enumerate(provider) if _end(held) > _end(note)), len(provider))
                provider.insert(place, note)
        moved = [(_with_positions(note, self.clean_position), _end(note)) for note in provider]
        return _in_position_order(self._cited, moved)

    def clean_position(self, raw: int) -> int:
        """Where position ``raw`` of the text as the model wrote it is in the text the client receives."""
        return raw - sum(min(raw, end) - start for start, end in self._removed if start < raw)

    def _settle(self, raw: str, after: str, *, ended: bool) -> tuple[str, list[Any]]:
        """``raw`` with its markers taken out, and its citations; ``after`` is the text known to follow."""
        pieces: list[str] = []
        made: list[tuple[AnnotationFileCitation, int]] = []
        clean = len(self.text)
        position = 0
        for match in _MARKER.finditer(raw):
            start = match.start()
            following = raw[match.end() : match.end() + 1] or after[:1]
            if start > position and raw[start - 1] in _SPACES and _ends_clause(following):
                start -= 1
            pieces.append(raw[position:start])
            clean += start - position
            cited = self._citations.file_for(match.group(1), int(match.group(2)))
            if cited is not None and not self._repeats(cited, clean):
                note = AnnotationFileCitation(
                    type="file_citation", file_id=cited.file_id, filename=cited.filename, index=clean
                )
                made.append((note, self._raw_settled + match.start()))
                self._last_cited = note
            self._removed.append((self._raw_settled + start, self._raw_settled + match.end()))
            position = match.end()
        pieces.append(raw[position:])
        text = "".join(pieces)
        self._raw_settled += len(raw)
        self.text += text
        self._cited.extend(made)
        placed = self._released(made, everything=ended)
        self.annotations.extend(placed)
        return text, placed

    def _released(self, made: list[tuple[AnnotationFileCitation, int]], *, everything: bool) -> list[Any]:
        """``made`` with the provider's waiting annotations whose text has settled, in a stream's order."""
        ready: list[tuple[Any, int]] = []
        while self._waiting and (everything or _end(self._waiting[0]) <= self._raw_settled):
            waiting = self._waiting.pop(0)
            ready.append((_with_positions(waiting, self.clean_position), _end(waiting)))
        return _in_position_order(made, ready)

    def _repeats(self, cited: _CitedFile, index: int) -> bool:
        """Whether the last citation is of ``cited``'s file at ``index`` already, as two passages of one file are."""
        last = self._last_cited
        return last is not None and last.file_id == cited.file_id and last.index == index


def _ends_clause(following: str) -> bool:
    """Whether a marker followed by ``following`` (empty at the end) takes the space before it."""
    return not following or following.isspace() or unicodedata.category(following).startswith("P")


def _in_position_order(ours: list[tuple[Any, int]], providers: list[tuple[Any, int]]) -> list[Any]:
    """Annotations ordered by where each falls in the text as the model wrote it: one of ours where its
    marker starts, a provider's where the text it covers ends. A provider's keep their own order."""
    placed: list[Any] = []
    left = list(ours)
    for note, end in providers:
        while left and left[0][1] < end:
            placed.append(left.pop(0)[0])
        placed.append(note)
    return [*placed, *(note for note, _raw in left)]


def _with_positions(annotation: Any, moved: Callable[[int], int]) -> Any:
    def read(name: str) -> Any:
        return annotation.get(name) if isinstance(annotation, dict) else getattr(annotation, name, None)

    # A ``file_path`` annotation's ``index`` is the file's place in a list, not in the text.
    fields = () if read("type") == "file_path" else _POSITION_FIELDS
    update = {name: moved(value) for name in fields if isinstance(value := read(name), int)}
    if isinstance(annotation, dict):
        return {**annotation, **update}
    return annotation.model_copy(update=update) if update and hasattr(annotation, "model_copy") else annotation


def _end(annotation: Any) -> int:
    """Where an annotation's span ends, or its one position."""
    for name in ("end_index", "index", "start_index"):
        value = annotation.get(name) if isinstance(annotation, dict) else getattr(annotation, name, None)
        if isinstance(value, int):
            return value
    return 0


def _cited_part(part: Any, citations: FileSearchCitations) -> Any:
    """An ``output_text`` part with its markers taken out and its citations added."""
    text = getattr(part, "text", None)
    if getattr(part, "type", None) != "output_text" or not isinstance(text, str) or _OPENER not in text:
        return part
    cited = _PartCitations(citations)
    cited.feed(text)
    cited.finish()
    if cited.text == text:
        return part
    return _as_finished(part, cited)


def _as_finished(part: Any, cited: _PartCitations) -> Any:
    """A finished snapshot of a part with the text the client receives and every annotation."""
    raw = getattr(part, "text", None)
    update: dict[str, Any] = {
        "text": cited.text,
        "annotations": cited.assembled(getattr(part, "annotations", None) or []),
    }
    if raw != cited.text and getattr(part, "logprobs", None) is not None:
        # Token log probabilities no longer line up with text that was cut.
        update["logprobs"] = []
    return part.model_copy(update=update)


def _dumped(annotation: Any) -> Any:
    return annotation.model_dump() if hasattr(annotation, "model_dump") else annotation


def cite_response(response: Any, citations: FileSearchCitations) -> None:
    """Take the markers out of ``response``'s answer text and annotate the files they cite, in place."""
    output = list(getattr(response, "output", None) or [])
    response.output = [_cited_message(item, citations) for item in output]


def _cited_message(item: Any, citations: FileSearchCitations) -> Any:
    if getattr(item, "type", None) != "message":
        return item
    parts = list(getattr(item, "content", None) or [])
    content = [_cited_part(part, citations) for part in parts]
    if all(new is old for new, old in zip(content, parts, strict=True)):
        return item
    return item.model_copy(update={"content": content})


class CitedResponsesStream:
    """A Responses stream whose answer text loses its markers and gains their citations as it arrives.

    Each text delta is sent once what it ends with cannot still be part of a marker; a citation
    follows the delta it lands in as ``response.output_text.annotation.added``. The finished text,
    part, item and response carry the text the client assembled and every annotation. Sequence
    numbers are given anew, so the events this adds keep them in order.
    """

    def __init__(self, citations: FileSearchCitations) -> None:
        self._citations = citations
        self._parts: dict[tuple[str, int], _PartCitations] = {}
        # Each part's last text event, which a delta made of its held text is addressed like.
        self._addressed: dict[tuple[str, int], Any] = {}
        self._sequence = 0

    def events(self, event: Any) -> list[Any]:
        """What the client is sent for ``event``."""
        kind = getattr(event, "type", None)
        if kind == "response.output_text.delta":
            out = self._delta(event)
        elif kind == "response.output_text.annotation.added":
            out = self._provider_annotation(event)
        elif kind == "response.output_text.done":
            out = self._text_done(event)
        elif kind == "response.content_part.done":
            part_key = _key(event)
            out = [*self._held(lambda key: key == part_key), self._part_done(event)]
        elif kind == "response.output_item.done":
            item_id = str(getattr(getattr(event, "item", None), "id", ""))
            out = [*self._held(lambda key: key[0] == item_id), self._item_done(event)]
        elif kind in _TERMINAL_EVENTS:
            out = [*self._held(lambda _key: True), self._terminal(event)]
        else:
            out = [event]
        return [self._numbered(item) for item in out]

    def flush(self) -> list[Any]:
        """The text every part still holds, for a stream that ended or failed before its text was done."""
        return [self._numbered(item) for item in self._held(lambda _key: True)]

    def _held(self, which: Callable[[tuple[str, int]], bool]) -> list[Any]:
        out: list[Any] = []
        for key, part in self._parts.items():
            if which(key) and part.holding:
                text, made = part.finish()
                out.extend(self._sent(self._addressed[key], part, text, made))
        return out

    def _part(self, event: Any) -> _PartCitations:
        key = _key(event)
        self._addressed[key] = event
        if key not in self._parts:
            self._parts[key] = _PartCitations(self._citations)
        return self._parts[key]

    def _delta(self, event: Any) -> list[Any]:
        part = self._part(event)
        text, made = part.feed(event.delta)
        return self._sent(event, part, text, made)

    def _sent(self, event: Any, part: _PartCitations, text: str, made: list[Any]) -> list[Any]:
        out: list[Any] = []
        if text:
            if getattr(event, "type", None) == "response.output_text.delta" and text == event.delta:
                out.append(event)
            else:
                # Token log probabilities no longer line up with text that was cut or joined.
                out.append(
                    ResponseTextDeltaEvent(
                        type="response.output_text.delta",
                        item_id=event.item_id,
                        output_index=event.output_index,
                        content_index=event.content_index,
                        delta=text,
                        logprobs=[],
                        sequence_number=0,
                    )
                )
        first = len(part.annotations) - len(made)
        out.extend(
            ResponseOutputTextAnnotationAddedEvent(
                type="response.output_text.annotation.added",
                item_id=event.item_id,
                output_index=event.output_index,
                content_index=event.content_index,
                annotation_index=first + offset,
                annotation=_AddedFileCitation(**note.model_dump())
                if isinstance(note, AnnotationFileCitation)
                else note,
                sequence_number=0,
            )
            for offset, note in enumerate(made)
        )
        return out

    def _provider_annotation(self, event: Any) -> list[Any]:
        if getattr(event, "annotation", None) is None:
            return [event]
        part = self._part(event)
        placed = part.provider_annotation(event.annotation)
        return [
            event.model_copy(update={"annotation": note, "annotation_index": len(part.annotations) - 1})
            for note in placed
        ]

    def _text_done(self, event: Any) -> list[Any]:
        part = self._part(event)
        if not part.seen:
            # No delta came: the event's own text is the part's text, sent in this event alone.
            _, made = part.feed(event.text or "")
            _, rest = part.finish()
            return [*self._sent(event, part, "", [*made, *rest]), _with_text(event, part.text)]
        text, made = part.finish()
        return [*self._sent(event, part, text, made), _with_text(event, part.text)]

    def _part_done(self, event: Any) -> Any:
        shown = self._finished(_key(event), event.part)
        return event if shown is event.part else event.model_copy(update={"part": shown})

    def _finished(self, key: tuple[str, int], part: Any) -> Any:
        """A finished snapshot of a part, as the client assembled it from this stream."""
        if getattr(part, "type", None) != "output_text":
            return part
        cited = self._parts.get(key)
        if cited is None:
            return _cited_part(part, self._citations)
        if not cited.seen and isinstance(text := getattr(part, "text", None), str):
            # The text came in this snapshot alone; an annotation event may have opened the part first.
            cited.feed(text)
            cited.finish()
        return _as_finished(part, cited)

    def _item_done(self, event: Any) -> Any:
        item = self._as_assembled(getattr(event, "item", None))
        return event if item is getattr(event, "item", None) else event.model_copy(update={"item": item})

    def _terminal(self, event: Any) -> Any:
        response = getattr(event, "response", None)
        output = getattr(response, "output", None)
        if response is None or not output:
            return event
        assembled = [self._as_assembled(item) for item in output]
        if all(new is old for new, old in zip(assembled, output, strict=True)):
            return event
        return event.model_copy(update={"response": response.model_copy(update={"output": assembled})})

    def _as_assembled(self, item: Any) -> Any:
        """A message item with each part's text and annotations as the client assembled them."""
        if getattr(item, "type", None) != "message":
            return item
        parts = list(getattr(item, "content", None) or [])
        content = [self._finished((str(item.id), index), part) for index, part in enumerate(parts)]
        if all(new is old for new, old in zip(content, parts, strict=True)):
            return item
        return item.model_copy(update={"content": content})

    def _numbered(self, event: Any) -> Any:
        if not hasattr(event, "sequence_number"):
            return event
        number, self._sequence = self._sequence, self._sequence + 1
        if event.sequence_number == number:
            return event
        return event.model_copy(update={"sequence_number": number})


def _with_text(event: Any, text: str) -> Any:
    """A text-done event carrying ``text``; its log probabilities go when the text changed."""
    if event.text == text:
        return event
    return event.model_copy(update={"text": text, "logprobs": []})


def _key(event: Any) -> tuple[str, int]:
    return str(getattr(event, "item_id", "")), int(getattr(event, "content_index", 0) or 0)
