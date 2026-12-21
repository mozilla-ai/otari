"""Citations of file search passages in a Responses answer, placed where the answer uses them.

The model is asked to write a passage's number in square brackets, ``[3]``, right after what it
took from it. A marker whose every number names a passage this request showed the model is taken
out of the text, with the spaces before it, and becomes one ``file_citation`` annotation per cited
file at the place it stood, as OpenAI's own file search returns them: clean text, and an ``index``
saying where a citation goes. Any other bracketed number is the answer's own text and stays, and
so is any inside code: between backtick runs of one length, which covers inline code and fences.
A model that writes no marker gets no annotation. An ``index`` counts characters (code points) of
the text the client receives; an annotation the provider added has its positions moved to match.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from openai.types.responses import ResponseOutputTextAnnotationAddedEvent, ResponseTextDeltaEvent
from openai.types.responses.response_output_text import AnnotationFileCitation
from openai.types.responses.response_output_text_annotation_added_event import (
    AnnotationFileCitation as _AddedFileCitation,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from gateway.services.tools._file_search_seam import FileSearchHit

# Not straight after a letter or digit (``x[1]`` is code) and not opening a Markdown link (``[1](url)``).
_MARKER = re.compile(r"[ \t]*(?<!\w)\[(\d{1,6}(?:[ \t]*,[ \t]*\d{1,6})*)\](?!\()")
# The end of streamed text that may still become a marker, or one whose next character is not known yet,
# or a backtick run that may grow.
_OPEN_TAIL = re.compile(r"(?:`+|[ \t]*(?:\[[\d, \t]*\]?)?)\Z")
_BACKTICKS = re.compile(r"`+")
# Longer than any marker worth waiting for: past it, the held text is sent as it is.
_HOLD_MAX_CHARS = 64
_POSITION_FIELDS = ("index", "start_index", "end_index")
_TERMINAL_EVENTS = frozenset({"response.completed", "response.incomplete", "response.failed"})

CITATION_INSTRUCTION = (
    "When you use a passage, cite it by writing its number in square brackets right after the claim, like [3]."
)


@dataclass(frozen=True)
class _CitedFile:
    file_id: str
    filename: str


class FileSearchCitations:
    """The passages one request's model was shown, by the number it read each under."""

    def __init__(self) -> None:
        self._shown: dict[int, _CitedFile] = {}

    def keep(self, shown: Iterable[tuple[int, FileSearchHit]]) -> None:
        """Make ``shown`` citable: passages the model read, by their numbers."""
        for number, hit in shown:
            self._shown[number] = _CitedFile(hit.file_id, hit.filename)

    def any(self) -> bool:
        return bool(self._shown)

    def files_for(self, numbers: Iterable[int]) -> list[_CitedFile] | None:
        """The files ``numbers`` name, each once; ``None`` unless every number names a shown passage."""
        files: dict[str, _CitedFile] = {}
        for number in numbers:
            cited = self._shown.get(number)
            if cited is None:
                return None
            files.setdefault(cited.file_id, cited)
        return list(files.values()) or None


@dataclass(frozen=True)
class _Found:
    start: int
    end: int
    numbers: str


class _PartCitations:
    """One ``output_text`` part's text as it arrives, its markers taken out and their citations made."""

    def __init__(self, citations: FileSearchCitations) -> None:
        self._citations = citations
        self._pending = ""
        self._raw_settled = 0
        # Where markers were taken out, in positions of the text as the model wrote it.
        self._removed: list[tuple[int, int]] = []
        # The backtick run that opened the code the text is in, if it is in code.
        self._code: str | None = None
        # The last character settled, which decides whether a marker starting the next text follows a word.
        self._before = ""
        self.text = ""
        self.annotations: list[Any] = []

    def feed(self, delta: str) -> tuple[str, list[AnnotationFileCitation]]:
        """The text the client can be sent now, and the citations it brings; a possible marker waits."""
        pending = self._pending + delta
        held = len(pending) - (match.start() if (match := _OPEN_TAIL.search(pending)) else len(pending))
        if held > _HOLD_MAX_CHARS:
            held = 0
        self._pending = pending[len(pending) - held :]
        return self._settle(pending[: len(pending) - held])

    @property
    def holding(self) -> bool:
        return bool(self._pending)

    def finish(self) -> tuple[str, list[AnnotationFileCitation]]:
        """Whatever was held back, settled: the text has ended."""
        pending, self._pending = self._pending, ""
        return self._settle(pending)

    def provider_annotation(self, annotation: Any) -> Any:
        """``annotation`` with its positions moved past the markers taken out, kept among the part's."""
        moved = _with_positions(annotation, self._clean_position)
        self.annotations.append(moved)
        return moved

    def _settle(self, raw: str) -> tuple[str, list[AnnotationFileCitation]]:
        pieces: list[str] = []
        made: list[AnnotationFileCitation] = []
        clean = len(self.text)
        position = 0
        scanned = 0
        # The search starts past ``self._before``, which the marker's look back still reads.
        seen = self._before + raw
        for found in _MARKER.finditer(seen, len(self._before)):
            match = _Found(found.start() - len(self._before), found.end() - len(self._before), found.group(1))
            self._code = _code_after(self._code, raw[scanned : match.start])
            scanned = match.start
            if self._code is not None:
                continue
            files = self._citations.files_for(int(number) for number in match.numbers.split(","))
            if files is None:
                continue
            pieces.append(raw[position : match.start])
            clean += match.start - position
            made.extend(
                AnnotationFileCitation(type="file_citation", file_id=file.file_id, filename=file.filename, index=clean)
                for file in files
            )
            self._removed.append((self._raw_settled + match.start, self._raw_settled + match.end))
            position = match.end
        self._code = _code_after(self._code, raw[scanned:])
        pieces.append(raw[position:])
        text = "".join(pieces)
        self._raw_settled += len(raw)
        self._before = raw[-1:] or self._before
        self.text += text
        self.annotations.extend(made)
        return text, made

    def _clean_position(self, raw: int) -> int:
        return raw - sum(min(raw, end) - start for start, end in self._removed if start < raw)


def _code_after(code: str | None, text: str) -> str | None:
    """Whether ``text`` leaves the answer in code: a backtick run opens code and the same run closes it."""
    for run in _BACKTICKS.finditer(text):
        if code is None:
            code = run.group()
        elif run.group() == code:
            code = None
    return code


def _with_positions(annotation: Any, moved: Any) -> Any:
    def read(name: str) -> Any:
        return annotation.get(name) if isinstance(annotation, dict) else getattr(annotation, name, None)

    # A ``file_path`` annotation's ``index`` is the file's place in a list, not in the text.
    fields = () if read("type") == "file_path" else _POSITION_FIELDS
    update = {name: moved(value) for name in fields if isinstance(value := read(name), int)}
    if isinstance(annotation, dict):
        return {**annotation, **update}
    return annotation.model_copy(update=update) if update and hasattr(annotation, "model_copy") else annotation


def _cited_part(part: Any, citations: FileSearchCitations) -> Any:
    """An ``output_text`` part with its markers taken out and its citations added."""
    text = getattr(part, "text", None)
    if getattr(part, "type", None) != "output_text" or not isinstance(text, str):
        return part
    cited = _PartCitations(citations)
    cited.feed(text)
    cited.finish()
    if not cited.annotations:
        return part
    ours = list(cited.annotations)
    provider = [cited.provider_annotation(note) for note in getattr(part, "annotations", None) or []]
    # Ordered by where each goes, a provider's first at one place, as OpenAI lists them.
    annotations = sorted([*provider, *ours], key=_place)
    return part.model_copy(update={"text": cited.text, "annotations": annotations})


def _place(note: Any) -> int:
    for name in ("index", "start_index"):
        value = note.get(name) if isinstance(note, dict) else getattr(note, name, None)
        if isinstance(value, int):
            return value
    return 0


def cite_response(response: Any, citations: FileSearchCitations) -> None:
    """Take the markers out of ``response``'s answer text and annotate the files they cite, in place."""
    if not citations.any():
        return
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

    Each text delta is sent once what it ends with cannot still become a marker; a citation follows
    the delta it lands in as ``response.output_text.annotation.added``. The finished text, part, item
    and response carry the text the client assembled and every annotation. Sequence numbers are
    given anew, so the events this adds keep them in order.
    """

    def __init__(self, citations: FileSearchCitations) -> None:
        self._citations = citations
        # A part that began before any passage was shown is passed through as it is.
        self._parts: dict[tuple[str, int], _PartCitations | None] = {}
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
            out = [*self._held(), self._part_done(event)]
        elif kind == "response.output_item.done":
            out = [*self._held(), self._item_done(event)]
        elif kind in _TERMINAL_EVENTS:
            out = [*self._held(), self._terminal(event)]
        else:
            out = [event]
        return [self._numbered(item) for item in out]

    def flush(self) -> list[Any]:
        """The text every part still holds, for a stream that ended or failed before its text was done."""
        return [self._numbered(item) for item in self._held()]

    def _held(self) -> list[Any]:
        out: list[Any] = []
        for key, part in self._parts.items():
            if part is not None and part.holding:
                text, made = part.finish()
                out.extend(self._sent(self._addressed[key], part, text, made))
        return out

    def _part(self, event: Any) -> _PartCitations | None:
        key = (str(getattr(event, "item_id", "")), int(getattr(event, "content_index", 0) or 0))
        self._addressed[key] = event
        if key not in self._parts:
            self._parts[key] = _PartCitations(self._citations) if self._citations.any() else None
        return self._parts[key]

    def _delta(self, event: Any) -> list[Any]:
        part = self._part(event)
        if part is None:
            return [event]
        text, made = part.feed(event.delta)
        return self._sent(event, part, text, made)

    def _sent(self, event: Any, part: _PartCitations, text: str, made: list[AnnotationFileCitation]) -> list[Any]:
        out: list[Any] = []
        if text:
            if getattr(event, "type", None) == "response.output_text.delta":
                out.append(event.model_copy(update={"delta": text}))
            else:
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
                annotation=_AddedFileCitation(**note.model_dump()),
                sequence_number=0,
            )
            for offset, note in enumerate(made)
        )
        return out

    def _provider_annotation(self, event: Any) -> list[Any]:
        part = self._part(event)
        if part is None:
            return [event]
        moved = part.provider_annotation(event.annotation)
        return [event.model_copy(update={"annotation": moved, "annotation_index": len(part.annotations) - 1})]

    def _text_done(self, event: Any) -> list[Any]:
        part = self._part(event)
        if part is None:
            return [event]
        text, made = part.finish()
        return [*self._sent(event, part, text, made), event.model_copy(update={"text": part.text})]

    def _finished(self, item_id: str, content_index: int) -> _PartCitations | None:
        part = self._parts.get((item_id, content_index))
        if part is not None:
            part.finish()
        return part

    def _part_done(self, event: Any) -> Any:
        part = self._finished(str(getattr(event, "item_id", "")), int(getattr(event, "content_index", 0) or 0))
        if part is None or getattr(event.part, "type", None) != "output_text":
            return event
        shown = event.part.model_copy(update={"text": part.text, "annotations": list(part.annotations)})
        return event.model_copy(update={"part": shown})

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
        content = list(getattr(item, "content", None) or [])
        changed = False
        for index, part in enumerate(content):
            cited = self._finished(str(item.id), index)
            if cited is not None and getattr(part, "type", None) == "output_text":
                content[index] = part.model_copy(update={"text": cited.text, "annotations": list(cited.annotations)})
                changed = True
        return item.model_copy(update={"content": content}) if changed else item

    def _numbered(self, event: Any) -> Any:
        if not hasattr(event, "sequence_number"):
            return event
        number, self._sequence = self._sequence, self._sequence + 1
        if event.sequence_number == number:
            return event
        return event.model_copy(update={"sequence_number": number})
