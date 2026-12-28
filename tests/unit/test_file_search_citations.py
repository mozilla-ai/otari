"""File search citations: markers taken out of the answer and made into OpenAI's ``file_citation`` annotations."""

from __future__ import annotations

import random
import time
from typing import Any

import pytest
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseContentPartDoneEvent,
    ResponseOutputItemDoneEvent,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseOutputTextAnnotationAddedEvent,
    ResponseTextDeltaEvent,
    ResponseTextDoneEvent,
)
from openai.types.responses.response_output_text import (
    AnnotationContainerFileCitation,
    AnnotationFilePath,
    AnnotationURLCitation,
    Logprob,
)
from openai.types.responses.response_output_text_annotation_added_event import (
    AnnotationURLCitation as AddedURLCitation,
)

from gateway.services.tools import FileSearchHit
from gateway.services.tools._file_search_citations import CitedResponsesStream, FileSearchCitations, cite_response

_TAG = "ab12"


def _citations(*shown: tuple[int, str], tag: str = _TAG) -> FileSearchCitations:
    citations = FileSearchCitations(tag)
    citations.keep(
        (number, FileSearchHit(file_id=file_id, filename=f"{file_id}.pdf", score=0.5, text="t"))
        for number, file_id in shown
    )
    citations.sent()
    return citations


def _m(number: int, tag: str = _TAG) -> str:
    return f"【{tag}†{number}】"


def _message(text: str, annotations: list[Any] | None = None, item_id: str = "msg_1") -> ResponseOutputMessage:
    return ResponseOutputMessage(
        id=item_id,
        type="message",
        role="assistant",
        status="completed",
        content=[ResponseOutputText(type="output_text", text=text, annotations=annotations or [])],
    )


def _response(*output: Any) -> Response:
    return Response(
        id="resp_1",
        created_at=0.0,
        model="m",
        object="response",
        status="completed",
        output=list(output),
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )


def _cited(text: str, citations: FileSearchCitations, annotations: list[Any] | None = None) -> ResponseOutputText:
    response = _response(_message(text, annotations))
    cite_response(response, citations)
    message = response.output[0]
    assert isinstance(message, ResponseOutputMessage)
    part = message.content[0]
    assert isinstance(part, ResponseOutputText)
    return part


def _notes(part: ResponseOutputText) -> list[tuple[str, str, int]]:
    return [(note.type, getattr(note, "file_id", ""), getattr(note, "index", -1)) for note in part.annotations]


# ---------- A whole answer ----------


def test_a_marker_becomes_a_citation_where_it_stood_and_leaves_the_text() -> None:
    text = f"Leave is sixteen weeks{_m(1)}. Refunds take 30 days {_m(2)}."

    part = _cited(text, _citations((1, "file-a"), (2, "file-b")))

    assert part.text == "Leave is sixteen weeks. Refunds take 30 days."
    assert _notes(part) == [("file_citation", "file-a", 22), ("file_citation", "file-b", 44)]
    assert part.annotations[0].filename == "file-a.pdf"  # type: ignore[union-attr]


def test_markers_in_a_row_cite_each_file_once() -> None:
    citations = _citations((1, "file-a"), (2, "file-a"), (3, "file-b"))

    part = _cited(f"Both agree{_m(1)}{_m(2)}{_m(3)}.", citations)

    assert part.text == "Both agree."
    assert _notes(part) == [("file_citation", "file-a", 10), ("file_citation", "file-b", 10)]


@pytest.mark.parametrize(
    "text",
    [
        "The list is [1, 2, 3] here.",
        "x = [2]",
        "    for row in rows[1]:\n        print(row [1])",
        "See [1] and [2] from the web results.",
        "参见【1】和【3】。",
        "Use `【1】` or a link [1](https://example.com).",
        "Malformed 【ab12†١】 and 【AB12†1】 and 【ab12†1 stay.",
    ],
)
def test_ordinary_text_with_brackets_and_numbers_is_left_alone(text: str) -> None:
    part = _cited(text, _citations((1, "file-a"), (2, "file-b"), (3, "file-c")))

    assert part.text == text
    assert part.annotations == []


def test_a_marker_from_an_earlier_response_is_dropped_without_a_citation() -> None:
    text = f"Before{_m(1, tag='ffff')} and now{_m(1)}."

    part = _cited(text, _citations((1, "file-a")))

    assert part.text == "Before and now."
    assert _notes(part) == [("file_citation", "file-a", 14)]


def test_a_marker_naming_no_shown_passage_is_dropped_without_a_citation() -> None:
    part = _cited(f"Leave{_m(7)} and pay{_m(1)}.", _citations((1, "file-a")))

    assert part.text == "Leave and pay."
    assert _notes(part) == [("file_citation", "file-a", 13)]


@pytest.mark.parametrize(
    ("text", "clean", "index"),
    [
        (f"育儿假为十六周{_m(1)}。", "育儿假为十六周。", 7),
        (f"weeks{_m(1)}.", "weeks.", 5),
        (f"Café ☕ {_m(1)}", "Café ☕", 6),
        (f"`code`{_m(1)}", "`code`", 6),
    ],
)
def test_a_marker_counts_after_any_character_and_indexes_count_characters(text: str, clean: str, index: int) -> None:
    part = _cited(text, _citations((1, "file-a")))

    assert part.text == clean
    assert _notes(part) == [("file_citation", "file-a", index)]


def test_only_one_space_before_a_marker_goes_with_it() -> None:
    part = _cited(f"a  {_m(1)}.", _citations((1, "file-a")))

    assert part.text == "a ."
    assert _notes(part) == [("file_citation", "file-a", 2)]


def test_a_marker_between_two_words_keeps_them_apart() -> None:
    part = _cited(f"a {_m(1)}b", _citations((1, "file-a")))

    assert part.text == "a b"
    assert _notes(part) == [("file_citation", "file-a", 2)]


def test_an_answer_without_markers_is_left_alone() -> None:
    message = _message("No citation here.")
    response = _response(message)

    cite_response(response, _citations((1, "file-a")))

    assert response.output[0] is message


def test_a_providers_annotation_moves_with_the_text_in_the_order_a_stream_sends_it() -> None:
    raw = f"Leave{_m(1)} is policy: x.com."
    start = raw.index("x.com")
    url = AnnotationURLCitation(type="url_citation", url="https://x", title="x", start_index=start, end_index=start + 5)

    part = _cited(raw, _citations((1, "file-a")), annotations=[url])

    assert part.text == "Leave is policy: x.com."
    cited, moved = part.annotations
    assert (cited.type, cited.index) == ("file_citation", 5)  # type: ignore[union-attr]
    assert isinstance(moved, AnnotationURLCitation)
    assert part.text[moved.start_index : moved.end_index] == "x.com"


def test_a_file_path_annotation_keeps_its_list_index() -> None:
    path = AnnotationFilePath(type="file_path", file_id="file-x", index=0)

    part = _cited(f"Leave{_m(1)} here.", _citations((1, "file-a")), annotations=[path])

    assert [(note.type, note.index) for note in part.annotations] == [("file_path", 0), ("file_citation", 5)]  # type: ignore[union-attr]


@pytest.mark.parametrize("filler", [" ", "\t", "【", "【ab12†", "a"])
def test_a_long_answer_is_read_in_linear_time(filler: str) -> None:
    started = time.perf_counter()
    part = _cited(filler * 200_000 + f"end{_m(1)}", _citations((1, "file-a")))
    elapsed = time.perf_counter() - started

    assert part.text.endswith("end")
    assert elapsed < 2.0


# ---------- A stream ----------


def _delta(text: str, item_id: str = "msg_1", content_index: int = 0) -> ResponseTextDeltaEvent:
    return ResponseTextDeltaEvent(
        type="response.output_text.delta",
        item_id=item_id,
        output_index=1,
        content_index=content_index,
        delta=text,
        logprobs=[],
        sequence_number=0,
    )


def _text_done(raw: str, item_id: str = "msg_1") -> ResponseTextDoneEvent:
    return ResponseTextDoneEvent(
        type="response.output_text.done",
        item_id=item_id,
        output_index=1,
        content_index=0,
        text=raw,
        logprobs=[],
        sequence_number=0,
    )


def _stream_tail(raw: str, annotations: list[Any] | None = None, logprobs: list[Any] | None = None) -> list[Any]:
    """The events that finish a part whose text was ``raw``, the provider's snapshots holding ``annotations``."""
    part = ResponseOutputText(type="output_text", text=raw, annotations=annotations or [], logprobs=logprobs)
    message = _message(raw).model_copy(update={"content": [part]})
    return [
        _text_done(raw).model_copy(update={"logprobs": logprobs or []}),
        ResponseContentPartDoneEvent(
            type="response.content_part.done",
            item_id="msg_1",
            output_index=1,
            content_index=0,
            part=part,
            sequence_number=0,
        ),
        ResponseOutputItemDoneEvent(type="response.output_item.done", item=message, output_index=1, sequence_number=0),
        ResponseCompletedEvent(type="response.completed", response=_response(message), sequence_number=0),
    ]


def _finished_parts(sent: list[Any]) -> list[ResponseOutputText]:
    """The part as the content-part, item and response snapshots each finish it."""
    by_type = {event.type: event for event in sent}
    return [
        by_type["response.content_part.done"].part,
        by_type["response.output_item.done"].item.content[0],
        by_type["response.completed"].response.output[0].content[0],
    ]


def _dumped(annotation: Any) -> dict[str, Any]:
    return annotation if isinstance(annotation, dict) else annotation.model_dump()


def _run(stream: CitedResponsesStream, events: list[Any]) -> list[Any]:
    return [sent for event in events for sent in stream.events(event)]


def _texts(sent: list[Any]) -> str:
    return "".join(event.delta for event in sent if event.type == "response.output_text.delta")


def _added(sent: list[Any]) -> list[Any]:
    return [event for event in sent if event.type == "response.output_text.annotation.added"]


def test_a_stream_holds_a_marker_split_across_deltas_and_cites_it_after_its_text() -> None:
    raw = f"Leave is sixteen weeks {_m(12)}. Done."
    marker = _m(12)
    deltas = ["Leave is sixteen weeks", " ", marker[:1], marker[1:4], marker[4:7], marker[7:], ". Done."]
    stream = CitedResponsesStream(_citations((12, "file-a")))

    sent = _run(stream, [_delta(text) for text in deltas] + _stream_tail(raw))

    assert _texts(sent) == "Leave is sixteen weeks. Done."
    assert not any("【" in event.delta for event in sent if event.type == "response.output_text.delta")
    (added,) = _added(sent)
    assert _dumped(added.annotation) == {
        "type": "file_citation",
        "file_id": "file-a",
        "filename": "file-a.pdf",
        "index": 22,
    }
    assert added.annotation_index == 0
    by_type = {event.type: event for event in sent}
    assert by_type["response.output_text.done"].text == "Leave is sixteen weeks. Done."
    for part in (
        by_type["response.content_part.done"].part,
        by_type["response.output_item.done"].item.content[0],
        by_type["response.completed"].response.output[0].content[0],
    ):
        assert part.text == "Leave is sixteen weeks. Done."
        assert [(note.file_id, note.index) for note in part.annotations] == [("file-a", 22)]
    assert [event.sequence_number for event in sent] == list(range(len(sent)))


def test_a_stream_releases_a_bracket_that_turns_out_not_to_be_a_marker() -> None:
    raw = "See 【note】 and 【ab12†x】 and 【1】"
    stream = CitedResponsesStream(_citations((1, "file-a")))

    sent = _run(stream, [_delta("See 【"), _delta("note】 and 【ab12†"), _delta("x】 and 【"), _delta("1】")])
    sent += _run(stream, _stream_tail(raw))

    assert _texts(sent) == raw
    assert not _added(sent)


def test_a_stream_holds_no_more_than_a_marker_and_the_space_before_it() -> None:
    stream = CitedResponsesStream(_citations((1, "file-a")))

    sent = _run(stream, [_delta(" " * 500 + "x  "), _delta("\t" * 300)])

    assert _texts(sent) == " " * 500 + "x  " + "\t" * 299


@pytest.mark.parametrize("ending", ["response.incomplete", "response.failed", None])
def test_a_stream_that_ends_without_finishing_its_text_still_sends_what_was_held(ending: str | None) -> None:
    stream = CitedResponsesStream(_citations((1, "file-a")))
    terminal = _stream_tail("x")[-1].model_copy(update={"type": ending}) if ending else None

    sent = _run(stream, [_delta("Cut off mid 【ab")] + ([terminal] if terminal else []))
    if terminal is None:
        sent += stream.flush()

    assert _texts(sent) == "Cut off mid 【ab"
    if terminal is not None:
        assert sent[-1].type == ending
    assert [event.sequence_number for event in sent] == list(range(len(sent)))


def test_held_text_is_sent_as_a_delta_even_without_a_text_done_event() -> None:
    stream = CitedResponsesStream(_citations((1, "file-a")))
    tail = [event for event in _stream_tail("Ends 【") if event.type != "response.output_text.done"]

    sent = _run(stream, [_delta("Ends 【"), *tail])

    assert _texts(sent) == "Ends 【"
    kinds = [event.type for event in sent]
    last_delta = max(index for index, kind in enumerate(kinds) if kind == "response.output_text.delta")
    assert kinds.index("response.content_part.done") > last_delta


def test_finishing_one_part_flushes_only_that_part() -> None:
    stream = CitedResponsesStream(_citations((1, "file-a")))
    other = ResponseContentPartDoneEvent(
        type="response.content_part.done",
        item_id="msg_2",
        output_index=2,
        content_index=0,
        part=ResponseOutputText(type="output_text", text="b 【", annotations=[]),
        sequence_number=0,
    )

    sent = _run(stream, [_delta("a 【"), _delta("b 【", item_id="msg_2"), other])

    assert _texts(sent) == "ab 【"


def test_a_text_done_without_deltas_keeps_its_own_text() -> None:
    stream = CitedResponsesStream(_citations((1, "file-a")))

    sent = _run(stream, [_text_done(f"All at once{_m(1)}.")])

    assert sent[-1].text == "All at once."
    assert [_dumped(event.annotation)["index"] for event in _added(sent)] == [11]
    assert _texts(sent) == ""


def test_a_delta_that_was_cut_loses_its_log_probabilities() -> None:
    stream = CitedResponsesStream(_citations((1, "file-a")))
    logprobs = [{"token": "t", "logprob": -0.1, "top_logprobs": []}]
    whole = _delta("intact").model_copy(update={"logprobs": logprobs})
    cut = _delta(f"cut{_m(1)}").model_copy(update={"logprobs": logprobs})

    first, second = _run(stream, [whole]), _run(stream, [cut])

    assert first[0].logprobs == logprobs
    assert second[0].delta == "cut" and second[0].logprobs == []


def test_a_providers_annotation_waits_while_a_marker_is_held() -> None:
    stream = CitedResponsesStream(_citations((1, "file-a")))
    raw = f"Leave {_m(1)} see x.com."
    start = raw.index("x.com")
    url = AddedURLCitation(type="url_citation", url="https://x", title="x", start_index=start, end_index=start + 5)
    provider = ResponseOutputTextAnnotationAddedEvent(
        type="response.output_text.annotation.added",
        item_id="msg_1",
        output_index=1,
        content_index=0,
        annotation_index=0,
        annotation=url,
        sequence_number=0,
    )

    sent = _run(stream, [_delta("Leave 【ab"), provider, _delta("12†1】 see x.com.")])

    notes = [_dumped(event.annotation) for event in _added(sent)]
    assert [(event.annotation_index, note["type"]) for event, note in zip(_added(sent), notes, strict=True)] == [
        (0, "file_citation"),
        (1, "url_citation"),
    ]
    text = _texts(sent)
    assert text[notes[1]["start_index"] : notes[1]["end_index"]] == "x.com"


def _provider_event(annotation: Any) -> ResponseOutputTextAnnotationAddedEvent:
    return ResponseOutputTextAnnotationAddedEvent(
        type="response.output_text.annotation.added",
        item_id="msg_1",
        output_index=1,
        content_index=0,
        annotation_index=0,
        annotation=annotation,
        sequence_number=0,
    )


def test_a_providers_annotation_between_two_markers_of_one_file_does_not_cite_it_twice() -> None:
    stream = CitedResponsesStream(_citations((1, "file-a"), (2, "file-a")))
    url = AddedURLCitation(type="url_citation", url="https://x", title="x", start_index=0, end_index=4)

    sent = _run(stream, [_delta(f"Both{_m(1)}"), _provider_event(url), _delta(f"{_m(2)}.")])

    assert [_dumped(event.annotation)["type"] for event in _added(sent)] == ["url_citation", "file_citation"]


def test_an_annotation_only_in_the_providers_snapshot_is_kept_and_moved() -> None:
    stream = CitedResponsesStream(_citations((1, "file-a")))
    raw = f"Leave{_m(1)} is in report.csv."
    start = raw.index("report.csv")
    container = AnnotationContainerFileCitation(
        type="container_file_citation",
        container_id="cntr_1",
        file_id="cfile_1",
        filename="report.csv",
        start_index=start,
        end_index=start + 10,
    )

    sent = _run(stream, [_delta(raw), *_stream_tail(raw, annotations=[container])])

    for part in _finished_parts(sent):
        assert part.text == "Leave is in report.csv."
        cited, kept = (_dumped(note) for note in part.annotations)
        assert (cited["type"], cited["index"]) == ("file_citation", 5)
        assert kept["file_id"] == "cfile_1"
        assert part.text[kept["start_index"] : kept["end_index"]] == "report.csv"


def test_a_providers_annotation_in_both_its_events_and_its_snapshot_is_kept_once() -> None:
    stream = CitedResponsesStream(_citations((1, "file-a")))
    raw = f"Leave{_m(1)} see x.com."
    start = raw.index("x.com")
    url = AnnotationURLCitation(type="url_citation", url="https://x", title="x", start_index=start, end_index=start + 5)

    sent = _run(
        stream,
        [_delta(raw), _provider_event(AddedURLCitation(**url.model_dump())), *_stream_tail(raw, annotations=[url])],
    )

    for part in _finished_parts(sent):
        assert [note.type for note in part.annotations] == ["file_citation", "url_citation"]


def test_a_part_whose_text_comes_only_in_its_snapshot_keeps_it_after_an_annotation_event() -> None:
    stream = CitedResponsesStream(_citations((1, "file-a")))
    raw = f"Only in the snapshot{_m(1)} see x.com."
    start = raw.index("x.com")
    url = AnnotationURLCitation(type="url_citation", url="https://x", title="x", start_index=start, end_index=start + 5)

    sent = _run(stream, [_provider_event(AddedURLCitation(**url.model_dump())), *_stream_tail(raw)[1:]])

    for part in _finished_parts(sent):
        assert part.text == "Only in the snapshot see x.com."
        assert [_dumped(note)["type"] for note in part.annotations] == ["file_citation", "url_citation"]
        url_note = _dumped(part.annotations[1])
        assert part.text[url_note["start_index"] : url_note["end_index"]] == "x.com"


def test_an_annotation_sent_only_as_an_event_takes_its_place_among_the_snapshots() -> None:
    stream = CitedResponsesStream(_citations((1, "file-a")))
    raw = "ab cd."
    first = AnnotationURLCitation(type="url_citation", url="https://a", title="a", start_index=0, end_index=1)
    second = AnnotationURLCitation(type="url_citation", url="https://b", title="b", start_index=1, end_index=2)
    events = [_provider_event(AddedURLCitation(**note.model_dump())) for note in (first, second)]

    sent = _run(stream, [_delta(raw), *events, *_stream_tail(raw, annotations=[second])])

    for part in _finished_parts(sent):
        assert [_dumped(note)["url"] for note in part.annotations] == ["https://a", "https://b"]


def test_an_annotation_event_without_an_annotation_adds_nothing() -> None:
    stream = CitedResponsesStream(_citations((1, "file-a")))
    empty = _provider_event(
        AddedURLCitation(type="url_citation", url="https://x", title="x", start_index=0, end_index=1)
    )
    empty = empty.model_copy(update={"annotation": None})

    sent = _run(stream, [_delta(f"ab{_m(1)}."), empty, *_stream_tail(f"ab{_m(1)}.")])

    for part in _finished_parts(sent):
        assert None not in part.annotations
        assert [_dumped(note)["type"] for note in part.annotations] == ["file_citation"]


_LOGPROBS = [Logprob(token="t", logprob=-0.1, top_logprobs=[], bytes=[])]


@pytest.mark.parametrize(("raw", "kept"), [(f"cut{_m(1)}.", False), ("intact.", True)])
def test_finished_text_keeps_its_log_probabilities_only_if_unchanged(raw: str, kept: bool) -> None:
    stream = CitedResponsesStream(_citations((1, "file-a")))

    sent = _run(stream, [_delta(raw), *_stream_tail(raw, logprobs=_LOGPROBS)])

    done = next(event for event in sent if event.type == "response.output_text.done")
    assert bool(done.logprobs) is kept
    for part in _finished_parts(sent):
        assert bool(part.logprobs) is kept
    whole = _response(_stream_tail(raw, logprobs=_LOGPROBS)[2].item)
    cite_response(whole, _citations((1, "file-a")))
    assert bool(whole.output[0].content[0].logprobs) is kept  # type: ignore[union-attr,index]


def test_a_part_never_streamed_still_loses_its_markers_in_the_finished_response() -> None:
    stream = CitedResponsesStream(_citations((1, "file-a")))
    raw = f"Only in the snapshot{_m(1)}."

    (completed,) = _run(stream, [_stream_tail(raw)[-1]])

    part = completed.response.output[0].content[0]
    assert part.text == "Only in the snapshot."
    assert [(note.type, note.index) for note in part.annotations] == [("file_citation", 20)]


# ---------- Streamed and whole agree ----------

_ATOMS = [
    "a",
    "b",
    " ",
    "  ",
    "\t",
    "\n",
    "é",
    "😀",
    "e\u0301",
    "育儿",
    "【",
    "】",
    "†",
    "[1]",
    "【1】",
    "`",
    _m(1),
    _m(2),
    _m(3),
    _m(9),
    _m(1, tag="ffff"),
    "【ab12†",
    "【ab1",
    " " * 70,
]


_Note = tuple[str, str, int, int]


def _key_of(note: Any) -> _Note:
    dumped = _dumped(note)
    if dumped["type"] == "file_citation":
        return ("file_citation", dumped["file_id"], dumped["index"], dumped["index"])
    return (dumped["type"], dumped["url"], dumped["start_index"], dumped["end_index"])


def _url(start: int, end: int, number: int) -> AnnotationURLCitation:
    return AnnotationURLCitation(
        type="url_citation", url=f"https://x/{number}", title="x", start_index=start, end_index=end
    )


def _whole(text: str, citations: FileSearchCitations, urls: list[AnnotationURLCitation]) -> tuple[str, list[_Note]]:
    part = _cited(text, citations, annotations=list(urls))
    return part.text, [_key_of(note) for note in part.annotations]


def _streamed(
    text: str, citations: FileSearchCitations, cuts: list[int], urls: list[AnnotationURLCitation], rng: random.Random
) -> tuple[str, list[_Note]]:
    pieces = [text[start:end] for start, end in zip([0, *cuts], [*cuts, len(text)], strict=True)]
    ends = [*cuts, len(text)]
    # A provider sends an annotation once the text it covers has streamed, sometimes some deltas later.
    arrives = {url.url: rng.choice([end for end in ends if end >= url.end_index]) for url in urls}
    events: list[Any] = []
    for end, piece in zip(ends, pieces, strict=True):
        events.append(_delta(piece))
        events += [_provider_event(AddedURLCitation(**url.model_dump())) for url in urls if arrives[url.url] == end]
    stream = CitedResponsesStream(citations)
    sent = _run(stream, events + _stream_tail(text, annotations=list(urls)))
    finished = [_key_of_part(part) for part in _finished_parts(sent)]
    assert finished[0] == finished[1] == finished[2]
    final_text, final_notes = finished[-1]
    added = [_key_of(event.annotation) for event in _added(sent)]
    assert _texts(sent) == final_text
    # Events go out as they are made; the finished snapshots put them in position order.
    assert sorted(added) == sorted(final_notes)
    assert [event.annotation_index for event in _added(sent)] == list(range(len(added)))
    return final_text, final_notes


def _key_of_part(part: ResponseOutputText) -> tuple[str, list[_Note]]:
    return part.text, [_key_of(note) for note in part.annotations]


def test_a_streamed_answer_matches_the_whole_one_however_it_is_split() -> None:
    rng = random.Random(4225)
    citations = _citations((1, "file-a"), (2, "file-b"), (3, "file-a"))
    for _ in range(3000):
        text = "".join(rng.choice(_ATOMS) for _ in range(rng.randint(1, 14)))
        cuts = sorted(rng.sample(range(1, len(text)), rng.randint(0, len(text) - 1))) if len(text) > 1 else []
        ends = sorted(rng.choices([*cuts, len(text)], k=rng.randint(0, 3)))
        urls = [_url(rng.randint(0, end), end, number) for number, end in enumerate(ends)]
        assert _streamed(text, citations, cuts, urls, rng) == _whole(text, citations, urls), (text, cuts, urls)
