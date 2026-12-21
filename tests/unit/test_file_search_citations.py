"""File search citations: markers taken out of the answer and made into OpenAI's ``file_citation`` annotations."""

from __future__ import annotations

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
from openai.types.responses.response_output_text import AnnotationFilePath, AnnotationURLCitation
from openai.types.responses.response_output_text_annotation_added_event import (
    AnnotationURLCitation as AddedURLCitation,
)

from gateway.services.tools import FileSearchHit
from gateway.services.tools._file_search_citations import CitedResponsesStream, FileSearchCitations, cite_response


def _citations(*shown: tuple[int, str]) -> FileSearchCitations:
    citations = FileSearchCitations()
    citations.keep(
        (number, FileSearchHit(file_id=file_id, filename=f"{file_id}.pdf", score=0.5, text="t"))
        for number, file_id in shown
    )
    return citations


def _message(text: str, annotations: list[Any] | None = None) -> ResponseOutputMessage:
    return ResponseOutputMessage(
        id="msg_1",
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
    part = _cited("Leave is sixteen weeks [1]. Refunds take 30 days [2].", _citations((1, "file-a"), (2, "file-b")))

    assert part.text == "Leave is sixteen weeks. Refunds take 30 days."
    assert _notes(part) == [("file_citation", "file-a", 22), ("file_citation", "file-b", 44)]
    assert part.annotations[0].filename == "file-a.pdf"  # type: ignore[union-attr]


def test_one_marker_naming_several_passages_cites_each_file_once() -> None:
    citations = _citations((1, "file-a"), (2, "file-a"), (3, "file-b"))

    part = _cited("Both agree [1, 2, 3].", citations)
    adjacent = _cited("Both agree [1][3].", citations)

    assert part.text == adjacent.text == "Both agree."
    assert _notes(part) == _notes(adjacent) == [("file_citation", "file-a", 10), ("file_citation", "file-b", 10)]


def test_a_bracketed_number_naming_no_shown_passage_is_the_answers_own_text() -> None:
    text = "Use items[0] and see [7], [1, 9] and [2024]."

    part = _cited(text, _citations((1, "file-a")))

    assert part.text == text
    assert part.annotations == []


def test_a_bracket_after_a_word_or_opening_a_link_is_text() -> None:
    text = "Read rows[1] and [1](https://example.com), then [1]: done [1]"

    part = _cited(text, _citations((1, "file-a")))

    assert part.text == "Read rows[1] and [1](https://example.com), then: done"
    assert [index for _, _, index in _notes(part)] == [47, 53]


def test_a_marker_inside_code_is_text() -> None:
    text = "Use `rows [1]` here [1].\n```\nprint(table [1])\n```\nAfter the block [1]."

    part = _cited(text, _citations((1, "file-a")))

    assert part.text == "Use `rows [1]` here.\n```\nprint(table [1])\n```\nAfter the block."
    assert [index for _, _, index in _notes(part)] == [19, len(part.text) - 1]


def test_a_quoted_number_never_shown_this_request_is_text() -> None:
    text = 'The policy says "see section [4]" [1].'

    part = _cited(text, _citations((1, "file-a")))

    assert part.text == 'The policy says "see section [4]".'
    assert _notes(part) == [("file_citation", "file-a", 33)]


def test_a_file_path_annotation_keeps_its_list_index() -> None:
    path = AnnotationFilePath(type="file_path", file_id="file-x", index=0)

    part = _cited("Leave [1] here.", _citations((1, "file-a")), annotations=[path])

    assert [(note.type, note.index) for note in part.annotations] == [("file_path", 0), ("file_citation", 5)]  # type: ignore[union-attr]


def test_an_answer_without_markers_is_left_alone() -> None:
    message = _message("No citation here.")
    response = _response(message)

    cite_response(response, _citations((1, "file-a")))

    assert response.output[0] is message


def test_nothing_is_cited_before_any_passage_was_shown() -> None:
    part = _cited("Leave [1].", FileSearchCitations())

    assert part.text == "Leave [1]." and part.annotations == []


def test_a_providers_annotation_moves_with_the_text_and_all_are_in_order() -> None:
    url = AnnotationURLCitation(type="url_citation", url="https://x", title="x", start_index=21, end_index=26)

    part = _cited("Leave [1] is policy: x.com.", _citations((1, "file-a")), annotations=[url])

    assert part.text == "Leave is policy: x.com."
    cited, moved = part.annotations
    assert (cited.type, cited.index) == ("file_citation", 5)  # type: ignore[union-attr]
    assert isinstance(moved, AnnotationURLCitation)
    assert part.text[moved.start_index : moved.end_index] == "x.com"


def test_an_index_counts_characters_not_bytes() -> None:
    part = _cited("Café ☕ [1]", _citations((1, "file-a")))

    assert part.text == "Café ☕"
    assert _notes(part) == [("file_citation", "file-a", 6)]


# ---------- A stream ----------


def _delta(text: str, sequence: int = 0) -> ResponseTextDeltaEvent:
    return ResponseTextDeltaEvent(
        type="response.output_text.delta",
        item_id="msg_1",
        output_index=1,
        content_index=0,
        delta=text,
        logprobs=[],
        sequence_number=sequence,
    )


def _stream_tail(raw: str) -> list[Any]:
    return [
        ResponseTextDoneEvent(
            type="response.output_text.done",
            item_id="msg_1",
            output_index=1,
            content_index=0,
            text=raw,
            logprobs=[],
            sequence_number=0,
        ),
        ResponseContentPartDoneEvent(
            type="response.content_part.done",
            item_id="msg_1",
            output_index=1,
            content_index=0,
            part=ResponseOutputText(type="output_text", text=raw, annotations=[]),
            sequence_number=0,
        ),
        ResponseOutputItemDoneEvent(
            type="response.output_item.done", item=_message(raw), output_index=1, sequence_number=0
        ),
        ResponseCompletedEvent(type="response.completed", response=_response(_message(raw)), sequence_number=0),
    ]


def _dumped(annotation: Any) -> dict[str, Any]:
    return annotation if isinstance(annotation, dict) else annotation.model_dump()


def _run(stream: CitedResponsesStream, events: list[Any]) -> list[Any]:
    return [sent for event in events for sent in stream.events(event)]


def test_a_stream_holds_a_marker_split_across_deltas_and_cites_it_after_its_text() -> None:
    raw = "Leave is sixteen weeks [12]. Done."
    deltas = ["Leave is sixteen weeks", " ", "[", "1", "2", "]. Done."]
    stream = CitedResponsesStream(_citations((12, "file-a")))

    sent = _run(stream, [_delta(text) for text in deltas] + _stream_tail(raw))

    texts = [event.delta for event in sent if event.type == "response.output_text.delta"]
    assert "".join(texts) == "Leave is sixteen weeks. Done."
    assert not any("[" in text for text in texts)
    (added,) = [event for event in sent if event.type == "response.output_text.annotation.added"]
    assert _dumped(added.annotation) == {
        "type": "file_citation",
        "file_id": "file-a",
        "filename": "file-a.pdf",
        "index": 22,
    }
    assert added.annotation_index == 0
    kinds = [event.type for event in sent]
    assert kinds.index("response.output_text.annotation.added") > kinds.index("response.output_text.delta")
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
    raw = "See [note] and [3]"
    stream = CitedResponsesStream(_citations((1, "file-a")))

    sent = _run(stream, [_delta("See ["), _delta("note] and ["), _delta("3]")] + _stream_tail(raw))

    texts = [event.delta for event in sent if event.type == "response.output_text.delta"]
    assert "".join(texts) == raw
    assert not [event for event in sent if event.type == "response.output_text.annotation.added"]


def test_a_stream_keeps_a_markdown_link_split_after_its_bracket() -> None:
    raw = "See [1](https://example.com) and [1]."
    stream = CitedResponsesStream(_citations((1, "file-a")))

    sent = _run(stream, [_delta("See [1]"), _delta("(https://example.com) and [1]"), _delta(".")] + _stream_tail(raw))

    texts = [event.delta for event in sent if event.type == "response.output_text.delta"]
    assert "".join(texts) == "See [1](https://example.com) and."
    (added,) = [event for event in sent if event.type == "response.output_text.annotation.added"]
    assert _dumped(added.annotation)["index"] == len("See [1](https://example.com) and")


def test_a_stream_keeps_an_index_split_from_its_name() -> None:
    stream = CitedResponsesStream(_citations((1, "file-a")))

    sent = _run(stream, [_delta("x = arr"), _delta("["), _delta("1"), _delta("]"), _delta(" + 2")]) + stream.flush()

    texts = [event.delta for event in sent if event.type == "response.output_text.delta"]
    assert "".join(texts) == "x = arr[1] + 2"
    assert not [event for event in sent if event.type == "response.output_text.annotation.added"]


def test_held_text_is_sent_as_a_delta_even_without_a_text_done_event() -> None:
    stream = CitedResponsesStream(_citations((1, "file-a")))
    tail = [event for event in _stream_tail("Ends [") if event.type != "response.output_text.done"]

    sent = _run(stream, [_delta("Ends [")] + tail)

    texts = [event.delta for event in sent if event.type == "response.output_text.delta"]
    assert "".join(texts) == "Ends ["
    kinds = [event.type for event in sent]
    assert kinds.index("response.content_part.done") > max(
        index for index, kind in enumerate(kinds) if kind == "response.output_text.delta"
    )


def test_a_stream_reads_a_code_fence_split_across_deltas() -> None:
    stream = CitedResponsesStream(_citations((1, "file-a")))

    sent = _run(stream, [_delta("Code: ``"), _delta("`\nx [1]\n``"), _delta("`\nDone [1].")])
    sent += stream.flush()

    texts = [event.delta for event in sent if event.type == "response.output_text.delta"]
    assert "".join(texts) == "Code: ```\nx [1]\n```\nDone."
    (added,) = [event for event in sent if event.type == "response.output_text.annotation.added"]
    assert _dumped(added.annotation)["index"] == len("Code: ```\nx [1]\n```\nDone")


@pytest.mark.parametrize("ending", ["response.incomplete", "response.failed", None])
def test_a_stream_that_ends_without_finishing_its_text_still_sends_what_was_held(ending: str | None) -> None:
    stream = CitedResponsesStream(_citations((1, "file-a")))
    terminal = _stream_tail("x")[-1].model_copy(update={"type": ending}) if ending else None

    sent = _run(stream, [_delta("Cut off mid [")] + ([terminal] if terminal else []))
    if terminal is None:
        sent += stream.flush()

    texts = [event.delta for event in sent if event.type == "response.output_text.delta"]
    assert "".join(texts) == "Cut off mid ["
    if terminal is not None:
        assert sent[-1].type == ending
    assert [event.sequence_number for event in sent] == list(range(len(sent)))


def test_a_stream_flushes_held_text_when_the_text_ends() -> None:
    raw = "Ends with a space and an open bracket ["
    stream = CitedResponsesStream(_citations((1, "file-a")))

    sent = _run(stream, [_delta(raw)] + _stream_tail(raw))

    texts = [event.delta for event in sent if event.type == "response.output_text.delta"]
    assert "".join(texts) == raw
    done = next(event for event in sent if event.type == "response.output_text.done")
    assert done.text == raw


def test_a_part_that_began_before_any_passage_was_shown_is_passed_through() -> None:
    citations = FileSearchCitations()
    stream = CitedResponsesStream(citations)
    first = stream.events(_delta("Before [1]"))
    citations.keep([(1, FileSearchHit(file_id="file-a", filename="a.pdf", score=0.5, text="t"))])

    sent = first + _run(stream, [_delta(" still [1]")] + _stream_tail("Before [1] still [1]"))

    texts = [event.delta for event in sent if event.type == "response.output_text.delta"]
    assert "".join(texts) == "Before [1] still [1]"
    assert not [event for event in sent if event.type == "response.output_text.annotation.added"]


def test_a_providers_streamed_annotation_is_moved_and_numbered_after_ours() -> None:
    stream = CitedResponsesStream(_citations((1, "file-a")))
    url = AddedURLCitation(type="url_citation", url="https://x", title="x", start_index=14, end_index=19)
    provider = ResponseOutputTextAnnotationAddedEvent(
        type="response.output_text.annotation.added",
        item_id="msg_1",
        output_index=1,
        content_index=0,
        annotation_index=0,
        annotation=url,
        sequence_number=0,
    )

    sent = _run(stream, [_delta("Leave [1] see x.com."), provider])

    added = [event for event in sent if event.type == "response.output_text.annotation.added"]
    notes = [_dumped(event.annotation) for event in added]
    assert [(event.annotation_index, note["type"]) for event, note in zip(added, notes, strict=True)] == [
        (0, "file_citation"),
        (1, "url_citation"),
    ]
    assert (notes[1]["start_index"], notes[1]["end_index"]) == (10, 15)
