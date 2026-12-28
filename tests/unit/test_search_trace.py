"""The search trace read from a Chat Completions answer's tool call entries and its text."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, cast

import pytest

from gateway.schemas.tools import (
    OtariSearchTrace,
    OtariSearchTraceCitation,
    OtariSearchTracePage,
    OtariSearchTraceResult,
    OtariSearchTraceSearch,
)
from gateway.services.tools import page_reads, search_trace
from gateway.services.tools._search_trace import WrittenLink, links_in
from gateway.services.tools._web_display import hit_title
from gateway.services.tools._web_fetch._backend import PageRead

_READ_AT = datetime(2026, 12, 21, 9, 30, tzinfo=UTC)
_DOCS = {"url": "https://docs.python.org/3/whatsnew/", "title": "What's New", "published_date": "2026-10-07"}
_BLOG = {"url": "https://blog.example/python", "title": "A blog", "published_date": None}


def _search(call_id: str = "otari_ws_1", sources: list[dict[str, Any]] | None = None, **fields: Any) -> dict[str, Any]:
    entry = {"id": call_id, "type": "web_search", "status": "completed", "query": "python release", **fields}
    if entry["status"] == "completed":
        entry["sources"] = [_DOCS, _BLOG] if sources is None else sources
    return entry


def _fetch(call_id: str = "otari_wf_1", url: str = "https://example.com/notes", **fields: Any) -> dict[str, Any]:
    return {"id": call_id, "type": "web_fetch", "status": "completed", "url": url, **fields}


def _failed(tag: str) -> dict[str, Any]:
    return {"status": "failed", "error": {"provider": None, "status": None, "tag": tag, "retryable": False}}


def _read(title: str = "Notes", *addresses: str, truncated: bool = False, text_chars: int = 1200) -> PageRead:
    """What the backend kept of a read page: the address asked for and, after a redirect, the one served."""
    return PageRead(
        title=title,
        retrieved_at=_READ_AT,
        truncated=truncated,
        text_chars=text_chars,
        addresses=addresses or ("https://example.com/notes",),
    )


def _written(answer: str, *returned: str) -> list[str]:
    """The text of the answer at each citation's position, for a search that returned these URLs."""
    sources = [{"url": url, "title": "A page", "published_date": None} for url in returned]
    spans = [citation["marker_span"] for citation in _citations(answer, _search(sources=sources))]
    return [answer[span["start_index"] : span["end_index"]] for span in spans]


def _citations(answer: str, *entries: dict[str, Any], reads: dict[str, PageRead] | None = None) -> list[dict[str, Any]]:
    citations: list[dict[str, Any]] = search_trace(entries or [_search()], reads or {}, answer)["citations"]
    return citations


def test_a_search_and_a_fetch_are_reported_with_every_field() -> None:
    trace = search_trace([_search(), _fetch()], {"otari_wf_1": _read(truncated=True)}, "No links here.")

    assert trace == {
        "searches": [
            {
                "id": "otari_ws_1",
                "run_by": "otari",
                "called_from": "model",
                "status": "completed",
                "error_code": None,
                "queries": ["python release"],
                "results": [
                    {
                        "position": 1,
                        "url": "https://docs.python.org/3/whatsnew/",
                        "title": "What's New",
                        "published_date": "2026-10-07",
                        "published_date_text": None,
                        "cited": False,
                    },
                    {
                        "position": 2,
                        "url": "https://blog.example/python",
                        "title": "A blog",
                        "published_date": None,
                        "published_date_text": None,
                        "cited": False,
                    },
                ],
            }
        ],
        "pages": [
            {
                "id": "otari_wf_1",
                "run_by": "otari",
                "called_from": "model",
                "status": "completed",
                "error_code": None,
                "url": "https://example.com/notes",
                "title": "Notes",
                "retrieved_at": "2026-12-21T09:30:00+00:00",
                "truncated": True,
                "text_chars": 1200,
            }
        ],
        "citations": [],
    }


def test_every_field_of_the_schema_is_in_the_trace_even_when_null() -> None:
    answer = "See [the notes](https://example.com/notes)."
    trace = search_trace([_search(), _fetch()], {"otari_wf_1": _read()}, answer)

    assert set(trace) == set(OtariSearchTrace.model_fields)
    assert set(trace["searches"][0]) == set(OtariSearchTraceSearch.model_fields)
    assert set(trace["searches"][0]["results"][0]) == set(OtariSearchTraceResult.model_fields)
    assert set(trace["pages"][0]) == set(OtariSearchTracePage.model_fields)
    assert set(trace["citations"][0]) == set(OtariSearchTraceCitation.model_fields)
    assert OtariSearchTrace.model_validate(trace).model_dump(mode="json") == trace


def test_a_markdown_link_to_a_result_is_a_citation_where_the_whole_link_stands() -> None:
    link = "[What's New](https://docs.python.org/3/whatsnew/)"
    answer = f"Python 3.15 is out ({link})."
    trace = search_trace([_search()], {}, answer)

    [citation] = trace["citations"]
    assert citation == {
        "url": "https://docs.python.org/3/whatsnew/",
        "title": "What's New",
        "claim_span": None,
        "marker_span": {"start_index": answer.index(link), "end_index": answer.index(link) + len(link)},
        "quote": None,
        "result": {"search_index": 0, "position": 1},
        "page_index": None,
    }
    assert [result["cited"] for result in trace["searches"][0]["results"]] == [True, False]


@pytest.mark.parametrize("ending", [".", ",", ";", ":", "!", "?", "**", ")."])
def test_a_bare_url_is_cited_without_the_punctuation_after_it(ending: str) -> None:
    answer = f"Read https://blog.example/python{ending} It is short."

    [citation] = _citations(answer)

    span = citation["marker_span"]
    assert answer[span["start_index"] : span["end_index"]] == "https://blog.example/python"
    assert citation["result"] == {"search_index": 0, "position": 2}


@pytest.mark.parametrize(
    "written",
    [
        "http://docs.python.org/3/whatsnew/",
        "https://www.docs.python.org/3/whatsnew",
        "https://DOCS.python.org/3/whatsnew/",
        "https://docs.python.org:443/3/whatsnew/",
        "https://docs.python.org/3/whatsnew/#summary",
    ],
)
def test_a_link_cites_a_result_whatever_its_scheme_www_host_case_default_port_slash_or_fragment(written: str) -> None:
    [citation] = _citations(f"See {written} for more")

    assert citation["url"] == written
    assert citation["result"] == {"search_index": 0, "position": 1}


@pytest.mark.parametrize(
    ("returned", "written"),
    [
        ("https://ja.wikipedia.org/wiki/%E6%9D%B1%E4%BA%AC", "https://ja.wikipedia.org/wiki/東京"),
        ("https://ja.wikipedia.org/wiki/東京", "https://ja.wikipedia.org/wiki/%e6%9d%b1%e4%ba%ac"),
        ("https://xn--mnchen-3ya.de/a", "https://münchen.de/a"),
        ("https://münchen.de/a", "https://XN--MNCHEN-3YA.de/a"),
    ],
)
def test_a_non_ascii_address_is_the_same_page_as_its_encoded_form(returned: str, written: str) -> None:
    source = {"url": returned, "title": "A page", "published_date": None}

    [citation] = _citations(f"See {written}", _search(sources=[source]))

    assert citation["result"] == {"search_index": 0, "position": 1}


@pytest.mark.parametrize(
    ("returned", "written"),
    [
        ("https://docs.python.org/3/whatsnew/", "https://docs.python.org/3/library/"),
        ("https://docs.python.org/3/whatsnew/", "https://elsewhere.example/3/whatsnew/"),
        ("https://youtu.be/AbCdEf", "https://youtu.be/abcdef"),
        ("https://www.youtube.com/watch?v=AAA", "https://www.youtube.com/watch?v=ZZZ"),
        ("https://news.example/item", "https://news.example/item?id=2"),
        ("https://docs.python.org/3/", "https://docs.python.org:8443/3/"),
    ],
)
def test_a_link_to_another_page_is_not_a_citation_of_a_result(returned: str, written: str) -> None:
    source = {"url": returned, "title": "A page", "published_date": None}

    trace = search_trace([_search(sources=[source])], {}, f"See {written}")

    assert trace["citations"] == []
    assert trace["searches"][0]["results"][0]["cited"] is False


def test_a_link_with_no_query_string_cites_the_first_result_that_only_adds_one() -> None:
    dated = [
        {"url": f"https://www.python.org/downloads?pubDate={date}", "title": date, "published_date": None}
        for date in ("20250817", "20251007")
    ]

    trace = search_trace([_search(sources=dated)], {}, "See https://www.python.org/downloads/")

    assert trace["citations"][0]["result"] == {"search_index": 0, "position": 1}
    assert [result["cited"] for result in trace["searches"][0]["results"]] == [True, False]


def test_a_link_with_no_query_string_cites_the_result_that_has_none_before_one_that_adds_one() -> None:
    sources = [
        {"url": "https://www.python.org/downloads?pubDate=20250817", "title": "Dated", "published_date": None},
        {"url": "https://python.org/downloads", "title": "Plain", "published_date": None},
    ]

    [citation] = _citations("See https://www.python.org/downloads/", _search(sources=sources))

    assert (citation["result"], citation["title"]) == ({"search_index": 0, "position": 2}, "Plain")


def test_a_link_to_a_page_that_was_read_cites_that_page() -> None:
    answer = "The notes say so: https://example.com/notes"

    [citation] = _citations(answer, _search(), _fetch(), reads={"otari_wf_1": _read("Release notes")})

    assert citation["url"] == "https://example.com/notes"
    assert (citation["result"], citation["page_index"], citation["title"]) == (None, 0, "Release notes")


def test_a_page_read_by_its_query_string_is_not_cited_under_another_query_string() -> None:
    """The entry's URL has no query string, so the page answers to the address the backend kept."""
    entries = [_search(), _fetch(url="https://news.example/item")]
    reads = {"otari_wf_1": _read("Item 1", "https://news.example/item?id=1")}
    answer = "See https://news.example/item?id=1#top, not https://news.example/item?id=2. In short: https://news.example/item"

    cited = [(citation["url"], citation["page_index"]) for citation in _citations(answer, *entries, reads=reads)]

    assert cited == [("https://news.example/item?id=1#top", 0), ("https://news.example/item", 0)]


@pytest.mark.parametrize("written", ["https://example.com/latest", "https://example.com/v2/notes"])
def test_a_redirected_page_is_cited_by_the_address_asked_for_or_the_one_it_was_served_from(written: str) -> None:
    entries = [_search(), _fetch(url="https://example.com/latest")]
    reads = {"otari_wf_1": _read("Notes", "https://example.com/latest", "https://example.com/v2/notes")}

    [citation] = _citations(f"Per {written}", *entries, reads=reads)

    assert (citation["result"], citation["page_index"]) == (None, 0)


def test_a_read_page_the_backend_kept_nothing_of_is_cited_by_its_entrys_url() -> None:
    [citation] = _citations("Per https://example.com/notes", _fetch())

    assert (citation["page_index"], citation["title"]) == (0, None)


def test_a_link_to_a_result_that_was_also_read_points_to_both() -> None:
    entries = [_search(), _fetch(url="https://blog.example/python")]
    reads = {"otari_wf_1": _read("Notes", "https://blog.example/python")}

    [citation] = _citations("From https://blog.example/python", *entries, reads=reads)

    assert citation["result"] == {"search_index": 0, "position": 2}
    assert citation["page_index"] == 0
    assert citation["title"] == "A blog"


def test_a_cited_result_without_a_title_takes_the_title_of_the_page_that_was_read() -> None:
    untitled = {"url": "https://blog.example/python", "title": "", "published_date": None}
    entries = [_search(sources=[untitled]), _fetch(url="https://blog.example/python")]

    reads = {"otari_wf_1": _read("The blog", "https://blog.example/python")}

    [citation] = _citations("From https://blog.example/python", *entries, reads=reads)

    assert citation["title"] == "The blog"


def test_a_link_to_a_page_whose_fetch_failed_is_not_a_citation() -> None:
    failed = _fetch(**_failed("timeout"))

    trace = search_trace([failed], {}, "It may be at https://example.com/notes")

    assert trace["citations"] == []
    assert trace["pages"][0] == {
        "id": "otari_wf_1",
        "run_by": "otari",
        "called_from": "model",
        "status": "failed",
        "error_code": "timeout",
        "url": "https://example.com/notes",
        "title": None,
        "retrieved_at": None,
        "truncated": None,
        "text_chars": None,
    }


def test_a_cited_result_whose_fetch_failed_points_to_no_page() -> None:
    entries = [_search(), _fetch(url="https://blog.example/python", **_failed("redirect"))]

    [citation] = _citations("From https://blog.example/python", *entries)

    assert (citation["result"], citation["page_index"]) == ({"search_index": 0, "position": 2}, None)


def test_a_page_asked_for_twice_is_cited_where_it_was_read() -> None:
    entries = [_fetch("otari_wf_1", **_failed("timeout")), _fetch("otari_wf_2")]

    [citation] = _citations("Per https://example.com/notes", *entries, reads={"otari_wf_2": _read()})

    assert citation["page_index"] == 1


def test_the_first_result_with_a_url_is_the_one_cited() -> None:
    entries = [_search("otari_ws_1", sources=[_BLOG]), _search("otari_ws_2", sources=[_DOCS, _BLOG])]

    trace = search_trace(entries, {}, "From https://blog.example/python")

    assert trace["citations"][0]["result"] == {"search_index": 0, "position": 1}
    assert trace["searches"][0]["results"][0]["cited"] is True
    assert [result["cited"] for result in trace["searches"][1]["results"]] == [False, False]


def test_each_link_is_its_own_citation_in_the_order_written() -> None:
    answer = "First https://blog.example/python, then [docs](https://docs.python.org/3/whatsnew/), then the blog again: https://blog.example/python"

    cited = [citation["result"]["position"] for citation in _citations(answer)]

    assert cited == [2, 1, 2]


def test_positions_count_unicode_characters() -> None:
    link = "[ドキュメント](https://docs.python.org/3/whatsnew/)"
    answer = f"🐍 Python 3.15 が出ました。{link}。"

    [citation] = _citations(answer)

    span = citation["marker_span"]
    assert answer[span["start_index"] : span["end_index"]] == link
    assert span["start_index"] == len("🐍 Python 3.15 が出ました。")


@pytest.mark.parametrize(
    "text",
    [
        "出典（https://blog.example/python）。",
        "「https://blog.example/python」を参照",
        "<https://blog.example/python>",
        '"https://blog.example/python"',
        "'https://blog.example/python'",
        "(https://blog.example/python)",
        "`https://blog.example/python` is it",
        "“https://blog.example/python”",
        "‘https://blog.example/python’",
        "«https://blog.example/python»",
        "{https://blog.example/python}",
        "_https://blog.example/python_",
        "~~https://blog.example/python~~",
        "| https://blog.example/python| next |",
        "https://blog.example/python… and more",
        "出典：https://blog.example/python：参照",
        "Have you seen https://blog.example/python?",
        "詳細はhttps://blog.example/pythonをご覧ください。",
        "详情请见https://blog.example/python了解更多。",
        "https://blog.example/python.をご覧",
    ],
)
def test_a_bare_url_ends_where_what_holds_it_closes_or_the_text_after_it_begins(text: str) -> None:
    assert _written(text, "https://blog.example/python") == ["https://blog.example/python"]


@pytest.mark.parametrize(
    ("text", "written"),
    [
        ("https://en.wikipedia.org/wiki/Python_(language) is it", "https://en.wikipedia.org/wiki/Python_(language)"),
        ("See https://en.wikipedia.org/wiki/Moore's_law.", "https://en.wikipedia.org/wiki/Moore's_law"),
        ("See https://en.wikipedia.org/wiki/Apple_Inc. for more", "https://en.wikipedia.org/wiki/Apple_Inc."),
        ("See https://en.wikipedia.org/wiki/Yahoo! for more", "https://en.wikipedia.org/wiki/Yahoo!"),
        ("See https://api.example/pages?titles=A|B.", "https://api.example/pages?titles=A|B"),
        ("https://ja.wikipedia.org/wiki/東京 を参照", "https://ja.wikipedia.org/wiki/東京"),
    ],
)
def test_a_bare_url_keeps_the_parentheses_quotes_and_punctuation_of_its_own_address(text: str, written: str) -> None:
    assert _written(text, written) == [written]


def test_a_bare_url_is_the_longest_address_a_search_returned() -> None:
    with_dot, without = "https://en.wikipedia.org/wiki/Apple_Inc.", "https://en.wikipedia.org/wiki/Apple_Inc"

    assert _written(f"See {with_dot} for more", without, with_dot) == [with_dot]
    assert _written(f"See {with_dot} for more", without) == [without]


def test_an_apostrophe_in_a_markdown_links_address_is_the_same_page_as_its_encoded_form() -> None:
    link = "[Moore's law](https://en.wikipedia.org/wiki/Moore's_law)"

    assert _written(f"See {link}.", "https://en.wikipedia.org/wiki/Moore%27s_law") == [link]


def test_a_markdown_link_keeps_the_parentheses_of_its_own_address() -> None:
    link = "[a](https://en.wikipedia.org/wiki/Python_(language))"

    assert _written(link, "https://en.wikipedia.org/wiki/Python_(language)") == [link]


def test_a_markdown_link_starts_at_the_bracket_that_opens_its_label() -> None:
    text = "[see [the blog](https://blog.example/python)] and [[1]](https://blog.example/python)"

    assert _written(text, "https://blog.example/python") == [
        "[the blog](https://blog.example/python)",
        "https://blog.example/python",
    ]


def test_a_markdown_link_is_read_once_not_again_as_a_bare_url() -> None:
    assert links_in("[https://blog.example/python](https://blog.example/python)") == [
        WrittenLink(start=0, end=58, readings=("https://blog.example/python",))
    ]


def test_a_bare_url_is_read_as_written_then_without_what_follows_it() -> None:
    [link] = links_in("詳細はhttps://blog.example/python.をご覧ください")

    assert link == WrittenLink(
        start=3,
        end=None,
        readings=(
            "https://blog.example/python.をご覧ください",
            "https://blog.example/python.",
            "https://blog.example/python",
        ),
    )


def test_every_link_of_a_long_answer_is_read_once() -> None:
    answer = " ".join(
        f"[{number}](https://blog.example/python) https://docs.python.org/3/whatsnew/" for number in range(3000)
    )

    cited = [citation["result"]["position"] for citation in _citations(answer)]

    assert cited == [2, 1] * 3000


def test_a_failed_search_has_its_error_code_and_no_results() -> None:
    trace = search_trace([_search(**_failed("timeout"))], {}, "Nothing found at https://blog.example/python")

    assert trace["searches"] == [
        {
            "id": "otari_ws_1",
            "run_by": "otari",
            "called_from": "model",
            "status": "failed",
            "error_code": "timeout",
            "queries": ["python release"],
            "results": [],
        }
    ]
    assert trace["citations"] == []


def test_a_search_refused_with_no_query_has_no_queries() -> None:
    [search] = search_trace([_search(query="", **_failed("empty_query"))], {}, "")["searches"]

    assert (search["queries"], search["error_code"]) == ([], "empty_query")


def test_a_search_that_found_nothing_has_an_empty_list_of_results() -> None:
    [search] = search_trace([_search(sources=[])], {}, "")["searches"]

    assert (search["status"], search["results"]) == ("completed", [])


@pytest.mark.parametrize(
    ("given", "published_date", "published_date_text"),
    [
        ("2026-10-07", "2026-10-07", None),
        ("2026-10-07T12:30:00+00:00", "2026-10-07T12:30:00+00:00", None),
        ("2026-10-07T12:30:00Z", "2026-10-07T12:30:00Z", None),
        ("9 days ago", None, "9 days ago"),
        (None, None, None),
        ("", None, None),
    ],
)
def test_a_date_that_is_not_absolute_stays_in_the_providers_words(
    given: str | None, published_date: str | None, published_date_text: str | None
) -> None:
    source: dict[str, Any] = {"url": "https://blog.example/python", "title": "A blog", "published_date": given}

    [result] = search_trace([_search(sources=[source])], {}, "")["searches"][0]["results"]

    assert (result["published_date"], result["published_date_text"]) == (published_date, published_date_text)


@pytest.mark.parametrize("url", ["https://blog.example/python", "https://blog.example/" + "p" * 600])
def test_a_result_shown_under_its_url_has_no_title(url: str) -> None:
    """An entry shows a result that came with no title under its URL, cut when it is long."""
    shown = hit_title("", url)
    entries = [_search(sources=[{"url": url, "title": shown, "published_date": None}]), _fetch(url=url)]

    trace = search_trace(entries, {"otari_wf_1": _read("The blog", url)}, f"From {url}")

    assert trace["searches"][0]["results"][0]["title"] is None
    assert [citation["title"] for citation in trace["citations"]] == ["The blog"]


def test_a_source_without_a_url_takes_no_position() -> None:
    sources: list[dict[str, Any]] = [{"url": "", "title": "No address"}, _BLOG]

    [search] = search_trace([_search(sources=sources)], {}, "")["searches"]

    assert [(result["position"], result["url"]) for result in search["results"]] == [(1, "https://blog.example/python")]


def test_a_fetch_of_an_address_that_cannot_be_shown_has_no_url() -> None:
    [page] = search_trace([_fetch(url="", **_failed("url_invalid"))], {}, "")["pages"]

    assert (page["url"], page["error_code"]) == (None, "url_invalid")


def test_a_read_page_without_a_title_has_none_and_a_long_one_is_cut() -> None:
    entries = [_fetch("otari_wf_1"), _fetch("otari_wf_2")]
    reads = {"otari_wf_1": _read(""), "otari_wf_2": _read("t" * 5000)}

    untitled, long_titled = search_trace(entries, reads, "")["pages"]

    assert untitled["title"] is None
    assert len(long_titled["title"].encode()) <= 512


def test_calls_that_have_not_ended_and_other_tools_calls_are_left_out() -> None:
    entries = [
        {"id": "otari_ws_1", "type": "web_search", "status": "in_progress", "query": "python release"},
        {"id": "otari_mcp_1", "type": "mcp", "status": "completed", "server": "docs", "name": "web_search"},
        {"id": "otari_ce_1", "type": "code_execution", "status": "completed", "code": "print(1)"},
    ]

    assert search_trace(entries, {}, "https://blog.example/python") == {"searches": [], "pages": [], "citations": []}


@pytest.mark.parametrize(
    ("returned", "written"),
    [
        ("https://example.com/a%2Fb", "https://example.com/a/b"),
        ("https://example.com/a/b", "https://example.com/a%2fb"),
        ("https://example.com/100%25", "https://example.com/100%"),
        ("https://example.com/a%252Fb", "https://example.com/a%2Fb"),
        ("https://example.com/caf%E9", "https://example.com/caf%E8"),
        ("https://[2001:db8::1]:8080/a", "https://[2001:db8::1:8080]/a"),
        ("https://[2001:db8::1]/a", "https://[2001:db8::2]/a"),
    ],
)
def test_a_link_to_another_address_with_the_same_decoded_spelling_is_not_a_citation(
    returned: str, written: str
) -> None:
    assert _written(f"See {written} and [it]({written}).", returned) == []


@pytest.mark.parametrize(
    ("returned", "written"),
    [
        ("https://example.com/a%2Fb", "https://example.com/a%2fb/"),
        ("https://example.com/100%25", "http://example.com/100%25"),
        ("https://en.wikipedia.org/wiki/Python_(language)", "https://en.wikipedia.org/wiki/Python_%28language%29"),
        ("https://example.com/%7Euser", "https://example.com/~user"),
        ("https://example.com/caf%E9", "https://www.example.com/caf%e9"),
        ("https://[2001:db8::1]:8080/a", "http://[2001:DB8::1]:8080/a/"),
        ("https://[2001:db8::1]/a", "https://[2001:db8::1]:443/a"),
        ("https://[2001:db8::1]/a", "https://[2001:0db8:0:0:0:0:0:1]/a"),
        ("https://[2001:0DB8:0000::0001]:8080/a", "https://[2001:db8::1]:8080/a"),
        ("https://[::ffff:192.0.2.1]/a", "https://[::ffff:c000:201]/a"),
        ("http://[::1]", "http://[::1]/"),
        ("http://[::1]/", "http://[::1]"),
    ],
)
def test_a_link_cites_the_same_address_in_another_spelling(returned: str, written: str) -> None:
    link = f"[it]({written})"

    assert _written(f"See {written} and {link}.", returned) == [written, link]


def test_an_address_with_no_host_is_no_page() -> None:
    assert _written("See https://. and https://?", "https:///", "https://?x=1") == []


@pytest.mark.parametrize(
    "answer",
    [
        "http://[::1",
        "https://",
        "[x](https://[bad)",
        "https://blog.example/%zz",
        "https://[::1]",
        "https://[not:an:address]/a",
        "https://blog.example/\ud800 https://blog.example/%ED%A0%80",
    ],
)
def test_an_address_that_is_not_a_url_is_read_without_failing(answer: str) -> None:
    assert _citations(answer) == []


class _Pool:
    """A tool backend, with or without the page facts a fetch backend keeps."""

    def __init__(self, reads: object = None) -> None:
        if reads is not None:
            self.reads = reads


def test_the_page_facts_of_a_request_are_those_its_fetch_backend_kept() -> None:
    kept = {"otari_wf_1": _read()}

    assert page_reads(cast(Any, _Pool(kept))) is kept


@pytest.mark.parametrize("reads", [None, ["not", "a", "mapping"]])
def test_a_backend_that_keeps_no_page_facts_has_none(reads: object) -> None:
    assert page_reads(cast(Any, _Pool(reads))) == {}
