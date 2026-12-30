"""Unit tests for `gateway.services.file_extractors`.

Office documents are built here as the zips of XML they are, holding only the
parts the extractor reads, so each test states the markup it covers.
"""

from __future__ import annotations

import asyncio
import codecs
import ctypes
import io
import math
import zipfile
from types import SimpleNamespace
from typing import Any, cast
from xml.etree import ElementTree

import pytest

from gateway.services import file_extractors

_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
_A = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'
_P = 'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
_S = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
_R = f'xmlns:r="{_REL}"'


def _zip(parts: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in parts.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def _rels(*relationships: tuple[str, str, str]) -> str:
    entries = "".join(
        f'<Relationship Id="{rid}" Type="{_REL}/{kind}" Target="{target}"/>' for rid, kind, target in relationships
    )
    return (
        f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{entries}</Relationships>'
    )


def _paragraph(text: str, style: str | None = None, *, numbered: bool = False) -> str:
    properties = (f'<w:pStyle w:val="{style}"/>' if style else "") + ("<w:numPr/>" if numbered else "")
    return f"<w:p><w:pPr>{properties}<w:tabs><w:tab/></w:tabs></w:pPr><w:r><w:t>{text}</w:t></w:r></w:p>"


def _docx(body: str) -> bytes:
    return _zip(
        {
            "_rels/.rels": _rels(("rId1", "officeDocument", "word/document.xml")),
            "word/document.xml": f"<w:document {_W}><w:body>{body}</w:body></w:document>",
        }
    )


def test_docx_keeps_headings_lists_and_tables() -> None:
    cell = "<w:tc><w:p><w:r><w:t>{}</w:t></w:r></w:p></w:tc>"
    body = (
        _paragraph("Report", "Heading1")
        + _paragraph("Revenue grew.")
        + _paragraph("First item", numbered=True)
        + "<w:tbl>"
        + "".join(f"<w:tr>{cell.format(a)}{cell.format(b)}</w:tr>" for a, b in (("Region", "Revenue"), ("EU", "1|0")))
        + "</w:tbl>"
        + "<w:p><w:r><w:t>Kept</w:t></w:r><w:del><w:r><w:delText>deleted</w:delText></w:r></w:del></w:p>"
    )

    result = file_extractors._extract_sync(_docx(body), ".docx")

    assert result.ok is True
    assert result.text == (
        "# Report\nRevenue grew.\n- First item\n| Region | Revenue |\n| --- | --- |\n| EU | 1\\|0 |\n\nKept"
    )


def test_docx_reads_one_alternate_content_branch() -> None:
    """A text box is written twice, as the choice and as its fallback; only one is read."""
    body = (
        '<w:p xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"><w:r><mc:AlternateContent>'
        "<mc:Choice><w:t>Boxed</w:t></mc:Choice><mc:Fallback><w:t>Boxed</w:t></mc:Fallback>"
        "</mc:AlternateContent></w:r></w:p>"
    )

    assert file_extractors._extract_sync(_docx(body), ".docx").text == "Boxed"


def test_docx_keeps_tabs_breaks_titles_and_a_cell_of_several_paragraphs() -> None:
    cell = "<w:tc><w:p><w:r><w:t>Line one</w:t></w:r></w:p><w:p><w:r><w:t>Line two</w:t></w:r></w:p></w:tc>"
    body = (
        "<w:p><w:r><w:t>Name</w:t><w:tab/><w:t>Value</w:t><w:br/><w:t>Next line</w:t></w:r></w:p>"
        + _paragraph("Plan", "Title")
        + _paragraph("Deep", "Heading9")
        + f"<w:tbl><w:tr>{cell}</w:tr></w:tbl>"
    )

    result = file_extractors._extract_sync(_docx(body), ".docx")

    assert result.text == "Name\tValue\nNext line\n# Plan\n###### Deep\n| Line one Line two |\n| --- |"


def test_docx_stops_reading_once_the_text_ceiling_is_reached(monkeypatch: pytest.MonkeyPatch) -> None:
    """Markup past the ceiling is never parsed, so a broken tail far beyond it does not fail the extraction."""
    monkeypatch.setattr(file_extractors, "_MAX_TEXT_BYTES", 30)
    data = _zip(
        {
            "_rels/.rels": _rels(("rId1", "officeDocument", "word/document.xml")),
            "word/document.xml": f"<w:document {_W}><w:body>{_paragraph('first paragraph') * 1000}<w:p>",
        }
    )

    result = file_extractors._extract_sync(data, ".docx")

    assert result.ok is True
    assert result.detail == "truncated"
    assert result.text == "first paragraph\nfirst paragrap"


def test_pptx_follows_the_presentation_order_not_the_file_names() -> None:
    def slide(text: str) -> str:
        return (
            f"<p:sld {_P} {_A}><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>{text}</a:t></a:r></a:p>"
            "</p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
        )

    data = _zip(
        {
            "_rels/.rels": _rels(("rId1", "officeDocument", "ppt/presentation.xml")),
            "ppt/presentation.xml": (
                f'<p:presentation {_P} {_R}><p:sldIdLst><p:sldId id="256" r:id="rId3"/>'
                '<p:sldId id="257" r:id="rId2"/></p:sldIdLst></p:presentation>'
            ),
            "ppt/_rels/presentation.xml.rels": _rels(
                ("rId2", "slide", "slides/slide1.xml"), ("rId3", "slide", "slides/slide2.xml")
            ),
            "ppt/slides/slide1.xml": slide("Shown second"),
            "ppt/slides/slide2.xml": slide("Shown first"),
        }
    )

    result = file_extractors._extract_sync(data, ".pptx")

    assert result.text == "## Slide 1\nShown first\n\n## Slide 2\nShown second"


def _xlsx(sheet_data: str, *, date1904: bool = False) -> bytes:
    return _zip(
        {
            "_rels/.rels": _rels(("rId1", "officeDocument", "xl/workbook.xml")),
            "xl/workbook.xml": (
                f'<workbook {_S} {_R}><workbookPr date1904="{int(date1904)}"/>'
                '<sheets><sheet name="Sales" sheetId="1" r:id="rId1"/></sheets></workbook>'
            ),
            "xl/_rels/workbook.xml.rels": _rels(
                ("rId1", "worksheet", "worksheets/sheet1.xml"),
                ("rId2", "sharedStrings", "sharedStrings.xml"),
                ("rId3", "styles", "styles.xml"),
            ),
            "xl/sharedStrings.xml": (
                f"<sst {_S}><si><t>Region</t></si><si><r><t>Ro</t></r><r><t>w</t></r><rPh><t>ro</t></rPh></si></sst>"
            ),
            # Style 1 is a built-in date format, 2 a custom one, 3 a custom
            # number whose quoted literal holds a "d".
            "xl/styles.xml": (
                f'<styleSheet {_S}><numFmts><numFmt numFmtId="164" formatCode="dd/mm/yyyy hh:mm"/>'
                '<numFmt numFmtId="165" formatCode="0.0&quot; days&quot;"/></numFmts>'
                '<cellXfs><xf numFmtId="0"/><xf numFmtId="14"/><xf numFmtId="164"/><xf numFmtId="165"/></cellXfs>'
                "</styleSheet>"
            ),
            "xl/worksheets/sheet1.xml": f"<worksheet {_S}><sheetData>{sheet_data}</sheetData></worksheet>",
        }
    )


def test_xlsx_reads_every_cell_kind_as_a_table() -> None:
    sheet = (
        '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="inlineStr"><is><t>Inline</t></is></c></row>'
        '<row r="2"><c r="A2" t="s"><v>1</v></c><c r="B2" t="b"><v>1</v></c><c r="D2"><v>2.5</v></c></row>'
        '<row r="3"><c r="A3" s="1"><v>46321</v></c><c r="B3" s="2"><v>46321.5</v></c>'
        '<c r="C3" s="3"><v>4</v></c></row>'
    )

    result = file_extractors._extract_sync(_xlsx(sheet), ".xlsx")

    assert result.text == (
        "## Sales\n"
        "| Region | Inline |  |  |\n"
        "| --- | --- | --- | --- |\n"
        "| Row | TRUE |  | 2.5 |\n"
        "| 2026-10-26 | 2026-10-26 12:00:00 | 4 |  |"
    )


@pytest.mark.parametrize(
    ("code", "is_date"),
    [
        ("yyyy-mm-dd", True),
        ("[$-409]d-mmm-yy;@", True),
        ("[h]:mm:ss", True),
        ('"day "0', False),
        ("[Red]0.00", False),
        ("0\\d", False),
        ("_d0*s", False),
        ('"a"d"b"', True),
        ('#,##0 "days"', False),
        ("General", False),
        # Opened and never closed.
        ('0"days', False),
        ("0[Red", False),
    ],
)
def test_a_number_format_shows_a_date_by_what_is_not_literal(code: str, is_date: bool) -> None:
    assert file_extractors._is_date_format(code) is is_date


def test_a_number_format_longer_than_any_real_one_is_not_read_as_a_date() -> None:
    assert file_extractors._is_date_format("d" * file_extractors._MAX_NUMBER_FORMAT_CHARS) is True
    assert file_extractors._is_date_format("d" * (file_extractors._MAX_NUMBER_FORMAT_CHARS + 1)) is False


def test_xlsx_reads_each_number_format_once(monkeypatch: pytest.MonkeyPatch) -> None:
    read: list[str] = []

    def is_date_format(code: str) -> bool:
        read.append(code)
        return code == "dd"

    monkeypatch.setattr(file_extractors, "_is_date_format", is_date_format)
    styles = (
        f'<styleSheet {_S}><numFmts><numFmt numFmtId="164" formatCode="dd"/><numFmt numFmtId="165" formatCode="0"/>'
        f"</numFmts><cellXfs>{'<xf numFmtId="164"/><xf numFmtId="165"/>' * 50}</cellXfs></styleSheet>"
    )

    dates = file_extractors._date_styles(file_extractors._Archive(_zip({"styles.xml": styles})), "styles.xml")

    assert dates == frozenset(range(0, 100, 2))
    assert sorted(read) == ["0", "dd"]


def test_xlsx_dates_follow_the_1904_system() -> None:
    sheet = '<row r="1"><c r="A1" s="1"><v>0</v></c></row>'

    result = file_extractors._extract_sync(_xlsx(sheet, date1904=True), ".xlsx")

    assert result.text == "## Sales\n| 1904-01-01 |\n| --- |"


def test_xlsx_shows_a_time_of_day_and_keeps_a_date_cell_that_is_not_a_number() -> None:
    sheet = '<row r="1"><c r="A1" s="1"><v>0.75</v></c><c r="B1" s="1"><v>soon</v></c></row>'

    result = file_extractors._extract_sync(_xlsx(sheet), ".xlsx")

    assert result.text == "## Sales\n| 18:00:00 | soon |\n| --- | --- |"


def test_xlsx_places_a_cell_without_a_reference_after_the_one_before_it() -> None:
    sheet = '<row><c><v>1</v></c><c r="C1"><v>3</v></c><c><v>4</v></c></row>'

    assert (
        file_extractors._extract_sync(_xlsx(sheet), ".xlsx").text
        == "## Sales\n| 1 |  | 3 | 4 |\n| --- | --- | --- | --- |"
    )


def test_xlsx_parses_no_sheet_past_the_text_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_extractors, "_MAX_TEXT_BYTES", 2000)
    # One wide row pads every other row's rendering, so the table outgrows the
    # ceiling while the rows held to build it stay within it.
    rows = '<row><c r="A1"><v>1</v></c><c r="AX1"><v>2</v></c></row>' + "".join(
        f'<row><c r="A{n}"><v>{n}</v></c></row>' for n in range(2, 41)
    )
    data = _zip(
        {
            "xl/workbook.xml": (
                f'<workbook {_S} {_R}><sheets><sheet name="One" sheetId="1" r:id="rId1"/>'
                '<sheet name="Two" sheetId="2" r:id="rId2"/></sheets></workbook>'
            ),
            "xl/_rels/workbook.xml.rels": _rels(
                ("rId1", "worksheet", "worksheets/sheet1.xml"), ("rId2", "worksheet", "worksheets/sheet2.xml")
            ),
            "xl/worksheets/sheet1.xml": f"<worksheet {_S}><sheetData>{rows}</sheetData></worksheet>",
            "xl/worksheets/sheet2.xml": "<worksheet",
        }
    )

    result = file_extractors._extract_sync(data, ".xlsx")

    assert result.detail == "truncated"
    assert result.text.startswith("## One\n| 1 |")
    assert "## Two" not in result.text


def test_xlsx_ignores_a_column_past_the_last_one() -> None:
    sheet = '<row r="1"><c r="A1"><v>1</v></c><c r="ZZZ1"><v>2</v></c></row>'

    assert file_extractors._extract_sync(_xlsx(sheet), ".xlsx").text == "## Sales\n| 1 |\n| --- |"


def test_xlsx_keeps_no_empty_rows() -> None:
    """An empty row adds no text, so keeping it would cost memory no ceiling counts."""
    archive = file_extractors._Archive(_xlsx("<row/>" * 1000 + '<row r="1001"><c r="A1001"><v>1</v></c></row>'))
    book = file_extractors._Workbook(shared=[], date_styles=frozenset(), date1904=False)

    assert file_extractors._sheet_rows(archive, "xl/worksheets/sheet1.xml", book) == [["1"]]


def test_xlsx_rows_count_their_memory_against_the_text_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_extractors, "_MAX_TEXT_BYTES", 10 * file_extractors._HELD_OBJECT_BYTES)
    archive = file_extractors._Archive(_xlsx('<row><c r="A1"><v>1</v></c></row>' * 100))
    book = file_extractors._Workbook(shared=[], date_styles=frozenset(), date1904=False)

    assert len(file_extractors._sheet_rows(archive, "xl/worksheets/sheet1.xml", book)) <= 10


def test_xlsx_does_not_keep_the_row_that_passes_the_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_extractors, "_MAX_TEXT_BYTES", 1000)
    sheet = '<row><c r="A1"><v>1</v></c></row><row><c r="A2" t="inlineStr"><is><t>' + "x" * 5000 + "</t></is></c></row>"
    archive = file_extractors._Archive(_xlsx(sheet))
    book = file_extractors._Workbook(shared=[], date_styles=frozenset(), date1904=False)

    assert file_extractors._sheet_rows(archive, "xl/worksheets/sheet1.xml", book) == [["1"]]


def test_a_shared_string_index_is_resolved_before_the_cell_is_cut() -> None:
    """Cutting the stored index ``10`` to ``1`` would read another string."""
    from xml.etree import ElementTree

    book = file_extractors._Workbook(shared=["", "wrong", *[""] * 8, "right"], date_styles=frozenset(), date1904=False)
    cell = ElementTree.fromstring('<c t="s"><v>10</v></c>')

    assert file_extractors._cell_value(cell, book, 1) == "r"


def test_xlsx_charges_every_slot_a_far_right_cell_pads(monkeypatch: pytest.MonkeyPatch) -> None:
    row_cost = file_extractors._HELD_OBJECT_BYTES + 16_384 * file_extractors._CELL_SLOT_BYTES + 1
    monkeypatch.setattr(file_extractors, "_MAX_TEXT_BYTES", 2 * row_cost)
    archive = file_extractors._Archive(_xlsx('<row><c r="XFD1"><v>1</v></c></row>' * 10))
    book = file_extractors._Workbook(shared=[], date_styles=frozenset(), date1904=False)

    rows = file_extractors._sheet_rows(archive, "xl/worksheets/sheet1.xml", book)

    assert len(rows) == 2
    assert len(rows[0]) == 16_384


def test_a_table_is_rendered_one_line_at_a_time() -> None:
    """One wide row pads every other one, so the lines are not all built before the sink stops."""
    lines = file_extractors._markdown_table([["a"], ["b"]])

    assert next(lines) == "| a |"


def test_run_text_stops_at_its_limit() -> None:
    from xml.etree import ElementTree

    element = ElementTree.fromstring("<si><t>abc</t><t>defgh</t><t>ijk</t></si>")

    assert file_extractors._inline_text(element, 5) == "abcde"
    assert file_extractors._inline_text(element, 0) == ""


def test_a_cell_is_cut_at_the_budget_rather_than_read_whole() -> None:
    from xml.etree import ElementTree

    book = file_extractors._Workbook(shared=[], date_styles=frozenset(), date1904=False)
    inline = ElementTree.fromstring('<c t="inlineStr"><is><t>' + "x" * 100 + "</t></is></c>")
    number = ElementTree.fromstring("<c><v>123456</v></c>")

    assert file_extractors._cell_value(inline, book, 10) == "x" * 10
    assert file_extractors._cell_value(number, book, 3) == ""
    assert file_extractors._cell_value(number, book, -5) == ""


@pytest.mark.parametrize(
    ("cell", "whole"),
    [
        ("<c><v>9876543210</v></c>", "9876543210"),
        ('<c t="n"><v>2.5</v></c>', "2.5"),
        ('<c s="1"><v>45000.5</v></c>', "2023-03-15 12:00:00"),
        ('<c t="b"><v>1</v></c>', "TRUE"),
    ],
    ids=["number", "typed-number", "date", "boolean"],
)
def test_a_number_date_or_boolean_is_read_whole_or_not_at_all(cell: str, whole: str) -> None:
    book = file_extractors._Workbook(shared=[], date_styles=frozenset({1}), date1904=False)
    element = ElementTree.fromstring(cell)

    assert file_extractors._cell_value(element, book, len(whole)) == whole
    assert file_extractors._cell_value(element, book, len(whole) - 1) == ""
    assert _cut_noted(lambda: file_extractors._cell_value(element, book, len(whole) - 1)) == "text"


def test_a_formula_string_is_cut_like_any_text() -> None:
    book = file_extractors._Workbook(shared=[], date_styles=frozenset(), date1904=False)

    assert file_extractors._cell_value(ElementTree.fromstring('<c t="str"><v>words</v></c>'), book, 3) == "wor"


def test_xlsx_a_number_the_workbook_budget_cannot_hold_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cell placed before one already filled pads nothing, so only its value is charged."""
    budget = file_extractors._HELD_OBJECT_BYTES + 2 * file_extractors._CELL_SLOT_BYTES + len("1") + 2
    monkeypatch.setattr(file_extractors, "_MAX_TEXT_BYTES", budget)
    archive = file_extractors._Archive(_xlsx('<row><c r="B1"><v>1</v></c><c r="A1"><v>9876543210</v></c></row>'))
    book = file_extractors._Workbook(shared=[], date_styles=frozenset(), date1904=False)
    rows: list[list[str]] = []

    cut = _cut_noted(lambda: rows.extend(file_extractors._sheet_rows(archive, "xl/worksheets/sheet1.xml", book)))

    assert (rows, cut) == ([["", "1"]], "workbook")


def test_the_shared_string_table_stops_at_the_text_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_extractors, "_MAX_TEXT_BYTES", 3 * (file_extractors._HELD_OBJECT_BYTES + 1))
    data = _zip({"sst.xml": f"<sst {_S}>" + "<si><t>a</t></si>" * 100 + "</sst>"})

    assert file_extractors._shared_strings(file_extractors._Archive(data), "sst.xml") == ["a", "a", "a"]


def test_an_office_file_inflating_past_its_budget_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_extractors, "_MAX_ARCHIVE_XML_BYTES", 4096)
    # Kilobytes of markup that compress to almost nothing and hold no text.
    data = _docx("<w:p/>" * 10_000)

    result = file_extractors._extract_sync(data, ".docx")

    assert result.ok is False
    assert result.detail == "document inflates past the extraction limit"


_DTD_REFUSED = "document declares a DTD, which an Office file may not"
_DOCX_PART = f"<w:document {_W}><w:body>{_paragraph('TEXT')}</w:body></w:document>"


@pytest.mark.parametrize(
    ("extension", "member"),
    [
        (".docx", "_rels/.rels"),
        (".docx", "word/document.xml"),
        (".pptx", "ppt/presentation.xml"),
        (".pptx", "ppt/slides/slide1.xml"),
        (".xlsx", "xl/workbook.xml"),
        (".xlsx", "xl/sharedStrings.xml"),
        (".xlsx", "xl/styles.xml"),
        (".xlsx", "xl/worksheets/sheet1.xml"),
    ],
)
def test_an_office_part_declaring_an_entity_is_refused(extension: str, member: str) -> None:
    """The same file is read without the declaration, so the declaration is what refuses it."""
    files = {
        ".docx": {
            "_rels/.rels": _rels(("rId1", "officeDocument", "word/document.xml")),
            "word/document.xml": _DOCX_PART,
        },
        ".pptx": {
            "ppt/presentation.xml": (
                f'<p:presentation {_P} {_R}><p:sldIdLst><p:sldId id="256" r:id="rId1"/></p:sldIdLst></p:presentation>'
            ),
            "ppt/_rels/presentation.xml.rels": _rels(("rId1", "slide", "slides/slide1.xml")),
            "ppt/slides/slide1.xml": f"<p:sld {_P} {_A}><a:p><a:r><a:t>TEXT</a:t></a:r></a:p></p:sld>",
        },
        ".xlsx": {
            "xl/workbook.xml": (
                f'<workbook {_S} {_R}><sheets><sheet name="One" sheetId="1" r:id="rId1"/></sheets></workbook>'
            ),
            "xl/_rels/workbook.xml.rels": _rels(
                ("rId1", "worksheet", "worksheets/sheet1.xml"),
                ("rId2", "sharedStrings", "sharedStrings.xml"),
                ("rId3", "styles", "styles.xml"),
            ),
            "xl/sharedStrings.xml": f"<sst {_S}><si><t>TEXT</t></si></sst>",
            "xl/styles.xml": f"<styleSheet {_S}/>",
            "xl/worksheets/sheet1.xml": (
                f'<worksheet {_S}><sheetData><row><c t="s"><v>0</v></c><c t="inlineStr"><is><t>TEXT</t></is></c></row>'
                "</sheetData></worksheet>"
            ),
        },
    }
    parts = files[extension]
    declared = '<!DOCTYPE x [<!ENTITY e "entity text">]>' + parts[member].replace("TEXT", "&e;" * 100)

    plain = file_extractors._extract_sync(_zip(parts), extension)
    refused = file_extractors._extract_sync(_zip({**parts, member: declared}), extension)

    assert plain.ok is True
    assert "TEXT" in plain.text
    assert refused == file_extractors.ExtractionResult("", False, _DTD_REFUSED)


@pytest.mark.parametrize(
    "prolog",
    [
        "<!DOCTYPE x>",
        '<!DOCTYPE x SYSTEM "file:///etc/hostname">',
        '<!DOCTYPE x [<!ENTITY e SYSTEM "file:///etc/hostname">]>',
        "<!DOCTYPE x [<!ENTITY % p \"<!ENTITY e 'text'>\"> %p;]>",
        # Past the first chunk the parser is handed.
        "<!--" + "x" * 100_000 + "--><!DOCTYPE x>",
    ],
    ids=["bare", "external-subset", "external-entity", "parameter-entity", "after-a-long-comment"],
)
@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
def test_an_office_part_with_any_doctype_is_refused(prolog: str, encoding: str) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", (prolog + _DOCX_PART).encode(encoding))

    assert file_extractors._extract_sync(buffer.getvalue(), ".docx").detail == _DTD_REFUSED


def test_an_office_part_keeps_its_xml_declaration_and_predefined_entities() -> None:
    part = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<!-- made by hand -->' + _DOCX_PART.replace(
        "TEXT", "R&amp;D &lt;!DOCTYPE&gt; &#233;"
    )

    assert file_extractors._extract_sync(_zip({"word/document.xml": part}), ".docx").text == "R&D <!DOCTYPE> é"


@pytest.mark.parametrize("ceiling", [5, 1000], ids=["past-the-ceiling", "within-the-ceiling"])
@pytest.mark.parametrize(
    "rest",
    [f"<w:document {_W}><w:body>{_paragraph('first paragraph')}</broken>", "<<broken"],
    ids=["after-the-root", "before-the-root"],
)
def test_a_doctype_is_refused_when_broken_markup_shares_its_first_chunk(
    monkeypatch: pytest.MonkeyPatch, rest: str, ceiling: int
) -> None:
    monkeypatch.setattr(file_extractors, "_MAX_TEXT_BYTES", ceiling)

    result = file_extractors._extract_sync(_zip({"word/document.xml": "<!DOCTYPE x>" + rest}), ".docx")

    assert result == file_extractors.ExtractionResult("", False, _DTD_REFUSED)


def test_docx_reads_up_to_the_ceiling_when_broken_markup_shares_its_first_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The check for a DOCTYPE reads ahead of the parser, and must not report an error the parser never gets to."""
    monkeypatch.setattr(file_extractors, "_MAX_TEXT_BYTES", 5)
    part = f"<w:document {_W}><w:body>{_paragraph('first paragraph')}</broken>"

    result = file_extractors._extract_sync(_zip({"word/document.xml": part}), ".docx")

    assert (result.text, result.detail) == ("first", "truncated")


_TOO_LARGE = "document inflates past the extraction limit"


def test_one_paragraph_of_too_many_elements_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_extractors, "_MAX_HELD_ELEMENTS", 1000)

    result = file_extractors._extract_sync(_docx("<w:p>" + "<w:r/>" * 2000 + "</w:p>"), ".docx")

    assert result.detail == "document inflates past the extraction limit"


@pytest.mark.timeout(10)
def test_a_paragraph_parsed_in_several_chunks_is_counted_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_extractors, "_MAX_HELD_ELEMENTS", 200)
    monkeypatch.setattr(file_extractors, "_CHUNK_BYTES", 64)

    assert file_extractors._extract_sync(_docx("<w:p>" + "<w:r/>" * 300 + "</w:p>"), ".docx").detail == _TOO_LARGE
    assert file_extractors._extract_sync(_docx(_paragraph("x") * 300), ".docx").ok is True


def test_streaming_frees_each_paragraph_so_many_small_ones_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_extractors, "_MAX_HELD_ELEMENTS", 1000)

    result = file_extractors._extract_sync(_docx(_paragraph("x") * 2000), ".docx")

    assert result.ok is True
    assert result.text == "\n".join(["x"] * 2000)


def _document(body: str) -> list[Any]:
    """The elements a streamed read of a document with this body holds, one per block."""
    archive = file_extractors._Archive(_docx(body))
    return list(archive.iter_at_depth("word/document.xml", 2))


def test_a_namespace_name_is_not_repeated_in_each_element_and_attribute() -> None:
    uri = "urn:" + "n" * 500

    (block,) = _document(f'<w:p xmlns:x="{uri}" x:id="1"><x:r x:val="2"/></w:p>')

    held = [name for element in block.iter() for name in (element.tag, *element.attrib)]
    assert [file_extractors._local(name) for name in held] == ["p", "id", "r", "val"]
    assert sum(map(len, held)) < len(uri)


def test_only_the_attributes_and_text_a_reader_uses_are_held() -> None:
    (block,) = _document('<w:p w:rsidR="00A1" w:val="kept"><w:instrText>PAGE</w:instrText><w:t>shown</w:t></w:p>')

    assert [(file_extractors._local(e.tag), list(e.attrib.values()), e.text) for e in block.iter()] == [
        ("p", ["kept"], None),
        ("instrText", [], None),
        ("t", [], "shown"),
    ]


@pytest.mark.timeout(10)
def test_one_tag_of_too_many_attributes_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_extractors, "_MAX_TAG_ATTRIBUTES", 100)
    monkeypatch.setattr(file_extractors, "_CHUNK_BYTES", 64)

    def paragraph(count: int) -> bytes:
        return _docx("<w:p " + " ".join(f'a{n}=""' for n in range(count)) + "/>" + _paragraph("text"))

    assert file_extractors._extract_sync(paragraph(90), ".docx").text == "text"
    assert file_extractors._extract_sync(paragraph(1000), ".docx").detail == _TOO_LARGE


@pytest.mark.timeout(10)
@pytest.mark.parametrize("chunk", [64, 8192])
def test_the_attributes_of_one_tag_are_counted_across_reads(monkeypatch: pytest.MonkeyPatch, chunk: int) -> None:
    monkeypatch.setattr(file_extractors, "_MAX_TAG_ATTRIBUTES", 20)
    monkeypatch.setattr(file_extractors, "_CHUNK_BYTES", chunk)

    def paragraph(count: int) -> bytes:
        rest = " ".join(f'b{n}=""' for n in range(count - 11))
        first = " ".join(f'a{n}=""' for n in range(10))
        return _docx(f'<w:p {first} long="{"x" * 1000}" {rest}/>' + _paragraph("text"))

    assert file_extractors._extract_sync(paragraph(20), ".docx").text == "text"
    assert file_extractors._extract_sync(paragraph(21), ".docx").detail == _TOO_LARGE


@pytest.mark.timeout(10)
def test_a_tag_of_too_many_attributes_is_read_no_further(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_extractors, "_MAX_TAG_ATTRIBUTES", 20)
    monkeypatch.setattr(file_extractors, "_CHUNK_BYTES", 64)
    first = " ".join(f'a{n}=""' for n in range(15))
    part = io.BytesIO(f'<p {first} long="{"x" * 4000}" '.encode() + b'b="" ' * 2000)
    parser = file_extractors._PartParser(0)

    with pytest.raises(file_extractors._ExtractionTooLarge):
        while parser.feed(part.read):
            pass

    # The limit, and what the one chunk that passes it may hold.
    assert part.getvalue()[: part.tell()].count(b"=") <= 20 + 64 // len('b="" ') + 1


@pytest.mark.timeout(10)
def test_a_text_is_reported_in_few_pieces(monkeypatch: pytest.MonkeyPatch) -> None:
    pieces: list[str] = []
    monkeypatch.setattr(file_extractors._PartParser, "_characters", lambda _self, data: pieces.append(data))

    _document(_paragraph("&#256;&#10;" * 2000))

    assert "".join(pieces) == "\u0100\n" * 2000
    assert len(pieces) < 20


@pytest.mark.timeout(10)
def test_markup_after_a_long_attribute_is_not_counted_as_part_of_its_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_extractors, "_MAX_TAG_ATTRIBUTES", 20)
    monkeypatch.setattr(file_extractors, "_CHUNK_BYTES", 64)
    body = f'<w:p a="{"x" * 5000}"/>' + '<w:p w:a="1" w:b="2"><w:r><w:t>x</w:t></w:r></w:p>' * 100

    assert file_extractors._extract_sync(_docx(body), ".docx").text == "\n".join(["x"] * 100)


@pytest.mark.timeout(10)
def test_attribute_values_held_at_once_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_extractors, "_MAX_HELD_ATTRIBUTE_BYTES", 20_000)
    run = f'<w:r w:val="{"v" * 1000}"/>'

    assert file_extractors._extract_sync(_docx(f"<w:p>{run * 50}</w:p>"), ".docx").detail == _TOO_LARGE
    # The same attributes a paragraph at a time are freed with each one.
    assert file_extractors._extract_sync(_docx(f"<w:p>{run}<w:t>x</w:t></w:p>" * 50), ".docx").ok is True


@pytest.mark.timeout(10)
@pytest.mark.parametrize(
    "markup",
    ["".join(f"<w:e{n}/>" for n in range(500)), "".join(f'<w:p a{n}=""/>' for n in range(500))],
    ids=["elements", "attributes"],
)
def test_distinct_names_are_bounded_across_a_whole_part(monkeypatch: pytest.MonkeyPatch, markup: str) -> None:
    """The parser keeps every name it has seen, so freeing each block does not free its names."""
    monkeypatch.setattr(file_extractors, "_MAX_NAME_BYTES", 20_000)

    assert file_extractors._extract_sync(_docx(markup), ".docx").detail == _TOO_LARGE
    assert file_extractors._extract_sync(_docx(_paragraph("x") * 500), ".docx").ok is True


@pytest.mark.timeout(10)
@pytest.mark.parametrize(
    "token",
    ["<!--{}-->", "<?x {}?>", '<w:p a="{}"/>', "<w:{}/>"],
    ids=["comment", "processing-instruction", "attribute", "name"],
)
def test_one_piece_of_markup_too_long_to_hold_is_refused(monkeypatch: pytest.MonkeyPatch, token: str) -> None:
    monkeypatch.setattr(file_extractors, "_MAX_MARKUP_BYTES", 4096)
    monkeypatch.setattr(file_extractors, "_CHUNK_BYTES", 256)

    def detail(length: int) -> str:
        return file_extractors._extract_sync(_docx(token.format("n" * length) + _paragraph("text")), ".docx").detail

    assert detail(3000) == "ok"
    assert detail(10_000) == _TOO_LARGE


@pytest.mark.timeout(10)
def test_text_is_not_one_piece_of_markup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_extractors, "_MAX_MARKUP_BYTES", 4096)
    monkeypatch.setattr(file_extractors, "_CHUNK_BYTES", 256)
    text = "a line of text\n" * 1000

    for written in (text, f"<![CDATA[{text}]]>"):
        assert file_extractors._extract_sync(_docx(_paragraph(written)), ".docx").text == text.strip()


@pytest.mark.timeout(10)
def test_text_past_the_ceiling_is_dropped_while_it_is_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_extractors, "_MAX_TEXT_BYTES", 10)

    (block,) = _document(_paragraph("\u0100\n" * 5000))

    assert len("".join(block.itertext())) == 10


def test_a_shared_string_index_past_the_ceiling_is_not_read_as_a_shorter_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cutting the stored index ``10`` to ``1`` would read another string."""
    monkeypatch.setattr(file_extractors, "_MAX_TEXT_BYTES", 5)
    archive = file_extractors._Archive(_zip({"part.xml": '<row><c><v>1234</v></c><c t="s"><v>10</v></c></row>'}))

    (row,) = archive.iter_at_depth("part.xml", 0)

    assert [value.text for value in row.iter("v")] == ["1234", None]
    assert _cut_noted(lambda: list(archive.iter_at_depth("part.xml", 0))) == "text"


def test_a_stored_value_past_the_ceiling_leaves_it_to_the_cells_after(monkeypatch: pytest.MonkeyPatch) -> None:
    """The long value reaches the parser's handler in several pieces, and none of them is kept."""
    monkeypatch.setattr(file_extractors, "_MAX_TEXT_BYTES", 10_000)
    part = f'<row><c t="s"><v>{"1" * 50_000}</v></c><c t="s"><v>10</v></c><c><is><t>text</t></is></c></row>'
    archive = file_extractors._Archive(_zip({"part.xml": part}))

    (row,) = archive.iter_at_depth("part.xml", 0)

    assert [value.text for value in row.iter("v")] == [None, "10"]
    assert [text.text for text in row.iter("t")] == ["text"]
    assert _cut_noted(lambda: list(archive.iter_at_depth("part.xml", 0))) == "text"


def test_text_no_reader_takes_leaves_the_ceiling_to_the_text_shown(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_extractors, "_MAX_TEXT_BYTES", 10)
    body = f"<w:p><w:r><mc:Fallback><w:t>{'x' * 50}</w:t></mc:Fallback><w:t>shown</w:t></w:r></w:p>"

    result = file_extractors._extract_sync(_docx(body), ".docx")

    assert (result.text, result.detail) == ("shown", "ok")


@pytest.mark.timeout(10)
def test_elements_above_the_streamed_ones_are_not_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_extractors, "_CHUNK_BYTES", 256)
    built: list[ElementTree.Element] = []

    def element(tag: str, attributes: dict[str, str]) -> ElementTree.Element:
        built.append(ElementTree.Element(tag, attributes))
        return built[-1]

    monkeypatch.setattr(file_extractors, "ElementTree", SimpleNamespace(Element=element))
    data = _zip({"part.xml": "<root>" + "<section><item/></section>" * 100 + "</root>"})

    blocks = list(file_extractors._Archive(data).iter_at_depth("part.xml", 2))

    assert len(blocks) == 100
    assert [len(each) for each in built] == [0] * 201


def test_a_relationship_id_is_not_taken_from_a_namespace_declaration() -> None:
    element = file_extractors._Archive(
        _zip({"part.xml": '<s xmlns:id="urn:x" xmlns:r="urn:r" id="256" r:id="rId1"/>'})
    ).parse("part.xml")

    assert file_extractors._relationship_id(element) == "rId1"


def test_a_docx_carrying_the_markup_word_writes_reads_the_same() -> None:
    """Dozens of namespaces, revision ids on every run, and a shape's embedded data in one long attribute."""
    namespaces = " ".join(f'xmlns:wp{n}="http://schemas.microsoft.com/office/word/20{n:02}/wordml"' for n in range(40))
    run = '<w:r w:rsidR="00A1" w:rsidRPr="00B2"><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial"/></w:rPr>'
    shape = f'<w:r><w:pict><v:shape id="s" o:gfxdata="{"UEsDBBQABgAI" * 20_000}&#xA;="/></w:pict></w:r>'
    body = (
        '<w:p w:rsidR="00A1" w14:paraId="1F"><w:pPr><w:pStyle w:val="Heading2"/></w:pPr>'
        f"{run}<w:t>Plan</w:t></w:r></w:p>"
        f'<w:p>{shape}{run}<w:t xml:space="preserve">Kept </w:t></w:r>{run}<w:t>text</w:t></w:r></w:p>'
    ) * 30
    namespaces += ' xmlns:w14="urn:14" xmlns:v="urn:v" xmlns:o="urn:o"'
    part = f"<w:document {_W} {namespaces}><w:body>{body}</w:body></w:document>"

    result = file_extractors._extract_sync(_zip({"word/document.xml": part}), ".docx")

    assert (result.detail, result.text) == ("ok", "\n".join(["## Plan\nKept text"] * 30))


def test_an_xlsx_of_many_styled_cells_reads_the_same() -> None:
    formats = '<xf numFmtId="14" fontId="1" fillId="2" borderId="3" xfId="0" applyNumberFormat="1"/>' * 5000
    parts = {
        "xl/workbook.xml": f'<workbook {_S} {_R}><sheets><sheet name="S" sheetId="1" r:id="rId1"/></sheets></workbook>',
        "xl/_rels/workbook.xml.rels": _rels(
            ("rId1", "worksheet", "worksheets/sheet1.xml"), ("rId2", "styles", "styles.xml")
        ),
        "xl/styles.xml": f'<styleSheet {_S}><cellXfs count="5000">{formats}</cellXfs></styleSheet>',
        "xl/worksheets/sheet1.xml": (
            f'<worksheet {_S} xmlns:x14ac="urn:x"><sheetData>'
            + "".join(
                f'<row r="{n}" spans="1:2" ht="15" x14ac:dyDescent="0.25"><c r="A{n}" s="4999"><v>46321</v></c>'
                f'<c r="B{n}" t="str" s="1"><f>1+{n}</f><v>{n}</v></c></row>'
                for n in range(1, 1001)
            )
            + "</sheetData></worksheet>"
        ),
    }

    lines = file_extractors._extract_sync(_zip(parts), ".xlsx").text.splitlines()

    assert lines[:2] == ["## S", "| 2026-10-26 | 1 |"]
    assert lines[3:] == [f"| 2026-10-26 | {n} |" for n in range(2, 1001)]


def test_a_slide_the_presentation_lists_but_does_not_hold_is_skipped() -> None:
    data = _zip(
        {
            "ppt/presentation.xml": (
                f'<p:presentation {_P} {_R}><p:sldIdLst><p:sldId id="256" r:id="rId2"/>'
                '<p:sldId id="257" r:id="rId3"/></p:sldIdLst></p:presentation>'
            ),
            "ppt/_rels/presentation.xml.rels": _rels(
                ("rId2", "slide", "slides/missing.xml"), ("rId3", "slide", "slides/slide1.xml")
            ),
            "ppt/slides/slide1.xml": f"<p:sld {_P} {_A}><a:p><a:r><a:t>Here</a:t></a:r></a:p></p:sld>",
        }
    )

    assert file_extractors._extract_sync(data, ".pptx").text == "## Slide 1\nHere"


def test_pptx_parses_no_slide_past_the_text_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_extractors, "_MAX_TEXT_BYTES", 20)
    data = _zip(
        {
            "ppt/presentation.xml": (
                f'<p:presentation {_P} {_R}><p:sldIdLst><p:sldId id="256" r:id="rId2"/>'
                '<p:sldId id="257" r:id="rId3"/></p:sldIdLst></p:presentation>'
            ),
            "ppt/_rels/presentation.xml.rels": _rels(
                ("rId2", "slide", "slides/slide1.xml"), ("rId3", "slide", "slides/slide2.xml")
            ),
            "ppt/slides/slide1.xml": f"<p:sld {_P} {_A}><a:p><a:r><a:t>{'x' * 50}</a:t></a:r></a:p></p:sld>",
            "ppt/slides/slide2.xml": "<p:sld",
        }
    )

    result = file_extractors._extract_sync(data, ".pptx")

    assert result.detail == "truncated"
    assert result.text == "## Slide 1\n" + "x" * 9


def test_relationships_resolve_each_target_form_and_skip_external_ones() -> None:
    rels = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f'<Relationship Id="rId1" Type="{_REL}/worksheet" Target="worksheets/sheet1.xml"/>'
        f'<Relationship Id="rId2" Type="{_REL}/styles" Target="/xl/styles.xml"/>'
        f'<Relationship Id="rId3" Type="{_REL}/extended-properties" Target="../docProps/app.xml"/>'
        f'<Relationship Id="rId4" Type="{_REL}/hyperlink" Target="https://example.com/x" TargetMode="External"/>'
        f'<Relationship Id="rId5" Type="{_REL}/image" Target=""/>'
        "</Relationships>"
    )
    archive = file_extractors._Archive(_zip({"xl/_rels/workbook.xml.rels": rels}))

    found = file_extractors._relationships(archive, "xl/workbook.xml")

    assert [(rid, member) for rid, _, member in found] == [
        ("rId1", "xl/worksheets/sheet1.xml"),
        ("rId2", "xl/styles.xml"),
        ("rId3", "docProps/app.xml"),
    ]


def test_a_file_that_is_not_the_zip_its_name_claims_fails_cleanly() -> None:
    result = file_extractors._extract_sync(b"not a zip", ".xlsx")

    assert result.ok is False
    assert result.detail == "extraction error: BadZipFile"


def test_text_past_the_ceiling_is_cut_and_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_extractors, "_MAX_TEXT_BYTES", 10)

    result = file_extractors._extract_sync(("é" * 20).encode(), ".txt")

    assert result.ok is True
    assert result.detail == "truncated"
    assert result.text == "é" * 5


@pytest.mark.parametrize(
    ("data", "extension", "expected"),
    [
        ("naïve,1\n".encode("cp1252"), ".csv", "naïve,1"),
        ("﻿hello".encode(), ".md", "hello"),
        ("hi".encode("utf-16"), ".txt", "hi"),
        (b"print('x')\n", ".py", "print('x')"),
    ],
)
def test_text_formats_decode(data: bytes, extension: str, expected: str) -> None:
    result = file_extractors._extract_sync(data, extension)

    assert result.ok is True
    assert result.text == expected


@pytest.mark.parametrize(("data", "extension"), [(b"\xd0\xcf\x11\xe0\x00\x00", ".doc"), (b"\xc3\x28\xa0\xa1", ".bin")])
def test_binary_with_an_unknown_extension_is_unsupported(data: bytes, extension: str) -> None:
    result = file_extractors._extract_sync(data, extension)

    assert result.ok is False
    assert result.detail == f"unsupported format {extension}"


def test_html_keeps_structure_and_drops_what_is_not_shown() -> None:
    html = b"""<html><head><title>T</title><style>p{}</style></head><body>
    <script>alert(1)</script><h2>Heading</h2><p>One
    paragraph</p><ul><li><p>Item</p></li></ul>
    <table><tr>
      <th>A</th>
      <th>B</th>
    </tr><tr><td>1</td><td>2</td></tr></table><pre>line 1
line 2</pre></body></html>"""

    result = file_extractors._extract_sync(html, ".html")

    assert result.text == "T\n## Heading\nOne paragraph\n- Item\n| A | B |\n| 1 | 2 |\nline 1\nline 2"


def test_an_uploaded_html_file_keeps_its_chrome() -> None:
    """Only a fetched page has its chrome left out; an upload is the caller's own document."""
    html = b"<body><nav>Menu</nav><main><p>Body</p></main></body>"

    assert file_extractors._extract_sync(html, ".html").text == "Menu\nBody"


_ARTICLE = "<p>" + "The article's own text. " * 20 + "</p>"


def test_a_web_page_is_its_main_without_the_chrome() -> None:
    html = (
        "<header>Site banner</header><nav><a>Home</a></nav>"
        f"<main><article><header><h1>Title</h1></header>{_ARTICLE}<footer>By someone</footer></article>"
        "<div role='navigation'><div>Breadcrumbs</div></div><p hidden>Modal</p>"
        "<span aria-hidden='true'>icon</span></main>"
        "<aside>Related</aside><footer>Copyright</footer>"
    )

    text = file_extractors.html_main_text(html)

    # An article's own header and footer are its content; the page's are chrome.
    assert text.startswith("# Title\nThe article's own text.")
    assert text.endswith("By someone")
    for chrome in ("Site banner", "Home", "Breadcrumbs", "Modal", "icon", "Related", "Copyright"):
        assert chrome not in text


def test_the_longer_of_main_and_the_articles_is_the_content() -> None:
    """A front page may keep only its featured story in <main> and the others as articles beside it."""
    html = f"<main><p>Featured</p></main><article>{_ARTICLE}</article><article>{_ARTICLE}</article>"

    text = file_extractors.html_main_text(html)

    assert "Featured" not in text
    assert text.count("The article's own text.") == 40


def test_a_main_holding_little_of_the_page_is_not_taken_for_its_content() -> None:
    html = f"<main><p>Hero</p></main><div>{_ARTICLE}</div>"

    assert file_extractors.html_main_text(html).startswith("Hero\nThe article's own text.")


def test_a_page_without_landmarks_keeps_everything_but_its_chrome() -> None:
    html = f"<div id='top'><nav>Menu</nav></div><div>{_ARTICLE}</div><div role='contentinfo'>Copyright</div>"

    text = file_extractors.html_main_text(html)

    assert text.startswith("The article's own text.")
    assert "Menu" not in text and "Copyright" not in text


def test_chrome_that_never_closes_falls_back_to_the_whole_page() -> None:
    """An unclosed <nav> would otherwise swallow everything after it."""
    html = f"<nav>Menu<div>{_ARTICLE}</div>"

    assert file_extractors.html_main_text(html).startswith("Menu\nThe article's own text.")


def test_a_chrome_region_closes_at_the_end_tag_that_balances_it() -> None:
    """A nested element of the same tag closing first leaves the region open; the balancing one closes it."""
    html = f"<div>{_ARTICLE}<div role='navigation'>Crumbs<div>Inner</div>Trail</div>Tail</div><nav>Menu</nav>"

    text = file_extractors.html_main_text(html)

    assert text.startswith("The article's own text.")
    assert text.endswith("\nTail")
    for chrome in ("Crumbs", "Inner", "Trail", "Menu"):
        assert chrome not in text


def test_a_hidden_void_element_opens_no_region() -> None:
    """A void element never closes, so as a region it would swallow the rest of the page."""
    html = f"<nav>Menu</nav><img hidden src='x'><input aria-hidden='true'>{_ARTICLE}"

    text = file_extractors.html_main_text(html)

    assert text.startswith("The article's own text.")
    assert "Menu" not in text


def test_a_main_role_on_any_element_marks_the_content() -> None:
    html = f"<div>Teaser</div><div role='MAIN'>{_ARTICLE}</div><section role='Article'><p>Aside story</p></section>"

    text = file_extractors.html_main_text(html)

    assert text.startswith("The article's own text.")
    assert "Teaser" not in text and "Aside story" not in text


def _pdf(*pages: str | None) -> bytes:
    """A PDF of one page per argument, holding that text, or none for ``None``."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw

    pdf = pdfium.PdfDocument.new()
    for text in pages:
        page = pdf.new_page(300, 300)
        if text is None:
            continue
        obj = raw.FPDFPageObj_NewTextObj(pdf.raw, b"Helvetica", 12.0)
        encoded = (text + "\x00").encode("utf-16-le")
        buffer = ctypes.create_string_buffer(encoded, len(encoded))
        raw.FPDFText_SetText(obj, ctypes.cast(buffer, ctypes.POINTER(raw.FPDF_WCHAR)))
        raw.FPDFPageObj_Transform(obj, 1, 0, 0, 1, 20, 150)
        raw.FPDFPage_InsertObject(page.raw, obj)
        raw.FPDFPage_GenerateContent(page.raw)
    out = io.BytesIO()
    pdf.save(out)
    pdf.close()
    return out.getvalue()


def test_pdf_text_is_extracted() -> None:
    result = file_extractors._extract_sync(_pdf("Invoice total 42"), ".pdf")

    assert result.ok is True
    assert result.text == "Invoice total 42"


def test_an_uploaded_pdf_past_the_page_cap_is_read_for_its_first_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_extractors, "_MAX_PDF_PAGES", 2)

    result = file_extractors._extract_sync(_pdf("One", "Two", "Three"), ".pdf")

    assert result.text == "One\n\nTwo"
    assert result.detail == "truncated"


def test_a_pdf_past_the_page_cap_whose_first_pages_hold_no_text_is_reported_truncated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scans first and text after the cap: the text may lie past it, so this is a cut, not a file with none."""
    monkeypatch.setattr(file_extractors, "_MAX_PDF_PAGES", 2)

    result = file_extractors._extract_sync(_pdf(None, None, "Three"), ".pdf")

    assert (result.ok, result.detail, result.limit) == (False, "truncated", "pages")


def test_a_truncated_extraction_names_the_ceiling_it_reached(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_extractors, "_MAX_PDF_PAGES", 2)
    assert file_extractors._extract_sync(_pdf("One", "Two", "Three"), ".pdf").limit == "pages"
    monkeypatch.setattr(file_extractors, "_MAX_TEXT_BYTES", 5)
    assert file_extractors._extract_sync(_pdf("One two three"), ".pdf").limit == "text"
    assert file_extractors._extract_sync(b"one two three", ".txt").limit == "text"


def test_a_text_file_exactly_at_the_ceiling_is_not_truncated(monkeypatch: pytest.MonkeyPatch) -> None:
    """The newline after the last line is not text the file holds."""
    monkeypatch.setattr(file_extractors, "_MAX_TEXT_BYTES", 10)

    exact = file_extractors._extract_sync(b"0123456789", ".txt")
    over = file_extractors._extract_sync(b"0123456789a", ".txt")

    assert (exact.detail, exact.text) == ("ok", "0123456789")
    assert (over.detail, over.limit, over.text) == ("truncated", "text", "0123456789")


def test_the_web_fetch_reader_still_refuses_a_pdf_past_its_page_cap() -> None:
    result = file_extractors.extract_bounded_pdf_text_sync(_pdf("One", "Two"), max_pages=1, max_text_bytes=1024)

    assert result.ok is False


def test_a_pdf_without_text_reports_none_so_the_caller_can_rasterize() -> None:
    result = file_extractors._extract_sync(_pdf(None), ".pdf")

    assert result.ok is False
    assert result.detail == "no extractable text"


def test_pdfium_runs_under_the_module_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    """PDFium is not thread-safe, and extractions run concurrently in worker threads."""
    held: list[bool] = []

    class FakeDocument:
        def __init__(self, _data: bytes) -> None:
            held.append(file_extractors._PDFIUM_LOCK.locked())

        def __len__(self) -> int:
            return 0

        def close(self) -> None:
            pass

    monkeypatch.setitem(__import__("sys").modules, "pypdfium2", type("m", (), {"PdfDocument": FakeDocument}))

    file_extractors._extract_sync(b"%PDF", ".pdf")
    file_extractors._rasterize_sync(b"%PDF", 1)

    assert held == [True, True]


@pytest.mark.parametrize(
    ("size", "scale"),
    [
        # A0 at 2x stays where it was: 32 million pixels of the 32 MiB budget.
        ((2384.0, 3370.0), 2.0),
        ((14_400.0, 14_400.0), pytest.approx(math.sqrt(32 * 1024 * 1024) / 14_400)),
        # A page very wide and almost flat is bounded by its longer side instead.
        ((1_000_000.0, 1.0), pytest.approx(16_384 / 1_000_000)),
        ((612.0, 792.0), 2.0),
        ((0.0, 0.0), 0.0),
    ],
)
def test_a_page_is_drawn_within_a_fixed_pixel_budget(size: tuple[float, float], scale: Any) -> None:
    assert file_extractors._raster_scale(*size) == scale


def test_every_page_is_drawn_within_the_pixel_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    scales: list[float] = []

    class FakeBitmap:
        def to_pil(self) -> Any:
            from PIL import Image

            return Image.new("RGB", (1, 1))

    class FakePage:
        size = (14_400.0, 14_400.0)

        def get_size(self) -> tuple[float, float]:
            return self.size

        def render(self, *, scale: float) -> FakeBitmap:
            scales.append(scale)
            return FakeBitmap()

        def close(self) -> None:
            pass

    class FakeDocument:
        def __init__(self, _data: bytes) -> None:
            pass

        def __len__(self) -> int:
            return 2

        def __getitem__(self, _index: int) -> FakePage:
            return FakePage()

        def close(self) -> None:
            pass

    monkeypatch.setitem(__import__("sys").modules, "pypdfium2", type("m", (), {"PdfDocument": FakeDocument}))

    assert file_extractors._rasterize_sync(b"%PDF", 2)
    assert scales == [pytest.approx(math.sqrt(32 * 1024 * 1024) / 14_400)] * 2


def _pages_of(sizes: list[tuple[float, float]], monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, bytes]]:
    class FakeBitmap:
        def to_pil(self) -> Any:
            from PIL import Image

            return Image.new("RGB", (1, 1))

    class FakePage:
        def __init__(self, size: tuple[float, float]) -> None:
            self.size = size

        def get_size(self) -> tuple[float, float]:
            return self.size

        def render(self, *, scale: float) -> FakeBitmap:
            return FakeBitmap()

        def close(self) -> None:
            pass

    class FakeDocument:
        def __init__(self, _data: bytes) -> None:
            pass

        def __len__(self) -> int:
            return len(sizes)

        def __getitem__(self, index: int) -> FakePage:
            return FakePage(sizes[index])

        def close(self) -> None:
            pass

    monkeypatch.setitem(__import__("sys").modules, "pypdfium2", type("m", (), {"PdfDocument": FakeDocument}))
    return file_extractors._rasterize_sync(b"%PDF", len(sizes))


def test_a_skipped_page_leaves_the_pages_after_it_numbered_as_they_are(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages = _pages_of([(0.0, 0.0), (612.0, 792.0)], monkeypatch)

    assert [number for number, _png in pages] == [2]


def test_a_page_with_no_area_is_skipped() -> None:
    assert file_extractors._raster_scale(0.0, 0.0) == 0.0


def test_the_extension_comes_from_the_mime_type_when_there_is_no_filename() -> None:
    data = _xlsx('<row r="1"><c r="A1"><v>7</v></c></row>')
    mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

    result = asyncio.run(file_extractors.extract_text_from_file(data, mime, None))

    assert result.text == "## Sales\n| 7 |\n| --- |"


@pytest.mark.parametrize(
    ("mime", "filename", "expected"),
    [
        ("text/plain", "Report.PDF", ".pdf"),
        ("application/pdf", "notes", ".pdf"),
        ("text/plain; charset=utf-8", None, ".txt"),
        ("image/png", None, ".png"),
        ("application/x-otari-unknown", None, ".bin"),
        ("", None, ".bin"),
    ],
)
def test_the_filename_suffix_wins_over_the_mime_type(mime: str, filename: str | None, expected: str) -> None:
    assert file_extractors._resolve_extension(mime, filename) == expected


@pytest.mark.parametrize(("max_pages", "max_text_bytes"), [(0, 1024), (1, 0), (-1, 1024)])
def test_bounded_pdf_refuses_a_limit_that_is_not_positive(max_pages: int, max_text_bytes: int) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        file_extractors.extract_bounded_pdf_text_sync(b"%PDF", max_pages=max_pages, max_text_bytes=max_text_bytes)


def test_bounded_pdf_rejects_page_count_before_extracting(monkeypatch: pytest.MonkeyPatch) -> None:
    indexed = False

    class FakeDocument:
        def __init__(self, _data: bytes) -> None:
            pass

        def __len__(self) -> int:
            return 101

        def __getitem__(self, _index: int) -> Any:
            nonlocal indexed
            indexed = True
            raise AssertionError("over-limit PDF must not read a page")

        def close(self) -> None:
            pass

    monkeypatch.setitem(
        __import__("sys").modules,
        "pypdfium2",
        type("m", (), {"PdfDocument": FakeDocument}),
    )

    result = file_extractors.extract_bounded_pdf_text_sync(b"%PDF", max_pages=100, max_text_bytes=1024)

    assert result.ok is False
    assert indexed is False


def test_bounded_pdf_stops_at_utf8_byte_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeTextPage:
        def get_text_range(self) -> str:
            return "é" * 100

        def close(self) -> None:
            pass

    class FakePage:
        def get_textpage(self) -> FakeTextPage:
            return FakeTextPage()

        def close(self) -> None:
            pass

    class FakeDocument:
        def __init__(self, _data: bytes) -> None:
            pass

        def __len__(self) -> int:
            return 2

        def __getitem__(self, _index: int) -> FakePage:
            return FakePage()

        def close(self) -> None:
            pass

    monkeypatch.setitem(
        __import__("sys").modules,
        "pypdfium2",
        type("m", (), {"PdfDocument": FakeDocument}),
    )

    result = file_extractors.extract_bounded_pdf_text_sync(b"%PDF", max_pages=100, max_text_bytes=51)

    assert result.ok is True
    assert result.truncated is True
    assert len(result.text.encode("utf-8")) <= 51


def _cut_noted(read: Any) -> str | None:
    """The ceiling ``read`` noted it stopped at, or None."""
    file_extractors._CUT.limit = None
    read()
    return cast(str | None, file_extractors._CUT.limit)


def test_xlsx_rows_held_past_the_ceiling_are_reported_truncated(monkeypatch: pytest.MonkeyPatch) -> None:
    """The rows' memory passes the ceiling while their rendered text stays far under it."""
    monkeypatch.setattr(file_extractors, "_MAX_TEXT_BYTES", 10 * file_extractors._HELD_OBJECT_BYTES)

    result = file_extractors._extract_sync(_xlsx('<row><c r="A1"><v>1</v></c></row>' * 100), ".xlsx")

    assert result.ok is True
    assert result.detail == "truncated"


def test_xlsx_a_shared_string_table_cut_short_is_noted(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cell naming a string past the cut would read as empty, so the cut must not pass unseen."""
    monkeypatch.setattr(file_extractors, "_MAX_TEXT_BYTES", 3 * (file_extractors._HELD_OBJECT_BYTES + 1))
    data = _zip({"sst.xml": f"<sst {_S}>" + "<si><t>a</t></si>" * 100 + "</sst>"})

    assert _cut_noted(lambda: file_extractors._shared_strings(file_extractors._Archive(data), "sst.xml")) == "workbook"


def test_xlsx_a_cell_cut_at_its_budget_is_noted() -> None:
    from xml.etree import ElementTree

    book = file_extractors._Workbook(shared=[], date_styles=frozenset(), date1904=False)
    inline = ElementTree.fromstring('<c t="inlineStr"><is><t>' + "x" * 100 + "</t></is></c>")
    number = ElementTree.fromstring("<c><v>123456</v></c>")

    assert _cut_noted(lambda: file_extractors._cell_value(inline, book, 10))
    assert _cut_noted(lambda: file_extractors._cell_value(number, book, 3))
    assert not _cut_noted(lambda: file_extractors._cell_value(number, book, 6))


def test_docx_a_table_cell_cut_at_the_ceiling_is_reported_truncated(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cut part was whitespace before the cell's last word, so the rendered table stays under the ceiling."""
    monkeypatch.setattr(file_extractors, "_MAX_TEXT_BYTES", 50)
    cell = "<w:tc><w:p><w:r><w:t>a" + " " * 100 + "b</w:t></w:r></w:p></w:tc>"

    result = file_extractors._extract_sync(_docx(f"<w:tbl><w:tr>{cell}</w:tr></w:tbl>"), ".docx")

    assert result.text == "| a |\n| --- |"
    assert result.detail == "truncated"


def test_pptx_a_paragraph_cut_at_the_ceiling_is_reported_truncated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_extractors, "_MAX_TEXT_BYTES", 50)
    data = _zip(
        {
            "ppt/presentation.xml": (
                f'<p:presentation {_P} {_R}><p:sldIdLst><p:sldId id="256" r:id="rId2"/></p:sldIdLst></p:presentation>'
            ),
            "ppt/_rels/presentation.xml.rels": _rels(("rId2", "slide", "slides/slide1.xml")),
            "ppt/slides/slide1.xml": f"<p:sld {_P} {_A}><a:p><a:r><a:t>a{' ' * 100}b</a:t></a:r></a:p></p:sld>",
        }
    )

    result = file_extractors._extract_sync(data, ".pptx")

    assert result.text == "## Slide 1\na"
    assert result.detail == "truncated"


@pytest.mark.parametrize(
    ("extension", "data"),
    [
        (".html", b"<p>start</p>" + b"<i></i>" * 50 + b"<p>tail</p>"),
        (".csv", b"a,b\n" * 100),
        (".txt", b"line\n" * 100),
    ],
    ids=["html", "csv", "txt"],
)
def test_text_decoded_from_only_the_start_of_an_upload_is_reported_truncated(
    monkeypatch: pytest.MonkeyPatch, extension: str, data: bytes
) -> None:
    """Only the start is decoded; markup or a small ceiling can leave the text far under the output ceiling."""
    monkeypatch.setattr(file_extractors, "_MAX_TEXT_INPUT_BYTES", 40)

    result = file_extractors._extract_sync(data, extension)

    assert result.ok is True
    assert result.detail == "truncated"
    assert file_extractors._extract_sync(data[:40], extension).detail == "ok"


def test_a_pdf_page_that_exactly_fills_the_budget_before_blank_pages_is_not_cut() -> None:
    result = file_extractors.extract_bounded_pdf_text_sync(_pdf("abcd", None, None), max_pages=10, max_text_bytes=4)

    assert (result.text, result.truncated, result.past_pages) == ("abcd", False, False)


def test_text_after_an_exact_fit_is_a_text_cut() -> None:
    result = file_extractors.extract_bounded_pdf_text_sync(_pdf("abcd", None, "more"), max_pages=10, max_text_bytes=4)

    assert (result.text, result.truncated, result.past_pages) == ("abcd", True, False)


def test_an_exact_fit_on_the_last_page_read_names_the_page_limit() -> None:
    result = file_extractors.extract_bounded_pdf_text_sync(
        _pdf("abcd", "more"), max_pages=1, max_text_bytes=4, past_max_pages="truncate"
    )

    assert (result.text, result.truncated, result.past_pages) == ("abcd", True, True)


def test_a_whole_windows_1252_file_keeps_its_last_character() -> None:
    assert file_extractors._decode_text(b"caf\xe9", lenient=True) == "caf\xe9"


def test_a_whole_utf16_file_ending_mid_character_marks_it() -> None:
    data = codecs.BOM_UTF16_LE + "ab".encode("utf-16-le") + b"c"

    assert file_extractors._decode_text(data, lenient=True) == "ab�"


def test_a_cut_upload_still_holds_back_the_character_the_cut_splits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(file_extractors, "_MAX_TEXT_INPUT_BYTES", 4)

    assert file_extractors._decode_text("abc\xe9".encode(), lenient=False) == "abc"


def test_docx_an_empty_nested_paragraph_after_an_exact_fit_is_no_cut() -> None:
    from xml.etree import ElementTree

    cell = ElementTree.fromstring(f"<w:tc {_W}><w:p><w:r><w:t>abcd</w:t></w:r></w:p><w:p></w:p></w:tc>")

    assert _cut_noted(lambda: file_extractors._inline_text(cell, 4)) is None
    assert file_extractors._inline_text(cell, 4) == "abcd"


def test_docx_a_nested_paragraph_with_text_past_an_exact_fit_is_a_cut() -> None:
    from xml.etree import ElementTree

    cell = ElementTree.fromstring(
        f"<w:tc {_W}><w:p><w:r><w:t>abcd</w:t></w:r></w:p><w:p><w:r><w:t>e</w:t></w:r></w:p></w:tc>"
    )

    assert _cut_noted(lambda: file_extractors._inline_text(cell, 4)) == "text"


def test_xlsx_a_cell_clipped_by_the_workbook_budget_names_the_workbook(monkeypatch: pytest.MonkeyPatch) -> None:
    """The second row's slot uses the last of the budget, so its cell is clipped to nothing: the workbook's
    ceiling, not the text's, which the rendered text is far under."""
    budget = 2 * file_extractors._HELD_OBJECT_BYTES + file_extractors._CELL_SLOT_BYTES + len("abcdefgh")
    monkeypatch.setattr(file_extractors, "_MAX_TEXT_BYTES", budget)
    rows = '<row><c r="A1" t="inlineStr"><is><t>abcdefgh</t></is></c></row><row><c r="A2"><v>12345678</v></c></row>'

    assert _cut_noted(lambda: file_extractors._extract_sync(_xlsx(rows), ".xlsx")) == "workbook"


def _minimal_text_pdf(pages_text: list[str]) -> bytes:
    """Build a valid uncompressed PDF with one Helvetica text stream per page."""
    objects: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: Font, then (page, content) pairs.
    page_ids = [4 + 2 * i for i in range(len(pages_text))]
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages_text)} >>".encode("ascii"))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, text in enumerate(pages_text):
        content_id = 5 + 2 * i
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 10 700 Td ({escaped}) Tj ET".encode("latin-1")
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for idx, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii") + body + b"\nendobj\n")
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    return bytes(out)


def _objstm_pdf(num_pages: int) -> bytes:
    """Build a valid PDF 1.5 whose /Page dictionaries live inside a FlateDecode /ObjStm."""
    import zlib

    page_ids = [3 + i for i in range(num_pages)]
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    # Put Catalog (1), Pages (2), and all Page objects inside ObjStm (object 100).
    embedded: list[tuple[int, bytes]] = [
        (1, b"<< /Type /Catalog /Pages 2 0 R >>"),
        (2, f"<< /Type /Pages /Kids [{kids}] /Count {num_pages} >>".encode("ascii")),
    ]
    embedded.extend((pid, b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>") for pid in page_ids)

    body_parts: list[bytes] = []
    header_parts: list[bytes] = []
    offset = 0
    for obj_num, obj_body in embedded:
        header_parts.append(f"{obj_num} {offset}".encode("ascii"))
        body_parts.append(obj_body + b"\n")
        offset += len(obj_body) + 1
    header = b" ".join(header_parts) + b"\n"
    compressed = zlib.compress(header + b"".join(body_parts))

    objstm_num = 100
    xref_num = 101
    out = bytearray(b"%PDF-1.5\n")
    objstm_off = len(out)
    objstm_dict = (
        f"{objstm_num} 0 obj\n<< /Type /ObjStm /N {len(embedded)} /First {len(header)} "
        f"/Filter /FlateDecode /Length {len(compressed)} >>\nstream\n"
    ).encode("ascii")
    out.extend(objstm_dict + compressed + b"\nendstream\nendobj\n")
    xref_off = len(out)
    # Build an uncompressed XRef stream with W = [1, 4, 2] covering 0..xref_num.
    entries = bytearray()
    entries.extend(b"\x00\x00\x00\x00\x00\xff\xff")  # obj 0: free
    embedded_index = {obj_num: idx for idx, (obj_num, _) in enumerate(embedded)}
    for n in range(1, xref_num + 1):
        if n in embedded_index:
            entries.extend(bytes([2]) + objstm_num.to_bytes(4, "big") + embedded_index[n].to_bytes(2, "big"))
        elif n == objstm_num:
            entries.extend(bytes([1]) + objstm_off.to_bytes(4, "big") + (0).to_bytes(2, "big"))
        elif n == xref_num:
            entries.extend(bytes([1]) + xref_off.to_bytes(4, "big") + (0).to_bytes(2, "big"))
        else:
            entries.extend(b"\x00\x00\x00\x00\x00\x00\x00")
    xref_dict = (
        f"{xref_num} 0 obj\n<< /Type /XRef /Size {xref_num + 1} /W [1 4 2] "
        f"/Root 1 0 R /Length {len(entries)} >>\nstream\n"
    ).encode("ascii")
    out.extend(xref_dict + bytes(entries) + b"\nendstream\nendobj\n")
    out.extend(f"startxref\n{xref_off}\n%%EOF\n".encode("ascii"))
    return bytes(out)


def test_pdf_page_and_text_chars_counts_pages_and_extracted_text() -> None:
    pdf = _minimal_text_pdf(["Hello world", "Second page text"])

    result = file_extractors.pdf_page_and_text_chars(pdf)

    assert result is not None
    pages, text_chars = result
    assert pages == 2
    assert text_chars >= len("Hello world") + len("Second page text")


def test_pdf_page_and_text_chars_handles_flatedecode_objstm() -> None:
    pdf = _objstm_pdf(4)

    assert file_extractors.pdf_page_and_text_chars(pdf) == (4, 0)


def test_pdf_page_and_text_chars_rejects_lying_count() -> None:
    pdf = _minimal_text_pdf(["p1", "p2", "p3", "p4", "p5"]).replace(b"/Count 5", b"/Count 1")

    assert file_extractors.pdf_page_and_text_chars(pdf) is None


def test_pdf_page_and_text_chars_rejects_over_page_limit_and_garbage() -> None:
    pdf = _minimal_text_pdf(["a", "b", "c"])

    assert file_extractors.pdf_page_and_text_chars(pdf, max_pages=2) is None
    assert file_extractors.pdf_page_and_text_chars(b"not a pdf") is None
