"""PDF text uses pypdfium2 (Apache-2.0), deliberately avoiding AGPL PDF libraries because the
gateway is a network service.
"""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import io
import math
import mimetypes
import posixpath
import re
import sys
import threading
import zipfile
import zlib
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path
from typing import IO, Literal
from xml.etree import ElementTree
from xml.parsers import expat

from gateway.log_config import logger

# PDFium is not thread-safe, not even across separate documents, and
# extractions and rasterizations run concurrently in the default executor.
_PDFIUM_LOCK = threading.Lock()

_MAX_TEXT_BYTES = 16 * 1024 * 1024
_MAX_TEXT_INPUT_BYTES = 4 * _MAX_TEXT_BYTES
# A small office upload can inflate to gigabytes of XML, which the text ceiling does not bound.
_MAX_ARCHIVE_XML_BYTES = 256 * 1024 * 1024
# Bytes alone do not bound memory: each tiny element costs far more parsed than as text.
_MAX_HELD_ELEMENTS = 1_000_000
_MAX_HELD_ATTRIBUTE_BYTES = 64 * 1024 * 1024
_MAX_NAME_BYTES = 16 * 1024 * 1024
# Word writes a shape's embedded data as a single attribute.
_MAX_MARKUP_BYTES = 16 * 1024 * 1024
_MAX_TAG_ATTRIBUTES = 65_536
_CHUNK_BYTES = 8 * 1024
_HELD_OBJECT_BYTES = 64
_CELL_SLOT_BYTES = 11
# Every PDFium call shares one lock, so this bounds how long one upload blocks all others.
_MAX_PDF_PAGES = 1_000
# The document declares its page size, so a page is drawn at 2x its points but within these bounds.
# An A0 page (4768 x 6741 at 2x) still fits.
_RASTER_SCALE = 2.0
_MAX_RENDER_PIXELS = 32 * 1024 * 1024
_MAX_RENDER_SIDE = 16_384
_MAIN_CONTENT_SHARE = 0.25
# Column XFD, the last one a spreadsheet may address.
_MAX_SHEET_COLUMNS = 16_384

_MAX_NUMBER_FORMAT_CHARS = 1024

# The number formats a spreadsheet application builds in for dates and times
# (ECMA-376 Part 1, 18.8.30); a workbook's own formats it declares in full.
_BUILTIN_DATE_FORMATS = frozenset({"14", "15", "16", "17", "18", "19", "20", "21", "22", "45", "46", "47"})
# 1899-12-30 absorbs the leap day Excel counts for 1900 though it never existed.
_EPOCH_1900 = datetime(1899, 12, 30)
_EPOCH_1904 = datetime(1904, 1, 1)

_MIME_TO_EXT: dict[str, str] = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/msword": ".doc",
    "text/csv": ".csv",
    "text/markdown": ".md",
    "text/plain": ".txt",
    "text/html": ".html",
    "application/json": ".json",
    "application/xml": ".xml",
    "text/xml": ".xml",
}

_TEXT_EXTENSIONS = frozenset(
    {".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".jsonl", ".xml", ".yaml", ".yml", ".log"}
)
_HTML_EXTENSIONS = frozenset({".html", ".htm"})

# Fallback repeats its choice, pPr/rPr hold tab stops rather than tabs, and rPh phonetic runs
# annotate East Asian text.
_SKIPPED = frozenset({"Fallback", "pPr", "rPr", "rPh"})

_TEXT_ELEMENTS = frozenset({"t", "v"})
_READ_ATTRIBUTES = frozenset(
    {"Id", "Type", "Target", "TargetMode", "id", "val", "name", "r", "s", "t", "numFmtId", "formatCode", "date1904"}
)


@dataclass(frozen=True)
class ExtractionResult:
    text: str
    ok: bool
    detail: str
    limit: str | None = None


@dataclass(frozen=True)
class BoundedPDFExtractionResult:
    text: str
    ok: bool
    truncated: bool = False
    past_pages: bool = False


def _resolve_extension(mime_type: str, filename: str | None) -> str:
    if filename and (suffix := Path(filename).suffix):
        return suffix.lower()
    mime = (mime_type or "").split(";", 1)[0].strip().lower()
    if mime in _MIME_TO_EXT:
        return _MIME_TO_EXT[mime]
    return mimetypes.guess_extension(mime) or ".bin"


class _DoctypeDeclared(Exception): ...


class _ExtractionTooLarge(Exception): ...


# Per thread: an extraction runs on one thread from start to end, and several run at once.
_CUT = threading.local()


def _note_cut(limit: str = "text") -> None:
    if getattr(_CUT, "limit", None) in (None, "text"):
        _CUT.limit = limit


class _TextSink:
    def __init__(self) -> None:
        self._parts: list[str] = []
        self._remaining = _MAX_TEXT_BYTES
        self.full = False

    def add(self, line: str) -> bool:
        if self.full:
            return False
        self._remaining, self.full = _append_text_with_byte_limit(self._parts, line, self._remaining)
        if not self.full:
            self._remaining, _ = _append_text_with_byte_limit(self._parts, "\n", self._remaining)
            self.full = self._remaining == 0 and getattr(_CUT, "limit", None) is not None
        return not self.full

    def text(self) -> str:
        return "".join(self._parts).strip()


class _Archive:
    def __init__(self, data: bytes) -> None:
        self._zip = zipfile.ZipFile(io.BytesIO(data))
        self._names = frozenset(self._zip.namelist())
        self.remaining = _MAX_ARCHIVE_XML_BYTES

    def has(self, name: str) -> bool:
        return name in self._names

    def parse(self, name: str) -> ElementTree.Element:
        (root,) = self.iter_at_depth(name, 0)
        return root

    def iter_at_depth(self, name: str, depth: int) -> Iterator[ElementTree.Element]:
        with self._zip.open(name) as raw, contextlib.closing(_PartParser(depth)) as parser:
            more = True
            while more:
                error: Exception | None = None
                try:
                    more = parser.feed(lambda size: self._read(raw, size))
                except (expat.ExpatError, _ExtractionTooLarge) as exc:
                    error = exc
                yield from parser.drain()
                if error is not None:
                    raise error

    def _read(self, raw: IO[bytes], size: int) -> bytes:
        chunk = raw.read(min(size, self.remaining + 1))
        self.remaining -= len(chunk)
        if self.remaining < 0:
            raise _ExtractionTooLarge
        return chunk


class _PartParser:
    def __init__(self, depth: int) -> None:
        self._depth = depth
        self._names: dict[str, str] = {}
        self._known_names = 0
        self._name_bytes = 0
        self._open: list[ElementTree.Element] = []
        self._complete: list[ElementTree.Element] = []
        self._held_elements = 0
        self._held_attribute_bytes = 0
        self._complete_elements = 0
        self._complete_attribute_bytes = 0
        self._text_of: ElementTree.Element | None = None
        self._text: list[str] = []
        self._text_left = _MAX_TEXT_BYTES
        self._skipping = 0
        self._parsed = 0
        self._unfinished = 0
        self._unfinished_equals = 0

        self._parser = expat.ParserCreate(intern=self._names)
        # Merges the text between two tags, which is otherwise reported a line or a character reference at a time.
        self._parser.buffer_text = True
        # ``feed`` already grows its reads with an unfinished piece of markup, and needs each one parsed at once.
        self._parser.SetReparseDeferralEnabled(False)
        self._parser.StartDoctypeDeclHandler = self._refuse_doctype
        self._parser.StartElementHandler = self._start
        self._parser.EndElementHandler = self._end
        self._parser.CharacterDataHandler = self._characters

    def feed(self, read: Callable[[int], bytes]) -> bool:
        wanted = max(_CHUNK_BYTES, min(self._unfinished, _MAX_MARKUP_BYTES - self._unfinished))
        data = bytearray()
        equals = 0
        ended = False
        while len(data) < wanted and self._unfinished_equals + equals <= _MAX_TAG_ATTRIBUTES:
            chunk = read(min(_CHUNK_BYTES, wanted - len(data)))
            if not chunk:
                ended = True
                break
            data += chunk
            equals += chunk.count(b"=")
        self._parser.Parse(data, ended)
        self._parsed += len(data)
        unfinished = self._parsed - self._parser.CurrentByteIndex
        if unfinished > len(data):
            self._unfinished_equals += equals
        else:
            self._unfinished_equals = data.count(b"=", len(data) - unfinished)
        self._unfinished = unfinished
        if unfinished > _MAX_MARKUP_BYTES or self._unfinished_equals > _MAX_TAG_ATTRIBUTES:
            raise _ExtractionTooLarge
        return not ended

    def drain(self) -> Iterator[ElementTree.Element]:
        complete, self._complete = self._complete, []
        self._held_elements -= self._complete_elements
        self._held_attribute_bytes -= self._complete_attribute_bytes
        self._complete_elements = self._complete_attribute_bytes = 0
        yield from complete

    def close(self) -> None:
        # The handlers are bound to this object, which holds the parser: a cycle would keep both until a collection.
        del self._parser

    def _refuse_doctype(self, *_: object) -> None:
        raise _DoctypeDeclared

    def _start(self, name: str, attributes: dict[str, str]) -> None:
        self._finish_text()
        if len(self._names) != self._known_names:
            self._known_names = len(self._names)
            self._name_bytes += sum(_HELD_OBJECT_BYTES + sys.getsizeof(known) for known in (name, *attributes))
        kept = {
            key: value
            for key, value in attributes.items()
            if _local(key) in _READ_ATTRIBUTES and not key.startswith("xmlns:")
        }
        self._held_elements += 1
        self._held_attribute_bytes += sum(_HELD_OBJECT_BYTES + sys.getsizeof(value) for value in kept.values())
        if (
            len(attributes) > _MAX_TAG_ATTRIBUTES
            or self._name_bytes > _MAX_NAME_BYTES
            or self._held_elements > _MAX_HELD_ELEMENTS
            or self._held_attribute_bytes > _MAX_HELD_ATTRIBUTE_BYTES
        ):
            raise _ExtractionTooLarge
        element = ElementTree.Element(name, kept)
        if len(self._open) > self._depth:
            self._open[-1].append(element)
        self._open.append(element)
        local = _local(name)
        if self._skipping or local in _SKIPPED:
            self._skipping += 1
        elif local in _TEXT_ELEMENTS:
            self._text_of = element

    def _end(self, _: str) -> None:
        self._finish_text()
        element = self._open.pop()
        if self._skipping:
            self._skipping -= 1
        if len(self._open) == self._depth:
            self._complete.append(element)
            self._complete_elements = self._held_elements
            self._complete_attribute_bytes = self._held_attribute_bytes
            self._text_left = _MAX_TEXT_BYTES

    def _characters(self, data: str) -> None:
        if self._text_of is None:
            return
        if len(data) > self._text_left:
            _note_cut()
            # A cell's stored value may be an index, which a cut would turn into another one.
            if _local(self._text_of.tag) == "v":
                self._text_left += sum(map(len, self._text))
                self._text.clear()
                self._text_of = None
                return
            data = data[: self._text_left]
        if data:
            self._text.append(data)
            self._text_left -= len(data)

    def _finish_text(self) -> None:
        if self._text_of is not None and self._text:
            self._text_of.text = "".join(self._text)
            self._text.clear()
        self._text_of = None


def _local(tag: str) -> str:
    return tag.rpartition("}")[2].rpartition(":")[2]


def _relationship_id(element: ElementTree.Element) -> str | None:
    return next((value for key, value in element.attrib.items() if ":" in key and _local(key) == "id"), None)


def _relationships(archive: _Archive, part: str) -> list[tuple[str, str, str]]:
    base = posixpath.dirname(part)
    rels = posixpath.join(base, "_rels", posixpath.basename(part) + ".rels")
    if not archive.has(rels):
        return []
    found = []
    for relationship in archive.parse(rels):
        target = relationship.get("Target") or ""
        if not target or relationship.get("TargetMode") == "External":
            continue
        member = target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join(base, target))
        found.append((relationship.get("Id") or "", relationship.get("Type") or "", member))
    return found


def _main_part(archive: _Archive, default: str) -> str:
    return next(
        (member for _, kind, member in _relationships(archive, "") if kind.endswith("/officeDocument")), default
    )


def _inline_text(element: ElementTree.Element, limit: int | None = None, cut: str = "text") -> str:
    remaining = _MAX_TEXT_BYTES if limit is None else limit
    parts: list[str] = []
    paragraph_pending = False

    def add(text: str) -> None:
        nonlocal remaining, paragraph_pending
        if not text:
            return
        if paragraph_pending:
            paragraph_pending = False
            add("\n")
        if len(text) > remaining:
            _note_cut(cut)
        parts.append(text[: max(remaining, 0)])
        remaining -= len(parts[-1])

    def visit(node: ElementTree.Element) -> None:
        nonlocal paragraph_pending
        for child in node:
            name = _local(child.tag)
            if name in _SKIPPED:
                continue
            if name == "t":
                add(child.text or "")
            elif name == "tab":
                add("\t")
            elif name in ("br", "cr"):
                add("\n")
            else:
                if name == "p" and parts:
                    paragraph_pending = True
                visit(child)

    visit(element)
    return "".join(parts)


def _markdown_table(rows: list[list[str]]) -> Iterator[str]:
    rows = [row for row in rows if any(row)]
    if not rows:
        return
    width = max(len(row) for row in rows)
    for index, row in enumerate(rows):
        cells = [" ".join(cell.split()).replace("|", "\\|") for cell in row] + [""] * (width - len(row))
        yield "| " + " | ".join(cells) + " |"
        if index == 0:
            yield "|" + " --- |" * width
    yield ""


def _table_rows(table: ElementTree.Element) -> list[list[str]]:
    return [
        [_inline_text(cell) for cell in row if _local(cell.tag) == "tc"] for row in table if _local(row.tag) == "tr"
    ]


def _word_prefix(paragraph: ElementTree.Element) -> str:
    properties = next((child for child in paragraph if _local(child.tag) == "pPr"), None)
    for child in properties if properties is not None else ():
        name = _local(child.tag)
        if name == "pStyle":
            style = next((value for key, value in child.attrib.items() if _local(key) == "val"), "").lower()
            if style == "title":
                return "# "
            if match := re.fullmatch(r"heading(\d)", style):
                return "#" * min(int(match.group(1)), 6) + " "
        elif name == "numPr":
            return "- "
    return ""


def _write_blocks(elements: Iterable[ElementTree.Element], sink: _TextSink, *, word: bool) -> bool:
    for element in elements:
        name = _local(element.tag)
        if name in _SKIPPED:
            continue
        if name == "p":
            text = _inline_text(element).strip()
            if text and not sink.add((_word_prefix(element) if word else "") + text):
                return False
        elif name == "tbl":
            if not all(sink.add(line) for line in _markdown_table(_table_rows(element))):
                return False
        elif not _write_blocks(element, sink, word=word):
            return False
    return True


def _docx_text(archive: _Archive, sink: _TextSink) -> None:
    for block in archive.iter_at_depth(_main_part(archive, "word/document.xml"), 2):
        if not _write_blocks([block], sink, word=True):
            return


def _pptx_text(archive: _Archive, sink: _TextSink) -> None:
    presentation = _main_part(archive, "ppt/presentation.xml")
    targets = {rid: member for rid, _, member in _relationships(archive, presentation)}
    slide_ids = (_relationship_id(e) for e in archive.parse(presentation).iter() if _local(e.tag) == "sldId")
    slides = [targets[rid] for rid in slide_ids if rid in targets and archive.has(targets[rid])]
    for number, member in enumerate(slides, start=1):
        if not sink.add(f"## Slide {number}") or not _write_blocks([archive.parse(member)], sink, word=False):
            return
        sink.add("")


@dataclass(frozen=True)
class _Workbook:
    shared: list[str]
    date_styles: frozenset[int]
    date1904: bool


def _is_date_format(code: str) -> bool:
    if len(code) > _MAX_NUMBER_FORMAT_CHARS:
        return False
    bare = re.sub(r'"[^"]*"?|\[[^\]]*\]?|[\\_*].', "", code).lower()
    return re.search(r"[dyhs]", bare) is not None


def _date_styles(archive: _Archive, styles: str | None) -> frozenset[int]:
    if styles is None or not archive.has(styles):
        return frozenset()
    root = archive.parse(styles)
    custom = {e.get("numFmtId"): e.get("formatCode") or "" for e in root.iter() if _local(e.tag) == "numFmt"}
    custom_dates = {format_id: _is_date_format(code) for format_id, code in custom.items()}
    cell_formats = next((child for child in root if _local(child.tag) == "cellXfs"), None)
    dates = set()
    for index, cell_format in enumerate(cell_formats if cell_formats is not None else ()):
        format_id = cell_format.get("numFmtId") or "0"
        if custom_dates.get(format_id, format_id in _BUILTIN_DATE_FORMATS):
            dates.add(index)
    return frozenset(dates)


def _serial_date(value: str, date1904: bool) -> str:
    try:
        serial = float(value)
        moment = (_EPOCH_1904 if date1904 else _EPOCH_1900) + timedelta(seconds=round(serial * 86_400))
    except (ValueError, OverflowError):
        return value
    if serial.is_integer():
        return moment.date().isoformat()
    if 0 <= serial < 1:
        return moment.time().isoformat()
    return moment.isoformat(sep=" ")


def _cell_value(cell: ElementTree.Element, book: _Workbook, limit: int, cut: str = "text") -> str:
    limit = max(0, limit)
    kind = cell.get("t")
    if kind == "inlineStr":
        inline = next((child for child in cell if _local(child.tag) == "is"), None)
        return "" if inline is None else _inline_text(inline, limit, cut)
    value = next((child.text or "" for child in cell if _local(child.tag) == "v"), "")
    style = cell.get("s") or ""
    if kind == "s":
        value = book.shared[int(value)] if value.isdecimal() and int(value) < len(book.shared) else ""
    elif kind == "b":
        value = {"0": "FALSE", "1": "TRUE"}.get(value, value)
    elif value and kind in (None, "n") and style.isdecimal() and int(style) in book.date_styles:
        value = _serial_date(value, book.date1904)
    if len(value) > limit:
        _note_cut(cut)
        return value[:limit] if kind in ("s", "str") else ""
    return value


def _column_index(reference: str | None, default: int) -> int:
    letters = re.match(r"[A-Za-z]{1,3}", reference or "")
    if letters is None:
        return default
    index = 0
    for letter in letters.group().upper():
        index = index * 26 + ord(letter) - ord("A") + 1
    return index - 1


def _shared_strings(archive: _Archive, member: str) -> list[str]:
    shared: list[str] = []
    size = 0
    for item in archive.iter_at_depth(member, 1):
        text = _inline_text(item, _MAX_TEXT_BYTES - size)
        size += _HELD_OBJECT_BYTES + len(text)
        if size > _MAX_TEXT_BYTES:
            _note_cut("workbook")
            break
        shared.append(text)
    return shared


def _sheet_rows(archive: _Archive, member: str, book: _Workbook) -> list[list[str]]:
    rows: list[list[str]] = []
    size = 0
    for row in archive.iter_at_depth(member, 2):
        if _local(row.tag) != "row":
            continue
        cells: list[str] = []
        size += _HELD_OBJECT_BYTES
        for cell in row:
            if _local(cell.tag) != "c":
                continue
            column = _column_index(cell.get("r"), len(cells))
            value = _cell_value(cell, book, _MAX_TEXT_BYTES - size, "workbook")
            if not value or column >= _MAX_SHEET_COLUMNS:
                continue
            size += max(0, column + 1 - len(cells)) * _CELL_SLOT_BYTES + len(value)
            if size > _MAX_TEXT_BYTES:
                _note_cut("workbook")
                break
            if column >= len(cells):
                cells.extend([""] * (column - len(cells) + 1))
            cells[column] = value
        if not cells:
            size -= _HELD_OBJECT_BYTES
            continue
        if size > _MAX_TEXT_BYTES:
            _note_cut("workbook")
            break
        rows.append(cells)
    return rows


def _xlsx_text(archive: _Archive, sink: _TextSink) -> None:
    workbook = _main_part(archive, "xl/workbook.xml")
    relationships = _relationships(archive, workbook)
    targets = {rid: member for rid, _, member in relationships}
    parts = {kind.rpartition("/")[2]: member for _, kind, member in relationships}
    strings = parts.get("sharedStrings")
    root = archive.parse(workbook)
    properties = next((e for e in root if _local(e.tag) == "workbookPr"), None)
    book = _Workbook(
        shared=_shared_strings(archive, strings) if strings and archive.has(strings) else [],
        date_styles=_date_styles(archive, parts.get("styles")),
        date1904=properties is not None and properties.get("date1904") in ("1", "true"),
    )
    for sheet in root.iter():
        member = targets.get(_relationship_id(sheet) or "") if _local(sheet.tag) == "sheet" else None
        if member is None or not archive.has(member):
            continue
        rows = _sheet_rows(archive, member, book)
        if not sink.add(f"## {sheet.get('name') or 'Sheet'}") or not all(
            sink.add(line) for line in _markdown_table(rows)
        ):
            return


_OFFICE_READERS: dict[str, Callable[[_Archive, _TextSink], None]] = {
    ".docx": _docx_text,
    ".docm": _docx_text,
    ".pptx": _pptx_text,
    ".pptm": _pptx_text,
    ".xlsx": _xlsx_text,
    ".xlsm": _xlsx_text,
}


class _HTMLText(HTMLParser):
    _HIDDEN = frozenset({"script", "style", "noscript", "template"})
    _BLOCKS = frozenset(
        {
            "address", "article", "aside", "blockquote", "br", "dd", "div", "dl", "dt", "figcaption",
            "footer", "header", "hr", "main", "nav", "ol", "p", "pre", "section", "table", "title", "ul",
        }
    )  # fmt: skip
    _OPENERS = {"li": "\n- ", "tr": "\n|", "td": " ", "th": " "} | {f"h{n}": "\n" + "#" * n + " " for n in range(1, 7)}
    _CLOSERS = {"td": " |", "th": " |"}
    _VOID = frozenset(
        {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
    )
    _CHROME = frozenset({"nav", "aside", "dialog"})
    _PAGE_CHROME = frozenset({"header", "footer"})
    _CHROME_ROLES = frozenset(
        {"navigation", "banner", "contentinfo", "complementary", "search", "dialog", "alertdialog"}
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._everything: list[str] = []
        self._content: list[str] = []
        self._main: list[str] = []
        self._articles: list[str] = []
        self._open: Counter[str] = Counter()
        self._regions: dict[str, list[tuple[int, str]]] = {}
        self._kinds: Counter[str] = Counter()
        self._hidden = 0
        self._preformatted = 0

    def _within(self, kind: str) -> bool:
        return self._kinds[kind] > 0

    def _append(self, text: str) -> None:
        self._everything.append(text)
        if self._within("chrome"):
            return
        self._content.append(text)
        if self._within("main"):
            self._main.append(text)
        if self._within("article"):
            self._articles.append(text)

    def _region_kind(self, tag: str, attrs: list[tuple[str, str | None]]) -> str | None:
        attributes = dict(attrs)
        role = (attributes.get("role") or "").lower()
        if "hidden" in attributes or attributes.get("aria-hidden") == "true":
            return "chrome"
        if tag == "main" or role == "main":
            return "main"
        if tag == "article" or role == "article":
            return "article"
        if tag in self._CHROME or role in self._CHROME_ROLES:
            return "chrome"
        if tag in self._PAGE_CHROME and not (self._within("main") or self._within("article")):
            return "chrome"
        return None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in self._VOID:
            self._open[tag] += 1
            if kind := self._region_kind(tag, attrs):
                self._regions.setdefault(tag, []).append((self._open[tag], kind))
                self._kinds[kind] += 1
        if tag == "pre":
            self._preformatted += 1
        if tag in self._HIDDEN:
            self._hidden += 1
        elif tag in self._OPENERS:
            self._append(self._OPENERS[tag])
        elif tag in self._BLOCKS:
            self._append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "pre":
            self._preformatted = max(0, self._preformatted - 1)
        if tag in self._HIDDEN:
            self._hidden = max(0, self._hidden - 1)
        elif tag in self._CLOSERS:
            self._append(self._CLOSERS[tag])
        elif tag in self._BLOCKS or tag in self._OPENERS:
            self._append("\n")
        if self._open[tag] > 0:
            self._open[tag] -= 1
            regions = self._regions.get(tag)
            while regions and regions[-1][0] > self._open[tag]:
                self._kinds[regions.pop()[1]] -= 1

    def handle_data(self, data: str) -> None:
        if not self._hidden:
            self._append(data if self._preformatted else " ".join(data.splitlines()))

    def text(self) -> str:
        return _render_html_text(self._everything)

    def main_text(self) -> str:
        content = _render_html_text(self._content)
        marked = max(_render_html_text(self._main), _render_html_text(self._articles), key=len)
        if marked and len(marked) >= _MAIN_CONTENT_SHARE * len(content):
            return marked
        everything = self.text()
        return content if len(content) >= _MAIN_CONTENT_SHARE * len(everything) else everything


def _render_html_text(parts: list[str]) -> str:
    lines: list[str] = []
    marker = ""
    for raw in "".join(parts).splitlines():
        line = " ".join(raw.split())
        if line == "-" or (line and set(line) == {"#"}):
            marker = line + " "
        elif line:
            lines.append(marker + line)
            marker = ""
    return "\n".join(lines)


def html_main_text(html: str) -> str:
    parser = _HTMLText()
    parser.feed(html)
    parser.close()
    return parser.main_text()


def _decode_text(data: bytes, *, lenient: bool) -> str | None:
    head = data[:_MAX_TEXT_INPUT_BYTES]
    final = len(data) <= _MAX_TEXT_INPUT_BYTES
    if head.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return codecs.getincrementaldecoder("utf-16")(errors="replace").decode(head, final=final)
    if b"\x00" in head[:8192]:
        return None
    try:
        return codecs.getincrementaldecoder("utf-8-sig")().decode(head, final=final)
    except UnicodeDecodeError:
        return head.decode("cp1252", errors="replace") if lenient else None


def _extract_sync(data: bytes, extension: str) -> ExtractionResult:
    sink = _TextSink()
    _CUT.limit = None
    try:
        if extension == ".pdf":
            pdf = extract_bounded_pdf_text_sync(
                data, max_pages=_MAX_PDF_PAGES, max_text_bytes=_MAX_TEXT_BYTES, past_max_pages="truncate"
            )
            sink.add(pdf.text.replace("\r\n", "\n"))
            if pdf.truncated:
                _note_cut("pages" if pdf.past_pages else "text")
        elif reader := _OFFICE_READERS.get(extension):
            reader(_Archive(data), sink)
        else:
            text = _decode_text(data, lenient=extension in _TEXT_EXTENSIONS or extension in _HTML_EXTENSIONS)
            if text is None:
                return ExtractionResult("", False, f"unsupported format {extension}")
            if len(data) > _MAX_TEXT_INPUT_BYTES:
                _note_cut()
            if extension in _HTML_EXTENSIONS:
                parser = _HTMLText()
                parser.feed(text)
                parser.close()
                text = parser.text()
            sink.add(text)
    except _ExtractionTooLarge:
        return ExtractionResult("", False, "document inflates past the extraction limit")
    except _DoctypeDeclared:
        return ExtractionResult("", False, "document declares a DTD, which an Office file may not")
    except Exception as exc:  # noqa: BLE001 - surface as a failed extraction, not a 500
        logger.warning("text extraction failed for %s: %s", extension, exc)
        return ExtractionResult("", False, f"extraction error: {type(exc).__name__}")

    if sink.full:
        _note_cut()
    limit = getattr(_CUT, "limit", None)
    text = sink.text()
    if not text and limit is None:
        return ExtractionResult("", False, "no extractable text")
    if not text:
        return ExtractionResult("", False, "truncated", limit)
    return ExtractionResult(text, True, "truncated" if limit else "ok", limit)


def extract_text_sync(data: bytes, mime_type: str, filename: str | None) -> ExtractionResult:
    return _extract_sync(data, _resolve_extension(mime_type, filename))


async def extract_text_from_file(data: bytes, mime_type: str, filename: str | None) -> ExtractionResult:
    return await asyncio.to_thread(extract_text_sync, data, mime_type, filename)


def _append_text_with_byte_limit(parts: list[str], value: str, remaining: int) -> tuple[int, bool]:
    encoded = value.encode("utf-8")
    if len(encoded) <= remaining:
        parts.append(value)
        return remaining - len(encoded), False
    parts.append(encoded[:remaining].decode("utf-8", errors="ignore"))
    return 0, True


def extract_bounded_pdf_text_sync(
    data: bytes,
    *,
    max_pages: int,
    max_text_bytes: int,
    past_max_pages: Literal["refuse", "truncate"] = "refuse",
) -> BoundedPDFExtractionResult:
    if max_pages <= 0 or max_text_bytes <= 0:
        raise ValueError("PDF extraction limits must be positive")

    try:
        import pypdfium2 as pdfium
    except ImportError:
        return BoundedPDFExtractionResult("", False)

    with _PDFIUM_LOCK:
        pdf = pdfium.PdfDocument(data)
        try:
            if len(pdf) > max_pages and past_max_pages == "refuse":
                return BoundedPDFExtractionResult("", False)

            total = len(pdf)
            pages = min(total, max_pages)
            parts: list[str] = []
            remaining = max_text_bytes
            truncated = pages < total
            text_cut = False
            for index in range(pages):
                page = pdf[index]
                try:
                    text_page = page.get_textpage()
                    try:
                        page_text = text_page.get_text_range().strip()
                    finally:
                        text_page.close()
                finally:
                    page.close()
                if not page_text:
                    continue
                if remaining == 0:
                    truncated = text_cut = True
                    break
                prefix = "\n\n" if parts else ""
                remaining, prefix_truncated = _append_text_with_byte_limit(parts, prefix, remaining)
                if prefix_truncated or remaining == 0:
                    truncated = text_cut = True
                    break
                remaining, page_truncated = _append_text_with_byte_limit(parts, page_text, remaining)
                if page_truncated:
                    truncated = text_cut = True
                    break
        finally:
            pdf.close()

    text = "".join(parts).strip()
    past_pages = pages < total
    if not text:
        return BoundedPDFExtractionResult("", False, past_pages, past_pages)
    return BoundedPDFExtractionResult(text, True, truncated, past_pages and not text_cut)


def _rasterize_sync(data: bytes, max_pages: int) -> list[tuple[int, bytes]]:
    try:
        import pypdfium2 as pdfium
    except ImportError:
        logger.warning("pypdfium2 not installed; cannot rasterize scanned PDF")
        return []

    images: list[tuple[int, bytes]] = []
    with _PDFIUM_LOCK:
        pdf = pdfium.PdfDocument(data)
        try:
            for index in range(min(len(pdf), max_pages)):
                page = pdf[index]
                try:
                    width, height = page.get_size()
                    scale = _raster_scale(width, height)
                    if scale == 0:
                        logger.warning("PDF page %d has no area to draw; skipped", index + 1)
                        continue
                    bitmap = page.render(scale=scale)
                    pil_image = bitmap.to_pil()
                    buffer = io.BytesIO()
                    pil_image.save(buffer, format="PNG")
                    images.append((index + 1, buffer.getvalue()))
                finally:
                    page.close()
        finally:
            pdf.close()
    return images


def _raster_scale(width: float, height: float) -> float:
    """A render allocates its whole bitmap at the scale given, so a page the document declares large is
    drawn smaller. 0 for a page with no area to draw.
    """
    pixels = width * height
    if pixels <= 0:
        return 0.0
    return min(_RASTER_SCALE, math.sqrt(_MAX_RENDER_PIXELS / pixels), _MAX_RENDER_SIDE / max(width, height))


async def rasterize_pdf(data: bytes, max_pages: int = 10) -> list[tuple[int, bytes]]:
    """Each page's number from 1 with its image, so a page skipped here does not shift the others."""
    return await asyncio.to_thread(_rasterize_sync, data, max_pages)


def _ocr_sync(image_data: bytes) -> str:
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        logger.warning("rapidocr_onnxruntime not installed; OCR unavailable")
        return ""

    import numpy as np
    from PIL import Image

    image = Image.open(io.BytesIO(image_data)).convert("RGB")
    result, _ = RapidOCR()(np.asarray(image))
    if not result:
        return ""
    return "\n".join(str(line[1]) for line in result).strip()


async def ocr_image(image_data: bytes) -> str:
    return await asyncio.to_thread(_ocr_sync, image_data)


_MAX_PDF_ESTIMATE_PAGES = 600
_MAX_PDF_OBJSTM_BYTES = 16 * 1024 * 1024
_MAX_PDF_TREE_DEPTH = 64

_PDF_NAME_ESCAPE_RE = re.compile(rb"#([0-9A-Fa-f]{2})")
_PDF_COMMENT_RE = re.compile(rb"%[^\r\n]*")
_PDF_OBJ_HEADER_RE = re.compile(rb"(?:^|[\r\n\s])(\d+)\s+\d+\s+obj(?=[\r\n\s<\[/\(\%])")
_PDF_LENGTH_RE = re.compile(rb"/Length\s+(\d+)(?!\s+\d+\s+R)")
_PDF_ROOT_RE = re.compile(rb"/Root\s+(\d+)\s+\d+\s+R")
_PDF_PAGES_REF_RE = re.compile(rb"/Pages\s+(\d+)\s+\d+\s+R")
_PDF_TYPE_PAGES_RE = re.compile(rb"/Type\s*/Pages(?![A-Za-z0-9_])")
_PDF_TYPE_PAGE_RE = re.compile(rb"/Type\s*/Page(?![A-Za-z0-9_])")
_PDF_TYPE_OBJSTM_RE = re.compile(rb"/Type\s*/ObjStm(?![A-Za-z0-9_])")
_PDF_KIDS_INLINE_RE = re.compile(rb"/Kids\s*\[")
_PDF_KIDS_REF_RE = re.compile(rb"/Kids\s+(\d+)\s+\d+\s+R")
_PDF_REF_RE = re.compile(rb"(\d+)\s+\d+\s+R")
_PDF_OBJSTM_N_RE = re.compile(rb"/N\s+(\d+)")
_PDF_OBJSTM_FIRST_RE = re.compile(rb"/First\s+(\d+)")
_PDF_FILTER_RE = re.compile(rb"/Filter\s*(\[[^\]]*\]|/[A-Za-z0-9_#]+)")
_PDF_DECODE_PARMS_RE = re.compile(rb"/DecodeParms(?![A-Za-z0-9_])")


def _clean_pdf_dict(raw: bytes) -> bytes:
    without_comments = _PDF_COMMENT_RE.sub(b"", raw)
    return _PDF_NAME_ESCAPE_RE.sub(lambda m: bytes([int(m.group(1), 16)]), without_comments)


def _unpack_objstm(
    dict_bytes: bytes,
    stream_bytes: bytes,
    objects: dict[int, bytes],
    remaining_budget: int,
) -> int | None:
    cleaned = _clean_pdf_dict(dict_bytes)
    if _PDF_DECODE_PARMS_RE.search(cleaned):
        return None
    filter_match = _PDF_FILTER_RE.search(cleaned)
    if filter_match is not None:
        names = re.findall(rb"/[A-Za-z0-9_]+", filter_match.group(1))
        if names != [b"/FlateDecode"]:
            return None
        decompressor = zlib.decompressobj()
        try:
            unpacked = decompressor.decompress(stream_bytes, remaining_budget + 1)
            unpacked += decompressor.flush()
        except zlib.error:
            return None
    else:
        unpacked = stream_bytes

    if len(unpacked) > remaining_budget:
        return None
    n_match = _PDF_OBJSTM_N_RE.search(cleaned)
    first_match = _PDF_OBJSTM_FIRST_RE.search(cleaned)
    if n_match is None or first_match is None:
        return None
    count = int(n_match.group(1))
    first = int(first_match.group(1))
    if count < 0 or first < 0 or first > len(unpacked):
        return None
    header_tokens = unpacked[:first].split()
    if len(header_tokens) < count * 2:
        return None
    pairs: list[tuple[int, int]] = []
    try:
        for i in range(count):
            obj_num = int(header_tokens[2 * i])
            offset = int(header_tokens[2 * i + 1])
            pairs.append((obj_num, offset))
    except ValueError:
        return None
    for idx, (obj_num, offset) in enumerate(pairs):
        start = first + offset
        end = first + pairs[idx + 1][1] if idx + 1 < len(pairs) else len(unpacked)
        if start < first or end < start or end > len(unpacked):
            return None
        objects[obj_num] = unpacked[start:end]
    return remaining_budget - len(unpacked)


def _collect_pdf_objects(data: bytes) -> tuple[dict[int, bytes], int] | None:
    """Index indirect objects and resolve the active /Root reference without trusting /Count."""
    objects: dict[int, bytes] = {}
    root_num: int | None = None
    remaining_budget = _MAX_PDF_OBJSTM_BYTES
    pos = 0
    length = len(data)

    while pos < length:
        match = _PDF_OBJ_HEADER_RE.search(data, pos)
        if match is None:
            for root_match in _PDF_ROOT_RE.finditer(_clean_pdf_dict(data[pos:])):
                root_num = int(root_match.group(1))
            break
        # Check non-stream trailer bytes between the previous object and this one for /Root.
        if match.start() > pos:
            for root_match in _PDF_ROOT_RE.finditer(_clean_pdf_dict(data[pos : match.start()])):
                root_num = int(root_match.group(1))
        obj_num = int(match.group(1))
        body_start = match.end()
        endobj_pos = data.find(b"endobj", body_start)
        if endobj_pos == -1:
            return None

        stream_pos = data.find(b"stream", body_start, endobj_pos)
        is_stream = False
        stream_data_start = -1
        if stream_pos != -1 and data[body_start:stream_pos].rstrip(b" \t\r\n").endswith(b">>"):
            after = stream_pos + 6
            if data[after : after + 2] == b"\r\n":
                is_stream = True
                stream_data_start = after + 2
            elif data[after : after + 1] in (b"\n", b"\r"):
                is_stream = True
                stream_data_start = after + 1

        if is_stream:
            dict_bytes = data[body_start:stream_pos]
            cleaned_dict = _clean_pdf_dict(dict_bytes)
            for root_match in _PDF_ROOT_RE.finditer(cleaned_dict):
                root_num = int(root_match.group(1))

            stream_end = -1
            len_match = _PDF_LENGTH_RE.search(cleaned_dict)
            if len_match is not None:
                declared_len = int(len_match.group(1))
                candidate = stream_data_start + declared_len
                if candidate <= length and data[candidate : candidate + 32].lstrip(b" \t\r\n").startswith(b"endstream"):
                    stream_end = candidate
            if stream_end == -1:
                stream_end = data.find(b"endstream", stream_data_start)
                if stream_end == -1:
                    return None

            after_endstream = data.find(b"endstream", stream_end)
            if after_endstream == -1:
                return None
            next_endobj = data.find(b"endobj", after_endstream + 9)
            if next_endobj == -1:
                return None

            objects[obj_num] = dict_bytes
            if _PDF_TYPE_OBJSTM_RE.search(cleaned_dict):
                updated_budget = _unpack_objstm(
                    dict_bytes,
                    data[stream_data_start:stream_end],
                    objects,
                    remaining_budget,
                )
                if updated_budget is None:
                    return None
                remaining_budget = updated_budget
            pos = next_endobj + 6
        else:
            objects[obj_num] = data[body_start:endobj_pos]
            pos = endobj_pos + 6

    if root_num is None:
        return None
    return objects, root_num


def _extract_array_bytes(raw: bytes, open_bracket_pos: int) -> bytes | None:
    depth = 0
    for i in range(open_bracket_pos, len(raw)):
        ch = raw[i]
        if ch == 91:  # '['
            depth += 1
        elif ch == 93:  # ']'
            depth -= 1
            if depth == 0:
                return raw[open_bracket_pos + 1 : i]
    return None


def _walk_pdf_page_tree(objects: dict[int, bytes], root_num: int, max_pages: int) -> int | None:
    catalog_raw = objects.get(root_num)
    if catalog_raw is None:
        return None
    pages_match = _PDF_PAGES_REF_RE.search(_clean_pdf_dict(catalog_raw))
    if pages_match is None:
        return None
    root_pages = int(pages_match.group(1))
    visited: set[int] = set()
    page_count = 0

    def _walk(node_num: int, depth: int) -> bool:
        nonlocal page_count
        if depth > _MAX_PDF_TREE_DEPTH or node_num in visited:
            return False
        visited.add(node_num)
        raw = objects.get(node_num)
        if raw is None:
            return False
        cleaned = _clean_pdf_dict(raw)
        if not _PDF_TYPE_PAGES_RE.search(cleaned):
            return False
        inline_match = _PDF_KIDS_INLINE_RE.search(cleaned)
        if inline_match is not None:
            kids_bytes = _extract_array_bytes(cleaned, inline_match.end() - 1)
        else:
            ref_match = _PDF_KIDS_REF_RE.search(cleaned)
            if ref_match is None:
                return False
            kids_raw = objects.get(int(ref_match.group(1)))
            if kids_raw is None:
                return False
            kids_cleaned = _clean_pdf_dict(kids_raw)
            bracket = kids_cleaned.find(b"[")
            kids_bytes = _extract_array_bytes(kids_cleaned, bracket) if bracket != -1 else None
        if kids_bytes is None:
            return False

        for ref in _PDF_REF_RE.finditer(kids_bytes):
            child_num = int(ref.group(1))
            child_raw = objects.get(child_num)
            if child_raw is None:
                return False
            child_cleaned = _clean_pdf_dict(child_raw)
            if _PDF_TYPE_PAGES_RE.search(child_cleaned):
                if not _walk(child_num, depth + 1):
                    return False
            elif _PDF_TYPE_PAGE_RE.search(child_cleaned):
                page_count += 1
                if page_count > max_pages:
                    return False
            else:
                return False
        return True

    if not _walk(root_pages, 0) or page_count <= 0:
        return None
    return page_count


def pdf_page_and_text_chars(data: bytes, *, max_pages: int = _MAX_PDF_ESTIMATE_PAGES) -> tuple[int, int] | None:
    """Return ``(page_count, text_chars)`` for an unencrypted PDF, or ``None`` to fail closed.

    Walks ``/Pages`` ``/Kids`` independently of ``/Count`` because PDFium trusts ``/Count`` and
    would under-count a PDF whose ``/Count`` is smaller than its page tree.
    """
    if not data or b"%PDF-" not in data[:1024]:
        return None
    parsed = _collect_pdf_objects(data)
    if parsed is None:
        return None
    objects, root_num = parsed
    walked_pages = _walk_pdf_page_tree(objects, root_num, max_pages)
    if walked_pages is None:
        return None

    try:
        import pypdfium2 as pdfium
        import pypdfium2.raw as pdfium_c
    except ImportError:
        return None

    with _PDFIUM_LOCK:
        try:
            pdf = pdfium.PdfDocument(data)
        except Exception:
            return None
        try:
            if pdfium_c.FPDF_GetSecurityHandlerRevision(pdf.raw) != -1:
                return None
            pdfium_pages = len(pdf)
            if pdfium_pages != walked_pages:
                return None
            text_chars = 0
            for index in range(pdfium_pages):
                page = pdf[index]
                try:
                    text_page = page.get_textpage()
                    try:
                        count = text_page.count_chars()
                        if count < 0:
                            return None
                        text_chars += count
                    finally:
                        text_page.close()
                finally:
                    page.close()
        except Exception:
            return None
        finally:
            pdf.close()

    return pdfium_pages, text_chars
