# Purpose: Clean-licence document parsers (TXT, Markdown, HTML, DOCX, PDF)
#          with stdlib fallbacks and strict permissive-only PDF optional deps.
# Architectural layer: python/geomem (geomem.extract).
# Created: 2026-12-07.

"""Clean-licence document parsers (`geomem.extract.parsers`).

Supported formats:
- Plain text (`.txt`)
- Markdown (`.md`, `.markdown`) with ATX heading extraction
- HTML (`.html`, `.htm`) via optional `beautifulsoup4` or stdlib `html.parser`
- DOCX (`.docx`) via optional `python-docx` or stdlib `zipfile` + OpenXML
  `word/document.xml` parser
- PDF (`.pdf`) via optional permissive `pypdfium2` or `pypdf` only
"""

from __future__ import annotations

import hashlib
import io
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Union


@dataclass(frozen=True)
class Heading:
    """One extracted document heading with level (1-6) and UTF-8 byte offset."""

    level: int
    text: str
    byte_offset: int


@dataclass(frozen=True)
class ParsedDocument:
    """Normalized clean-text parse output with raw-input SHA-256 digest."""

    source_uri: str
    format: str
    text: str
    sha256: str
    byte_length: int
    parser_name: str
    headings: tuple[Heading, ...] = field(default_factory=tuple)


def _to_bytes_and_str(raw: Union[str, bytes, Path]) -> tuple[bytes, str, str]:
    if isinstance(raw, Path):
        data = raw.read_bytes()
        return data, data.decode("utf-8", errors="replace"), str(raw)
    if isinstance(raw, bytes):
        return raw, raw.decode("utf-8", errors="replace"), ""
    data = raw.encode("utf-8")
    return data, raw, ""


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_text(raw: Union[str, bytes, Path], source_uri: str = "") -> ParsedDocument:
    """Parse plain UTF-8 text."""
    data, text, inferred_uri = _to_bytes_and_str(raw)
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return ParsedDocument(
        source_uri=source_uri or inferred_uri,
        format="txt",
        text=normalized,
        sha256=_sha256_hex(data),
        byte_length=len(normalized.encode("utf-8")),
        parser_name="stdlib:text",
    )


_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def parse_markdown(raw: Union[str, bytes, Path], source_uri: str = "") -> ParsedDocument:
    """Parse Markdown text and extract ATX headings (`#` .. `######`)."""
    data, text, inferred_uri = _to_bytes_and_str(raw)
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    headings: list[Heading] = []
    byte_pos = 0
    in_fence = False
    for line in normalized.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
        elif not in_fence:
            m = _MD_HEADING_RE.match(stripped)
            if m:
                headings.append(
                    Heading(
                        level=len(m.group(1)),
                        text=m.group(2).strip(),
                        byte_offset=byte_pos,
                    )
                )
        byte_pos += len(line.encode("utf-8"))
    return ParsedDocument(
        source_uri=source_uri or inferred_uri,
        format="md",
        text=normalized,
        sha256=_sha256_hex(data),
        byte_length=len(normalized.encode("utf-8")),
        parser_name="stdlib:markdown",
        headings=tuple(headings),
    )


class _StdlibHTMLTextExtractor(HTMLParser):
    _SKIP_TAGS = {"script", "style", "noscript", "template"}
    _BLOCK_TAGS = {"p", "div", "li", "tr", "br", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._heading_level: int = 0
        self._heading_buf: list[str] = []
        self._chunks: list[str] = []
        self.headings: list[tuple[int, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if len(t) == 2 and t[0] == "h" and t[1] in "123456":
            self._heading_level = int(t[1])
            self._heading_buf = []
        if t in self._BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if len(t) == 2 and t[0] == "h" and t[1] in "123456" and self._heading_level:
            heading_text = re.sub(r"\s+", " ", "".join(self._heading_buf)).strip()
            if heading_text:
                self.headings.append((self._heading_level, heading_text))
            self._heading_level = 0
            self._heading_buf = []
        if t in self._BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._heading_level:
            self._heading_buf.append(data)
        self._chunks.append(data)

    def get_text(self) -> str:
        raw = "".join(self._chunks)
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


def parse_html(raw: Union[str, bytes, Path], source_uri: str = "") -> ParsedDocument:
    """Parse HTML into clean text and headings using `beautifulsoup4` or stdlib `html.parser`."""
    data, html_str, inferred_uri = _to_bytes_and_str(raw)
    headings_raw: list[tuple[int, str]] = []
    parser_name = "stdlib:html.parser"
    try:
        from bs4 import BeautifulSoup  # type: ignore[import-not-found]

        soup = BeautifulSoup(html_str, "html.parser")
        for tag in soup(["script", "style", "noscript", "template"]):
            tag.decompose()
        for h_tag in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6"]):
            txt = re.sub(r"\s+", " ", h_tag.get_text(" ", strip=True))
            if txt:
                headings_raw.append((int(h_tag.name[1]), txt))
        lines = [
            re.sub(r"[ \t]+", " ", line).strip()
            for line in soup.get_text("\n").splitlines()
        ]
        clean_text = "\n".join(line for line in lines if line)
        parser_name = "bs4:html.parser"
    except ImportError:
        extractor = _StdlibHTMLTextExtractor()
        extractor.feed(html_str)
        extractor.close()
        clean_text = extractor.get_text()
        headings_raw = extractor.headings

    headings: list[Heading] = []
    search_from = 0
    for level, htxt in headings_raw:
        pos = clean_text.find(htxt, search_from)
        byte_off = len(clean_text[:pos].encode("utf-8")) if pos >= 0 else 0
        if pos >= 0:
            search_from = pos + len(htxt)
        headings.append(Heading(level=level, text=htxt, byte_offset=byte_off))

    return ParsedDocument(
        source_uri=source_uri or inferred_uri,
        format="html",
        text=clean_text,
        sha256=_sha256_hex(data),
        byte_length=len(clean_text.encode("utf-8")),
        parser_name=parser_name,
        headings=tuple(headings),
    )


_WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _parse_docx_stdlib(raw_bytes: bytes) -> tuple[str, list[tuple[int, str]]]:
    """Parse real OpenXML `.docx` archives via stdlib `zipfile` + `xml.etree`."""
    paragraphs: list[str] = []
    headings: list[tuple[int, str]] = []
    with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError("invalid DOCX archive: missing word/document.xml")
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    for p_el in root.iter(f"{_WORD_NS}p"):
        texts = [t.text for t in p_el.iter(f"{_WORD_NS}t") if t.text]
        para = "".join(texts).strip()
        if not para:
            continue
        paragraphs.append(para)
        p_pr = p_el.find(f"{_WORD_NS}pPr")
        if p_pr is not None:
            p_style = p_pr.find(f"{_WORD_NS}pStyle")
            if p_style is not None:
                val = p_style.attrib.get(f"{_WORD_NS}val", "")
                m = re.match(r"Heading(\d)", val, re.IGNORECASE)
                if m:
                    headings.append((int(m.group(1)), para))
    return "\n".join(paragraphs), headings


def parse_docx(
    path_or_bytes: Union[str, Path, bytes],
    source_uri: str = "",
) -> ParsedDocument:
    """Parse a `.docx` file using optional `python-docx` or stdlib OpenXML fallback."""
    if isinstance(path_or_bytes, (str, Path)):
        p = Path(path_or_bytes)
        raw_bytes = p.read_bytes()
        inferred_uri = str(p)
    else:
        raw_bytes = path_or_bytes
        inferred_uri = ""

    headings_raw: list[tuple[int, str]] = []
    parser_name = "stdlib:docx-openxml"
    try:
        import docx  # type: ignore[import-not-found]

        doc = docx.Document(io.BytesIO(raw_bytes))
        paras: list[str] = []
        for para in doc.paragraphs:
            txt = para.text.strip()
            if not txt:
                continue
            paras.append(txt)
            style_name = (para.style.name if para.style is not None else "") or ""
            m = re.match(r"Heading\s*(\d)", style_name, re.IGNORECASE)
            if m:
                headings_raw.append((int(m.group(1)), txt))
        clean_text = "\n".join(paras)
        parser_name = "python-docx"
    except ImportError:
        clean_text, headings_raw = _parse_docx_stdlib(raw_bytes)

    headings: list[Heading] = []
    search_from = 0
    for level, htxt in headings_raw:
        pos = clean_text.find(htxt, search_from)
        byte_off = len(clean_text[:pos].encode("utf-8")) if pos >= 0 else 0
        if pos >= 0:
            search_from = pos + len(htxt)
        headings.append(Heading(level=level, text=htxt, byte_offset=byte_off))

    return ParsedDocument(
        source_uri=source_uri or inferred_uri,
        format="docx",
        text=clean_text,
        sha256=_sha256_hex(raw_bytes),
        byte_length=len(clean_text.encode("utf-8")),
        parser_name=parser_name,
        headings=tuple(headings),
    )


def parse_pdf(
    path_or_bytes: Union[str, Path, bytes],
    source_uri: str = "",
) -> ParsedDocument:
    """Parse a PDF using permissive optional `pypdfium2` or `pypdf` only."""
    if isinstance(path_or_bytes, (str, Path)):
        p = Path(path_or_bytes)
        raw_bytes = p.read_bytes()
        inferred_uri = str(p)
    else:
        raw_bytes = path_or_bytes
        inferred_uri = ""

    try:
        import pypdfium2 as pdfium  # type: ignore[import-not-found]

        doc = pdfium.PdfDocument(raw_bytes)
        pages = []
        for page in doc:
            textpage = page.get_textpage()
            pages.append(textpage.get_text_range().strip())
        clean_text = "\n\n".join(pg for pg in pages if pg)
        return ParsedDocument(
            source_uri=source_uri or inferred_uri,
            format="pdf",
            text=clean_text,
            sha256=_sha256_hex(raw_bytes),
            byte_length=len(clean_text.encode("utf-8")),
            parser_name="pypdfium2",
        )
    except ImportError:
        pass

    try:
        import pypdf  # type: ignore[import-not-found]

        reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        clean_text = "\n\n".join(pg for pg in pages if pg)
        return ParsedDocument(
            source_uri=source_uri or inferred_uri,
            format="pdf",
            text=clean_text,
            sha256=_sha256_hex(raw_bytes),
            byte_length=len(clean_text.encode("utf-8")),
            parser_name="pypdf",
        )
    except ImportError:
        pass

    raise RuntimeError(
        "PDF parsing requires optional permissive dependency 'pypdfium2' or 'pypdf' "
        "(install via: pip install 'geomem[docs]')"
    )


def parse_file(path: Union[str, Path], source_uri: str = "") -> ParsedDocument:
    """Dispatch document parsing by file extension."""
    p = Path(path)
    ext = p.suffix.lower()
    uri = source_uri or str(p)
    if ext in {".md", ".markdown"}:
        return parse_markdown(p, source_uri=uri)
    if ext in {".html", ".htm"}:
        return parse_html(p, source_uri=uri)
    if ext == ".docx":
        return parse_docx(p, source_uri=uri)
    if ext == ".pdf":
        return parse_pdf(p, source_uri=uri)
    return parse_text(p, source_uri=uri)
