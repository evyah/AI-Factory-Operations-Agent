# SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
# SPDX-License-Identifier: Apache-2.0
"""Text extraction that keeps document structure.

Each extractor yields `Block`s: a run of text with the page it came from (PDF)
and the heading path it sits under. Chunking never merges text across blocks
with different page/section, so every chunk can be cited precisely.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

log = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {
    ".pdf": "pdf",
    ".md": "markdown",
    ".markdown": "markdown",
    ".html": "html",
    ".htm": "html",
    ".txt": "text",
    ".text": "text",
    ".rst": "text",
}


@dataclass
class Block:
    text: str
    page: int | None = None
    headings: list[str] = field(default_factory=list)

    @property
    def section(self) -> str:
        return " > ".join(h for h in self.headings if h)


@dataclass
class Extracted:
    title: str
    kind: str
    blocks: list[Block]
    pages: int | None = None
    version: str = ""


_VERSION = re.compile(
    r"(?:\b(?:version|release|rel|ver)\b[\s_:.-]*|(?<![A-Za-z0-9])v)(\d+(?:\.\d+){0,3}[a-z]?)", re.IGNORECASE
)
_BARE_VERSION = re.compile(r"(?<![\d.])(\d+\.\d+(?:\.\d+){0,2})(?![\d.])")


def detect_version(*texts: str) -> str:
    """Find a version label such as "v2.3", "Release 10.24" or "4.1.0" in a title or filename."""
    for text in texts:
        match = _VERSION.search(text or "")
        if match:
            return match.group(1)
    for text in texts:
        match = _BARE_VERSION.search(text or "")
        if match:
            return match.group(1)
    return ""


class ExtractionError(RuntimeError):
    pass


def kind_for(path: Path) -> str | None:
    return SUPPORTED_SUFFIXES.get(path.suffix.lower())


def extract(path: Path, *, max_pdf_pages: int = 3000) -> Extracted:
    kind = kind_for(path)
    if kind == "pdf":
        return _extract_pdf(path, max_pdf_pages)
    raw = path.read_bytes()
    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    if kind == "markdown":
        return _extract_markdown(text, path)
    if kind == "html":
        return _extract_html(text, path)
    if kind == "text":
        return Extracted(title=_title_from_name(path), kind="text", blocks=_paragraph_blocks(text, None, []))
    raise ExtractionError(f"unsupported file type: {path.suffix}")


def _title_from_name(path: Path) -> str:
    return re.sub(r"[_\-]+", " ", path.stem).strip() or path.name


def _clean(text: str) -> str:
    text = text.replace("\x00", "")
    # Join words hyphenated across PDF line breaks, then collapse runs of spaces.
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _paragraph_blocks(text: str, page: int | None, headings: list[str]) -> list[Block]:
    text = _clean(text)
    if not text:
        return []
    return [Block(text=text, page=page, headings=list(headings))]


# ---------------------------------------------------------------- PDF


def _outline_by_page(reader) -> list[tuple[int, list[str]]]:
    """Return (page_index, heading_path) entries from the PDF outline, sorted by page."""
    entries: list[tuple[int, list[str]]] = []

    def walk(items, trail: list[str]) -> None:
        last_title: str | None = None
        for item in items:
            if isinstance(item, list):
                walk(item, trail + ([last_title] if last_title else []))
                continue
            try:
                title = str(item.title).strip()
                page_index = reader.get_destination_page_number(item)
            except Exception:  # noqa: BLE001 - broken outline entries are common; skip them
                continue
            if page_index is None or page_index < 0:
                continue
            entries.append((page_index, trail + [title]))
            last_title = title

    try:
        walk(reader.outline, [])
    except Exception as exc:  # noqa: BLE001
        log.debug("PDF outline unreadable: %s", exc)
        return []
    entries.sort(key=lambda entry: entry[0])
    return entries


def _extract_pdf(path: Path, max_pages: int) -> Extracted:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(str(path), strict=False)
        if reader.is_encrypted:
            # Only documents with an empty user password can be read without a secret.
            if not reader.decrypt(""):
                raise ExtractionError("encrypted PDF")
        page_count = len(reader.pages)
    except (PdfReadError, ValueError, OSError) as exc:
        raise ExtractionError(f"unreadable PDF: {exc}") from exc
    title = ""
    try:
        meta = reader.metadata
        title = (meta.title or "").strip() if meta else ""
    except Exception:  # noqa: BLE001
        title = ""
    outline = _outline_by_page(reader)
    blocks: list[Block] = []
    cursor = 0
    current: list[str] = []
    for index in range(min(page_count, max_pages)):
        while cursor < len(outline) and outline[cursor][0] <= index:
            current = outline[cursor][1]
            cursor += 1
        try:
            text = reader.pages[index].extract_text() or ""
        except Exception as exc:  # noqa: BLE001 - one bad page must not drop the document
            log.warning("%s: page %d unreadable: %s", path.name, index + 1, exc)
            continue
        blocks.extend(_paragraph_blocks(text, index + 1, current))
    if page_count > max_pages:
        log.warning("%s: only the first %d of %d pages were indexed", path.name, max_pages, page_count)
    return Extracted(title=title or _title_from_name(path), kind="pdf", blocks=blocks, pages=page_count)


# ---------------------------------------------------------------- Markdown

_ATX = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


def _extract_markdown(text: str, path: Path) -> Extracted:
    blocks: list[Block] = []
    headings: list[str] = []
    buffer: list[str] = []
    in_fence = False
    title = ""
    lines = text.split("\n")
    version = ""
    # Skip YAML front matter, keeping a `version:` field if there is one.
    if lines and lines[0].strip() == "---":
        for end in range(1, min(len(lines), 200)):
            if lines[end].strip() in {"---", "..."}:
                for line in lines[1:end]:
                    key, _, value = line.partition(":")
                    if key.strip().lower() == "version" and value.strip():
                        version = value.strip().strip("'\"")[:40]
                    elif key.strip().lower() == "title" and value.strip() and not title:
                        title = value.strip().strip("'\"")
                lines = lines[end + 1 :]
                break

    def flush() -> None:
        blocks.extend(_paragraph_blocks("\n".join(buffer), None, headings))
        buffer.clear()

    for i, line in enumerate(lines):
        if _FENCE.match(line):
            in_fence = not in_fence
            buffer.append(line)
            continue
        if not in_fence:
            match = _ATX.match(line)
            setext = (
                i + 1 < len(lines)
                and line.strip()
                and re.fullmatch(r"\s*(=+|-+)\s*", lines[i + 1] or "")
                and not re.fullmatch(r"\s*[-=*_ ]+\s*", line)
            )
            if match or setext:
                flush()
                if match:
                    level, heading = len(match.group(1)), match.group(2).strip()
                else:
                    level = 1 if lines[i + 1].strip().startswith("=") else 2
                    heading = line.strip()
                    lines[i + 1] = ""
                headings = headings[: level - 1] + [""] * max(0, level - 1 - len(headings)) + [heading]
                headings = headings[:level]
                if not title and level == 1:
                    title = heading
                continue
        buffer.append(line)
    flush()
    return Extracted(title=title or _title_from_name(path), kind="markdown", blocks=blocks, version=version)


# ---------------------------------------------------------------- HTML

_SKIP_TAGS = {"script", "style", "noscript", "template", "svg", "head", "nav", "footer"}
_BLOCK_TAGS = {"p", "div", "li", "tr", "br", "pre", "section", "article", "table", "ul", "ol", "dd", "dt", "blockquote"}


class _HTMLSections(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[Block] = []
        self.headings: list[str] = []
        self.buffer: list[str] = []
        self.skip_depth = 0
        self.heading_level = 0
        self.heading_text: list[str] = []
        self.title = ""
        self.in_title = False

    def _flush(self) -> None:
        self.blocks.extend(_paragraph_blocks("".join(self.buffer), None, self.headings))
        self.buffer.clear()

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self.in_title = True
        if tag in _SKIP_TAGS:
            self.skip_depth += 1
            return
        if re.fullmatch(r"h[1-6]", tag):
            self._flush()
            self.heading_level = int(tag[1])
            self.heading_text = []
        elif tag in _BLOCK_TAGS:
            self.buffer.append("\n")

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False
        if tag in _SKIP_TAGS:
            self.skip_depth = max(0, self.skip_depth - 1)
            return
        if re.fullmatch(r"h[1-6]", tag) and self.heading_level:
            level = self.heading_level
            heading = re.sub(r"\s+", " ", "".join(self.heading_text)).strip()
            self.headings = (self.headings + [""] * level)[: level - 1] + [heading]
            self.heading_level = 0
        elif tag in _BLOCK_TAGS:
            self.buffer.append("\n")

    def handle_data(self, data):
        if self.in_title:
            self.title += data
            return
        if self.skip_depth:
            return
        if self.heading_level:
            self.heading_text.append(data)
        else:
            self.buffer.append(data)

    def close(self):
        super().close()
        self._flush()


def _extract_html(text: str, path: Path) -> Extracted:
    parser = _HTMLSections()
    parser.feed(text)
    parser.close()
    title = re.sub(r"\s+", " ", parser.title).strip()
    if not title:
        first = next((b.headings[0] for b in parser.blocks if b.headings and b.headings[0]), "")
        title = first
    return Extracted(title=title or _title_from_name(path), kind="html", blocks=parser.blocks)
