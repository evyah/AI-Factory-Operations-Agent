# SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
# SPDX-License-Identifier: Apache-2.0
"""Structure-aware chunking.

Chunks never span two pages or two sections, so a citation always points at one
page and one heading. Inside a block, text is split on paragraph, then line,
then sentence boundaries, and neighbouring chunks overlap slightly so a fact
cut at a boundary is still retrievable. Fenced code blocks are kept whole when
they fit.

Each chunk also carries a short context header (document title and heading
path) that is indexed with it: a heading such as "Firmware update" often
carries the words a question uses while the body does not.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from afoa_research.extract import Block


@dataclass
class Chunk:
    ordinal: int
    text: str
    page: int | None
    section: str

    def header(self, title: str) -> str:
        parts = [title]
        if self.section:
            parts.append(self.section)
        if self.page:
            parts.append(f"page {self.page}")
        return " | ".join(p for p in parts if p)


_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")


def _split_units(text: str) -> list[str]:
    """Split into paragraph-sized units, keeping fenced code blocks together."""
    units: list[str] = []
    current: list[str] = []
    in_fence = False
    for line in text.split("\n"):
        if line.strip().startswith(("```", "~~~")):
            in_fence = not in_fence
            current.append(line)
            if not in_fence:
                units.append("\n".join(current))
                current = []
            continue
        if in_fence:
            current.append(line)
            continue
        if not line.strip():
            if current:
                units.append("\n".join(current))
                current = []
            continue
        current.append(line)
    if current:
        units.append("\n".join(current))
    return [u.strip() for u in units if u.strip()]


def _hard_split(unit: str, size: int) -> list[str]:
    """Split one oversized unit on lines, then sentences, then characters."""
    pieces: list[str] = []
    for part in unit.split("\n") if "\n" in unit else [unit]:
        if len(part) <= size:
            pieces.append(part)
            continue
        for sentence in _SENTENCE.split(part):
            while len(sentence) > size:
                cut = sentence.rfind(" ", 0, size)
                cut = cut if cut > size // 2 else size
                pieces.append(sentence[:cut])
                sentence = sentence[cut:].lstrip()
            if sentence:
                pieces.append(sentence)
    out: list[str] = []
    buf = ""
    for piece in pieces:
        candidate = f"{buf}\n{piece}" if buf else piece
        if len(candidate) > size and buf:
            out.append(buf)
            buf = piece
        else:
            buf = candidate
    if buf:
        out.append(buf)
    return out


def chunk_blocks(blocks: list[Block], *, size: int = 1800, overlap: int = 200, limit: int = 5000) -> list[Chunk]:
    size = max(200, size)
    overlap = max(0, min(overlap, size // 3))
    chunks: list[Chunk] = []
    for block in blocks:
        units: list[str] = []
        for unit in _split_units(block.text):
            units.extend(_hard_split(unit, size) if len(unit) > size else [unit])
        buf = ""
        for unit in units:
            candidate = f"{buf}\n\n{unit}" if buf else unit
            if len(candidate) > size and buf:
                chunks.append(Chunk(len(chunks), buf, block.page, block.section))
                tail = buf[-overlap:] if overlap else ""
                if tail:
                    space = tail.find(" ")
                    tail = tail[space + 1 :] if 0 <= space < len(tail) - 1 else tail
                buf = f"{tail}\n\n{unit}" if tail and len(tail) + len(unit) + 2 <= size else unit
            else:
                buf = candidate
            if len(chunks) >= limit:
                return chunks
        if buf.strip():
            chunks.append(Chunk(len(chunks), buf, block.page, block.section))
        if len(chunks) >= limit:
            return chunks[:limit]
    return chunks
