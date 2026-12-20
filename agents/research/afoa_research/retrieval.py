# SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
# SPDX-License-Identifier: Apache-2.0
"""Hybrid retrieval: BM25 and dense vectors fused with reciprocal rank fusion.

BM25 catches exact identifiers (error strings, part numbers, CLI flags) that
dense embeddings blur; vectors catch paraphrases. Reciprocal rank fusion
combines the two rankings without having to calibrate their scores. Without an
embedding endpoint, retrieval is BM25 only and still fully offline. An optional
cross-encoder reranker reorders the fused candidates.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field

from afoa_research.models import Embedder, Reranker
from afoa_research.store import Store

log = logging.getLogger(__name__)

RRF_K = 60


@dataclass
class Hit:
    chunk_id: int
    doc_id: str
    collection: str
    filename: str
    rel_path: str
    title: str
    page: int | None
    section: str
    text: str
    score: float
    version: str = ""
    revision: str = ""
    modified: str = ""
    signals: dict[str, float] = field(default_factory=dict)

    def document_label(self) -> str:
        """File name with its version label and the exact revision that was indexed."""
        details = []
        if self.version:
            details.append(f"version {self.version}")
        if self.revision:
            details.append(f"rev {self.revision}" + (f", {self.modified}" if self.modified else ""))
        return f"{self.filename} ({'; '.join(details)})" if details else self.filename

    def locator(self) -> str:
        """Human-readable citation target: document and version, page and section."""
        parts = [self.document_label()]
        if self.page:
            parts.append(f"p. {self.page}")
        if self.section:
            parts.append(f"§ {self.section}")
        return ", ".join(parts)


@dataclass
class SearchResult:
    hits: list[Hit]
    mode: str  # "hybrid", "bm25" or "bm25 (embedding endpoint unavailable)"
    notes: list[str] = field(default_factory=list)


class Retriever:
    def __init__(
        self,
        store: Store,
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        max_per_doc: int = 3,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.max_per_doc = max_per_doc

    async def search(self, query: str, *, collections: list[str] | None, top_k: int) -> SearchResult:
        candidates = max(top_k * 5, 30)
        notes: list[str] = []
        bm25 = await asyncio.to_thread(self.store.bm25_search, query, collections, candidates)
        dense: list[tuple[int, float]] = []
        mode = "bm25"
        if self.embedder is not None and self.embedder.configured:
            try:
                qvec = await self.embedder.embed_query(query)
                dense = await asyncio.to_thread(
                    self.store.vector_search, qvec, self.embedder.model, collections, candidates
                )
                mode = "hybrid"
            except Exception as exc:  # noqa: BLE001 - degrade to BM25 rather than fail the question
                log.warning("vector search unavailable, using BM25 only: %s", exc)
                mode = "bm25 (embedding endpoint unavailable)"
                notes.append("Vector search was unavailable; results come from keyword search only.")

        fused: dict[int, float] = {}
        signals: dict[int, dict[str, float]] = {}
        for name, ranking in (("bm25", bm25), ("vector", dense)):
            for rank, (chunk_id, score) in enumerate(ranking):
                fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)
                signals.setdefault(chunk_id, {})[name] = round(score, 4)
        if not fused:
            return SearchResult([], mode, notes)

        ordered = sorted(fused, key=fused.get, reverse=True)[: max(top_k * 3, top_k)]
        rows = await asyncio.to_thread(self.store.get_chunks, ordered)
        hits = [
            Hit(
                chunk_id=cid, doc_id=rows[cid]["doc_id"], collection=rows[cid]["collection"],
                filename=rows[cid]["filename"], rel_path=rows[cid]["rel_path"], title=rows[cid]["title"],
                page=rows[cid]["page"], section=rows[cid]["section"], text=rows[cid]["text"],
                score=fused[cid], version=rows[cid]["version"] or "",
                revision=(rows[cid]["sha256"] or "")[:8],
                modified=time.strftime("%Y-%m-%d", time.gmtime(rows[cid]["mtime"])) if rows[cid]["mtime"] else "",
                signals=signals.get(cid, {}),
            )
            for cid in ordered
            if cid in rows
        ]

        # Version awareness: when the question names a version, prefer documents carrying that label.
        asked = set(re.findall(r"\d+(?:\.\d+)+", query))
        if asked:
            for hit in hits:
                if hit.version and hit.version in asked:
                    hit.score *= 1.5
                    hit.signals["version_match"] = 1.0
            hits.sort(key=lambda h: h.score, reverse=True)

        if self.reranker is not None and self.reranker.configured and hits:
            try:
                scores = await self.reranker.scores(query, [f"{h.title} | {h.section}\n{h.text}" for h in hits])
                for hit, score in zip(hits, scores):
                    hit.signals["rerank"] = round(score, 4)
                    hit.score = score
                hits.sort(key=lambda h: h.score, reverse=True)
            except Exception as exc:  # noqa: BLE001
                log.warning("reranker unavailable, keeping fused order: %s", exc)
                notes.append("Reranker was unavailable; fused ranking was used.")

        # Keep several documents in view instead of many chunks of one.
        per_doc: dict[str, int] = {}
        selected: list[Hit] = []
        for hit in hits:
            if per_doc.get(hit.doc_id, 0) >= self.max_per_doc:
                continue
            per_doc[hit.doc_id] = per_doc.get(hit.doc_id, 0) + 1
            selected.append(hit)
            if len(selected) >= top_k:
                break
        return SearchResult(selected, mode, notes)
