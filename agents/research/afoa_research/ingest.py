# SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
# SPDX-License-Identifier: Apache-2.0
"""Incremental ingestion of the mounted corpus.

Layout: every top-level directory of CORPUS_DIR is a collection; files directly
in CORPUS_DIR go to DEFAULT_COLLECTION. A document's id is derived from its
collection and relative path, so it stays stable when the file is edited and a
citation or download link keeps pointing at the same document.

A scan only re-reads files whose size or mtime changed and whose content hash
differs, removes documents whose files disappeared, then embeds any chunk that
has no vector from the current embedding model (which also covers a model
change: old vectors are dropped and everything is embedded again).
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from afoa_research.chunking import chunk_blocks
from afoa_research.extract import ExtractionError, detect_version, extract, kind_for
from afoa_research.models import Embedder
from afoa_research.store import DocRecord, Store

log = logging.getLogger(__name__)

COLLECTION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def doc_id_for(collection: str, rel_path: str) -> str:
    return hashlib.sha256(f"{collection}/{rel_path}".encode()).hexdigest()[:20]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class Job:
    id: str
    collection: str | None
    full: bool
    status: str = "queued"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    counts: dict[str, int] = field(
        default_factory=lambda: {
            "added": 0, "updated": 0, "unchanged": 0, "removed": 0, "failed": 0, "skipped": 0, "embedded": 0,
        }
    )
    errors: list[str] = field(default_factory=list)

    def note(self, message: str) -> None:
        if len(self.errors) < 50:
            self.errors.append(message[:300])

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class Indexer:
    def __init__(
        self,
        store: Store,
        corpus_dir: Path,
        *,
        embedder: Embedder | None,
        default_collection: str = "general",
        max_file_bytes: int = 200 * 1024 * 1024,
        max_pdf_pages: int = 3000,
        max_chunks_per_doc: int = 5000,
        chunk_chars: int = 1800,
        chunk_overlap_chars: int = 200,
    ) -> None:
        self.store = store
        self.corpus_dir = corpus_dir
        self.embedder = embedder
        self.default_collection = default_collection
        self.max_file_bytes = max_file_bytes
        self.max_pdf_pages = max_pdf_pages
        self.max_chunks_per_doc = max_chunks_per_doc
        self.chunk_chars = chunk_chars
        self.chunk_overlap_chars = chunk_overlap_chars
        self.jobs: dict[str, Job] = {}
        self._lock = asyncio.Lock()
        self._tasks: set[asyncio.Task] = set()
        self.last_embed_error = ""

    # ------------------------------------------------------------ discovery

    def _inside_corpus(self, path: Path) -> bool:
        try:
            path.resolve().relative_to(self.corpus_dir.resolve())
            return True
        except (ValueError, OSError):
            return False

    def discover(self) -> dict[str, list[tuple[str, Path]]]:
        """Return {collection: [(rel_path, path)]} for every supported file in the corpus."""
        found: dict[str, list[tuple[str, Path]]] = {}
        root = self.corpus_dir
        if not root.is_dir():
            return found
        for entry in sorted(root.iterdir()):
            if entry.name.startswith("."):
                continue
            if entry.is_dir() and self._inside_corpus(entry):
                if not COLLECTION_RE.match(entry.name):
                    log.warning("skipping corpus directory with an unsupported name: %r", entry.name)
                    continue
                found.setdefault(entry.name, [])
                for dirpath, dirnames, filenames in os.walk(entry, followlinks=False):
                    dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
                    for name in sorted(filenames):
                        path = Path(dirpath) / name
                        if name.startswith(".") or kind_for(path) is None or not self._inside_corpus(path):
                            continue
                        found[entry.name].append((path.relative_to(entry).as_posix(), path))
            elif entry.is_file() and kind_for(entry) is not None and self._inside_corpus(entry):
                found.setdefault(self.default_collection, []).append((entry.name, entry))
        return found

    # ------------------------------------------------------------ jobs

    def submit(self, collection: str | None = None, *, full: bool = False) -> Job:
        """Queue a scan; an identical scan that has not started yet is reused."""
        for job in self.jobs.values():
            if job.status == "queued" and job.collection == collection and job.full == full:
                return job
        job = Job(id=uuid.uuid4().hex, collection=collection, full=full)
        self.jobs[job.id] = job
        # Keep the job table bounded.
        finished = [j for j in self.jobs.values() if j.status in {"succeeded", "failed"}]
        for old in sorted(finished, key=lambda j: j.created_at)[:-20]:
            self.jobs.pop(old.id, None)
        task = asyncio.get_running_loop().create_task(self.run(job))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return job

    @property
    def busy(self) -> bool:
        return any(j.status in {"queued", "running"} for j in self.jobs.values())

    async def run(self, job: Job) -> Job:
        async with self._lock:
            job.status = "running"
            job.started_at = time.time()
            try:
                await self._scan(job)
                await self.embed_pending(job)
                job.status = "succeeded"
            except Exception as exc:  # noqa: BLE001 - the job records the failure
                log.exception("ingest job %s failed", job.id)
                job.status = "failed"
                job.note(f"{type(exc).__name__}: {exc}")
            finally:
                job.finished_at = time.time()
        log.info("ingest job %s %s: %s", job.id, job.status, job.counts)
        return job

    async def _scan(self, job: Job) -> None:
        found = await asyncio.to_thread(self.discover)
        if job.collection is not None:
            if not COLLECTION_RE.match(job.collection):
                raise ValueError(f"invalid collection name: {job.collection!r}")
            found = {job.collection: found.get(job.collection, [])}
            if not (self.corpus_dir / job.collection).is_dir() and job.collection != self.default_collection:
                if job.collection in self.store.collection_names():
                    self.store.drop_collection(job.collection)
                return
        else:
            for name in self.store.collection_names():
                if name not in found:
                    log.info("collection %s disappeared from the corpus; removing it from the index", name)
                    self.store.drop_collection(name)
        for collection, files in found.items():
            self.store.ensure_collection(collection)
            known = self.store.doc_ids_in(collection)
            seen: set[str] = set()
            for rel_path, path in files:
                seen.add(rel_path)
                await self._index_file(job, collection, rel_path, path, known.get(rel_path))
            for rel_path, record in known.items():
                if rel_path not in seen:
                    self.store.delete_document(record.doc_id)
                    job.counts["removed"] += 1

    async def _index_file(self, job: Job, collection: str, rel_path: str, path: Path, known: DocRecord | None) -> None:
        try:
            stat = path.stat()
        except OSError as exc:
            job.counts["failed"] += 1
            job.note(f"{collection}/{rel_path}: {exc.strerror}")
            return
        if stat.st_size > self.max_file_bytes:
            job.counts["skipped"] += 1
            job.note(f"{collection}/{rel_path}: larger than MAX_FILE_BYTES ({stat.st_size} bytes)")
            return
        if (
            known
            and not job.full
            and known.size == stat.st_size
            and known.mtime == stat.st_mtime
            and known.status == "indexed"
        ):
            job.counts["unchanged"] += 1
            return
        digest = await asyncio.to_thread(_sha256, path)
        if known and not job.full and known.sha256 == digest and known.status == "indexed":
            self.store.touch_document(known.doc_id, stat.st_mtime)
            job.counts["unchanged"] += 1
            return
        doc_id = doc_id_for(collection, rel_path)
        record = DocRecord(
            doc_id=doc_id, collection=collection, rel_path=rel_path,
            corpus_path=path.relative_to(self.corpus_dir).as_posix(), filename=path.name,
            kind=kind_for(path) or "text", title=path.stem, version=detect_version(path.stem), size=stat.st_size, mtime=stat.st_mtime,
            sha256=digest, pages=None, chunk_count=0, indexed_at=time.time(), status="indexed", error="",
        )
        try:
            extracted = await asyncio.to_thread(extract, path, max_pdf_pages=self.max_pdf_pages)
        except (ExtractionError, OSError, UnicodeError) as exc:
            record.status, record.error = "failed", str(exc)[:300]
            self.store.replace_document(record, [])
            job.counts["failed"] += 1
            job.note(f"{collection}/{rel_path}: {exc}")
            return
        chunks = chunk_blocks(
            extracted.blocks, size=self.chunk_chars, overlap=self.chunk_overlap_chars, limit=self.max_chunks_per_doc
        )
        record.title = extracted.title[:300]
        record.version = (extracted.version or detect_version(extracted.title, path.stem))[:40]
        record.pages = extracted.pages
        record.chunk_count = len(chunks)
        if not chunks:
            record.status, record.error = "empty", "no extractable text (scanned PDF without a text layer?)"
            job.note(f"{collection}/{rel_path}: no extractable text")
        await asyncio.to_thread(
            self.store.replace_document, record, [(c.ordinal, c.page, c.section, c.text) for c in chunks]
        )
        job.counts["updated" if known else "added"] += 1

    async def embed_pending(self, job: Job | None = None) -> int:
        """Embed chunks that have no vector from the current model. Failures are retried on the next scan."""
        if self.embedder is None or not self.embedder.configured:
            return 0
        model = self.embedder.model
        dropped = self.store.drop_vectors_except(model)
        if dropped:
            log.info("embedding model is now %s; dropped %d vectors from older models", model, dropped)
        total = 0
        batch = max(1, self.embedder.batch_size) * 4
        while True:
            pending = self.store.chunks_missing_vectors(model, batch)
            if not pending:
                break
            try:
                vectors = await self.embedder.embed_passages([text for _, text in pending])
            except Exception as exc:  # noqa: BLE001 - BM25 keeps working; retry on the next scan
                self.last_embed_error = f"{type(exc).__name__}: {exc}"[:300]
                log.warning("embedding failed, search falls back to BM25 for unembedded chunks: %s", exc)
                if job:
                    job.note(f"embedding: {self.last_embed_error}")
                break
            await asyncio.to_thread(
                self.store.put_vectors, model, [(chunk_id, vec) for (chunk_id, _), vec in zip(pending, vectors)]
            )
            total += len(pending)
            if job:
                job.counts["embedded"] += len(pending)
        if total:
            self.last_embed_error = ""
        return total
