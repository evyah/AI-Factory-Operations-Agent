# SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
# SPDX-License-Identifier: Apache-2.0
"""Embedded index: SQLite (FTS5 for BM25) plus float32 vectors searched with numpy.

One file under /data holds documents, chunks, the BM25 index and the vectors,
so the agent needs no search cluster, no JVM and no extra images to mirror.
SQLite is used from one process; all access goes through one lock, and async
callers run these methods in a worker thread.
"""

from __future__ import annotations

import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS collections (
  name TEXT PRIMARY KEY,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
  doc_id TEXT PRIMARY KEY,
  collection TEXT NOT NULL REFERENCES collections(name) ON DELETE CASCADE,
  rel_path TEXT NOT NULL,
  corpus_path TEXT NOT NULL,
  filename TEXT NOT NULL,
  kind TEXT NOT NULL,
  title TEXT NOT NULL,
  version TEXT NOT NULL DEFAULT '',
  size INTEGER NOT NULL,
  mtime REAL NOT NULL,
  sha256 TEXT NOT NULL,
  pages INTEGER,
  chunk_count INTEGER NOT NULL DEFAULT 0,
  indexed_at REAL NOT NULL,
  status TEXT NOT NULL DEFAULT 'indexed',
  error TEXT NOT NULL DEFAULT '',
  UNIQUE (collection, rel_path)
);
CREATE INDEX IF NOT EXISTS documents_filename ON documents(filename);
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY,
  doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
  collection TEXT NOT NULL,
  ordinal INTEGER NOT NULL,
  page INTEGER,
  title TEXT NOT NULL,
  section TEXT NOT NULL,
  text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  title, section, text,
  content='chunks', content_rowid='id',
  tokenize='porter unicode61 remove_diacritics 2'
);
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO chunks_fts(rowid, title, section, text) VALUES (new.id, new.title, new.section, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, title, section, text) VALUES ('delete', old.id, old.title, old.section, old.text);
END;
CREATE TABLE IF NOT EXISTS vectors (
  chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
  model TEXT NOT NULL,
  dim INTEGER NOT NULL,
  vec BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS vectors_model ON vectors(model);
"""

_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i if in is it its of on or should the this to "
    "what when where which who why will with you your me my we our us".split()
)


def fts5_available() -> bool:
    try:
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE VIRTUAL TABLE probe USING fts5(x)")
        conn.close()
        return True
    except sqlite3.OperationalError:
        return False


def fts_query(text: str, max_terms: int = 32) -> str:
    """Turn free text into a safe FTS5 query: quoted terms joined with OR."""
    terms: list[str] = []
    seen: set[str] = set()
    for token in re.findall(r"\w+", text.lower()):
        if token in _STOPWORDS or (len(token) < 2 and not token.isdigit()) or token in seen:
            continue
        seen.add(token)
        terms.append('"' + token.replace('"', "") + '"')
        if len(terms) >= max_terms:
            break
    return " OR ".join(terms)


@dataclass
class DocRecord:
    """One source file. `version` is the label found in the document (front matter,
    title or filename); `sha256` and `mtime` identify the exact revision indexed."""

    doc_id: str
    collection: str
    rel_path: str
    corpus_path: str
    filename: str
    kind: str
    title: str
    version: str
    size: int
    mtime: float
    sha256: str
    pages: int | None
    chunk_count: int
    indexed_at: float
    status: str
    error: str

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "DocRecord":
        return cls(**{key: row[key] for key in row.keys() if key in cls.__dataclass_fields__})


class Store:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(_SCHEMA)
            self._conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),)
            )
            self._conn.commit()
        self._generation = 0
        self._vector_cache: dict[str, tuple[int, np.ndarray, np.ndarray, np.ndarray]] = {}

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _changed(self) -> None:
        self._generation += 1

    # ------------------------------------------------------------ collections and documents

    def ensure_collection(self, name: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO collections(name, created_at) VALUES (?, ?)", (name, time.time())
            )
            self._conn.commit()

    def collection_names(self) -> list[str]:
        with self._lock:
            return [r[0] for r in self._conn.execute("SELECT name FROM collections ORDER BY name")]

    def drop_collection(self, name: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM chunks WHERE collection = ?", (name,))
            self._conn.execute("DELETE FROM documents WHERE collection = ?", (name,))
            self._conn.execute("DELETE FROM collections WHERE name = ?", (name,))
            self._conn.commit()
            self._changed()

    def list_collections(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT c.name AS name,
                       COUNT(d.doc_id) AS doc_count,
                       COALESCE(SUM(d.size), 0) AS size_bytes,
                       COALESCE(SUM(d.chunk_count), 0) AS chunk_count,
                       SUM(CASE WHEN d.status != 'indexed' THEN 1 ELSE 0 END) AS failed_count
                FROM collections c LEFT JOIN documents d ON d.collection = c.name
                GROUP BY c.name ORDER BY c.name
                """
            ).fetchall()
        return [dict(r) | {"failed_count": r["failed_count"] or 0} for r in rows]

    def list_documents(self, collection: str) -> list[DocRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM documents WHERE collection = ? ORDER BY rel_path", (collection,)
            ).fetchall()
        return [DocRecord.from_row(r) for r in rows]

    def documents_by_filename(self, filename: str) -> list[DocRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM documents WHERE filename = ? ORDER BY collection, rel_path", (filename,)
            ).fetchall()
            if not rows:
                rows = self._conn.execute(
                    "SELECT * FROM documents WHERE lower(filename) = lower(?) ORDER BY collection, rel_path",
                    (filename,),
                ).fetchall()
        return [DocRecord.from_row(r) for r in rows]

    def get_document(self, doc_id: str) -> DocRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return DocRecord.from_row(row) if row else None

    def doc_ids_in(self, collection: str) -> dict[str, DocRecord]:
        return {d.rel_path: d for d in self.list_documents(collection)}

    def replace_document(self, record: DocRecord, chunks: Iterable[tuple[int, int | None, str, str]]) -> None:
        """Insert or replace a document and all its chunks: (ordinal, page, section, text)."""
        with self._lock:
            conn = self._conn
            try:
                conn.execute("BEGIN")
                conn.execute("DELETE FROM chunks WHERE doc_id = ?", (record.doc_id,))
                conn.execute("DELETE FROM documents WHERE doc_id = ?", (record.doc_id,))
                conn.execute(
                    """INSERT INTO documents(doc_id, collection, rel_path, corpus_path, filename, kind, title, version,
                       size, mtime, sha256, pages, chunk_count, indexed_at, status, error)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        record.doc_id, record.collection, record.rel_path, record.corpus_path, record.filename, record.kind,
                        record.title, record.version, record.size, record.mtime, record.sha256, record.pages,
                        record.chunk_count, record.indexed_at, record.status, record.error,
                    ),
                )
                conn.executemany(
                    "INSERT INTO chunks(doc_id, collection, ordinal, page, title, section, text) VALUES (?,?,?,?,?,?,?)",
                    (
                        (record.doc_id, record.collection, ordinal, page, record.title, section, text)
                        for ordinal, page, section, text in chunks
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            self._changed()

    def touch_document(self, doc_id: str, mtime: float) -> None:
        with self._lock:
            self._conn.execute("UPDATE documents SET mtime = ? WHERE doc_id = ?", (mtime, doc_id))
            self._conn.commit()

    def delete_document(self, doc_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            self._conn.commit()
            self._changed()

    # ------------------------------------------------------------ vectors

    def chunks_missing_vectors(self, model: str, limit: int) -> list[tuple[int, str]]:
        """Chunks without a vector from `model`, with the text to embed (context header + body)."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT c.id, c.title, c.section, c.page, c.text FROM chunks c
                LEFT JOIN vectors v ON v.chunk_id = c.id AND v.model = ?
                WHERE v.chunk_id IS NULL ORDER BY c.id LIMIT ?
                """,
                (model, limit),
            ).fetchall()
        out = []
        for r in rows:
            header = " | ".join(p for p in (r["title"], r["section"], f"page {r['page']}" if r["page"] else "") if p)
            out.append((r["id"], f"{header}\n\n{r['text']}"))
        return out

    def put_vectors(self, model: str, items: list[tuple[int, list[float]]]) -> None:
        if not items:
            return
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO vectors(chunk_id, model, dim, vec) VALUES (?,?,?,?)",
                (
                    (chunk_id, model, len(vec), np.asarray(vec, dtype=np.float32).tobytes())
                    for chunk_id, vec in items
                ),
            )
            self._conn.commit()
            self._changed()

    def drop_vectors_except(self, model: str) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM vectors WHERE model != ?", (model,))
            self._conn.commit()
            if cur.rowcount:
                self._changed()
            return cur.rowcount

    def vector_counts(self) -> dict[str, int]:
        with self._lock:
            return {r[0]: r[1] for r in self._conn.execute("SELECT model, COUNT(*) FROM vectors GROUP BY model")}

    def _vector_matrix(self, model: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cached = self._vector_cache.get(model)
        if cached and cached[0] == self._generation:
            return cached[1], cached[2], cached[3]
        rows = self._conn.execute(
            "SELECT v.chunk_id, c.collection, v.vec FROM vectors v JOIN chunks c ON c.id = v.chunk_id WHERE v.model = ?",
            (model,),
        ).fetchall()
        if not rows:
            ids = np.zeros(0, dtype=np.int64)
            cols = np.zeros(0, dtype=object)
            matrix = np.zeros((0, 0), dtype=np.float32)
        else:
            dims = {len(r[2]) for r in rows}
            if len(dims) != 1:
                raise ValueError(f"stored vectors for {model} have mixed dimensions")
            ids = np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))
            cols = np.array([r[1] for r in rows], dtype=object)
            matrix = np.frombuffer(b"".join(r[2] for r in rows), dtype=np.float32).reshape(len(rows), -1).copy()
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            matrix /= norms
        self._vector_cache = {model: (self._generation, ids, cols, matrix)}
        return ids, cols, matrix

    # ------------------------------------------------------------ search

    def bm25_search(self, query: str, collections: list[str] | None, limit: int) -> list[tuple[int, float]]:
        match = fts_query(query)
        if not match:
            return []
        sql = (
            "SELECT c.id, bm25(chunks_fts, 2.0, 3.0, 1.0) AS score FROM chunks_fts "
            "JOIN chunks c ON c.id = chunks_fts.rowid WHERE chunks_fts MATCH ?"
        )
        params: list[Any] = [match]
        if collections:
            sql += f" AND c.collection IN ({','.join('?' * len(collections))})"
            params.extend(collections)
        sql += " ORDER BY score LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        # FTS5 bm25() is lower-is-better; flip the sign so higher is better everywhere.
        return [(r[0], -float(r[1])) for r in rows]

    def vector_search(
        self, query_vec: list[float], model: str, collections: list[str] | None, limit: int
    ) -> list[tuple[int, float]]:
        with self._lock:
            ids, cols, matrix = self._vector_matrix(model)
        if matrix.size == 0:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        if q.shape[0] != matrix.shape[1]:
            raise ValueError(
                f"query embedding has {q.shape[0]} dimensions but the index holds {matrix.shape[1]} for {model}"
            )
        norm = float(np.linalg.norm(q)) or 1.0
        scores = matrix @ (q / norm)
        if collections:
            mask = np.isin(cols, np.array(collections, dtype=object))
            scores = np.where(mask, scores, -np.inf)
        k = min(limit, int(np.isfinite(scores).sum()))
        if k <= 0:
            return []
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(ids[i]), float(scores[i])) for i in top]

    def get_chunks(self, ids: list[int]) -> dict[int, dict[str, Any]]:
        if not ids:
            return {}
        with self._lock:
            rows = self._conn.execute(
                f"""SELECT c.id, c.doc_id, c.collection, c.ordinal, c.page, c.title, c.section, c.text,
                           d.filename, d.rel_path, d.version, d.sha256, d.mtime
                    FROM chunks c JOIN documents d ON d.doc_id = c.doc_id
                    WHERE c.id IN ({','.join('?' * len(ids))})""",
                ids,
            ).fetchall()
        return {r["id"]: dict(r) for r in rows}

    def stats(self) -> dict[str, int]:
        with self._lock:
            docs = self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunks = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {"documents": docs, "chunks": chunks}
