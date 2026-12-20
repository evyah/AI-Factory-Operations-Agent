# SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
# SPDX-License-Identifier: Apache-2.0
"""The four tools the iraop plugin calls, shared by the MCP and REST surfaces.

MCP tool names are the server-side names the plugin sends in `tools/call`
(`query`, `list_collections`, `list_documents`, `get_document`); the plugin
exposes them to OpenClaw as `iraop_*`. Results use the MCP shape the plugin
reads: `{"content": [{"type": "text", "text": ...}], "isError": bool}`.
Structured details go in `_meta`, which the plugin keeps as debug details.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from typing import Any

from afoa_common import AuditLog

from afoa_research.ingest import COLLECTION_RE, Indexer
from afoa_research.research import Answer, Researcher
from afoa_research.settings import Settings
from afoa_research.signing import LinkSigner
from afoa_research.store import DocRecord, Store

log = logging.getLogger(__name__)

CONTENT_TYPES = {
    "pdf": "application/pdf",
    "markdown": "text/markdown; charset=utf-8",
    "html": "text/html; charset=utf-8",
    "text": "text/plain; charset=utf-8",
}

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "query",
        "description": (
            "Research the indexed documentation and answer with citations (document, version, page or section). "
            "Says so when the documentation does not cover the question. Returns documentation, not observations "
            "of the running cluster."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["question"],
            "properties": {
                "question": {"type": "string", "description": "The research question, with verified observations and labelled assumptions."},
                "depth": {"type": "string", "enum": ["quick", "deep"], "description": "quick: one retrieval and synthesis. deep: planned multi-query research with claim verification."},
                "collections": {"type": "array", "items": {"type": "string"}, "description": "Restrict the search to these collections."},
            },
        },
    },
    {
        "name": "list_collections",
        "description": "List document collections with document counts, chunk counts and on-disk sizes.",
        "inputSchema": {"type": "object", "additionalProperties": False, "properties": {}},
    },
    {
        "name": "list_documents",
        "description": "List the documents indexed in a collection: filename, doc_id, download URL and chunk count.",
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["collection"],
            "properties": {"collection": {"type": "string"}},
        },
    },
    {
        "name": "get_document",
        "description": "Return metadata and a short-lived download URL for a corpus document by filename. Bytes are fetched over HTTP from the URL.",
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["filename"],
            "properties": {
                "filename": {"type": "string", "description": "Basename, no directory components."},
                "collection": {"type": "string", "description": "Optional collection when the name exists in several."},
            },
        },
    },
]


class ToolError(Exception):
    """A tool failed in a way the caller should see as isError content."""


class UnknownTool(Exception):
    pass


def text_result(payload: Any, *, is_error: bool = False, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload, indent=2, sort_keys=False)
    result: dict[str, Any] = {"content": [{"type": "text", "text": text}], "isError": is_error}
    if meta:
        result["_meta"] = {"afoa/research": meta}
    return result


def _human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} B"


@dataclass
class Service:
    settings: Settings
    store: Store
    indexer: Indexer
    researcher: Researcher
    audit: AuditLog
    signer: LinkSigner

    # ------------------------------------------------------------ helpers

    def download_url(self, doc: DocRecord) -> tuple[str, int | None]:
        base = f"{self.settings.public_base_url}/documents/{doc.doc_id}/download"
        if not self.signer.enabled:
            return base, None
        expires, sig = self.signer.sign(doc.doc_id)
        return f"{base}?exp={expires}&sig={sig}", expires

    def doc_summary(self, doc: DocRecord, *, with_url: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "filename": doc.filename,
            "doc_id": doc.doc_id,
            "collection": doc.collection,
            "path": doc.rel_path,
            "title": doc.title,
            "version": doc.version or None,
            "revision": doc.sha256[:8],
            "modified": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(doc.mtime)),
            "chunk_count": doc.chunk_count,
            "pages": doc.pages,
            "size_bytes": doc.size,
            "status": doc.status,
        }
        if doc.error:
            out["error"] = doc.error
        if with_url:
            out["url"], _ = self.download_url(doc)
        return out

    def _check_collections(self, collections: list[str] | None) -> list[str] | None:
        if not collections:
            return None
        if len(collections) > 50:
            raise ToolError("at most 50 collections can be searched at once")
        known = set(self.store.collection_names())
        unknown = [c for c in collections if c not in known]
        if unknown:
            raise ToolError(
                f"unknown collection(s): {', '.join(sorted(unknown))}. Available: {', '.join(sorted(known)) or 'none'}"
            )
        return collections

    # ------------------------------------------------------------ tools

    async def list_collections(self) -> dict[str, Any]:
        rows = await asyncio.to_thread(self.store.list_collections)
        embedder = self.indexer.embedder
        return {
            "collections": [
                {
                    "name": r["name"],
                    "doc_count": r["doc_count"],
                    "chunk_count": r["chunk_count"],
                    "size_bytes": r["size_bytes"],
                    "size": _human_size(r["size_bytes"]),
                    "failed_count": r["failed_count"],
                }
                for r in rows
            ],
            "total_documents": sum(r["doc_count"] for r in rows),
            "retrieval": "hybrid" if embedder is not None and embedder.configured else "bm25",
            "embedding_model": embedder.model if embedder is not None and embedder.configured else None,
            "indexing": self.indexer.busy,
        }

    async def list_documents(self, collection: str) -> dict[str, Any]:
        collection = (collection or "").strip()
        if not collection or not COLLECTION_RE.match(collection):
            raise ToolError("collection is required and must be a plain collection name")
        self._check_collections([collection])
        docs = await asyncio.to_thread(self.store.list_documents, collection)
        return {"collection": collection, "count": len(docs), "documents": [self.doc_summary(d) for d in docs]}

    async def get_document(self, filename: str, collection: str | None = None) -> dict[str, Any]:
        filename = (filename or "").strip()
        if not filename or "/" in filename or "\\" in filename or filename in {".", ".."} or len(filename) > 255:
            raise ToolError("filename must be a basename without directory components")
        matches = await asyncio.to_thread(self.store.documents_by_filename, filename)
        if collection:
            matches = [d for d in matches if d.collection == collection]
        if not matches:
            raise ToolError(f"no indexed document named {filename!r}; use iraop_list_documents to see available files")
        doc = matches[0]
        url, expires = self.download_url(doc)
        out = self.doc_summary(doc, with_url=False)
        out.update(
            {
                "content_type": CONTENT_TYPES.get(doc.kind, "application/octet-stream"),
                "url": url,
                "url_expires_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(expires)) if expires else None,
                "note": "MCP does not return document bytes; fetch them with an HTTP GET on url.",
            }
        )
        if len(matches) > 1:
            out["other_matches"] = [{"collection": d.collection, "doc_id": d.doc_id, "path": d.rel_path} for d in matches[1:]]
        return out

    async def query(self, question: str, depth: str | None = None, collections: list[str] | None = None) -> Answer:
        question = (question or "").strip()
        if not question:
            raise ToolError("question is required")
        if len(question) > self.settings.max_question_chars:
            raise ToolError(f"question is longer than {self.settings.max_question_chars} characters")
        depth = (depth or self.settings.default_depth).lower()
        if depth not in {"quick", "deep"}:
            raise ToolError("depth must be quick or deep")
        if collections is not None and (
            not isinstance(collections, list) or not all(isinstance(c, str) for c in collections)
        ):
            raise ToolError("collections must be a list of collection names")
        selected = self._check_collections(collections)
        timeout = self.settings.deep_timeout_s if depth == "deep" else self.settings.quick_timeout_s
        return await self.researcher.answer(question, depth=depth, collections=selected, timeout_s=timeout)

    def render_answer(self, answer: Answer, collections: list[str] | None) -> tuple[str, dict[str, Any]]:
        lines = [answer.text.strip(), ""]
        cited = [answer.sources[i - 1] for i in answer.cited if 0 < i <= len(answer.sources)]
        if answer.covered and cited:
            lines.append("Sources:")
            for number in answer.cited:
                if 0 < number <= len(answer.sources):
                    hit = answer.sources[number - 1]
                    lines.append(f"[S{number}] {hit.locator()} — collection {hit.collection}, doc_id {hit.doc_id}")
        elif not answer.covered and answer.sources:
            lines.append("Closest passages found (they do not answer the question):")
            for hit in answer.sources[:5]:
                lines.append(f"- {hit.locator()} — collection {hit.collection}")
        scope = ", ".join(collections) if collections else "all collections"
        lines.append("")
        lines.append(
            f"Research: depth {answer.depth}, {answer.retrieval_mode} retrieval over {scope}, "
            f"{len(answer.sources)} passages, {answer.model_calls} model call(s), {answer.elapsed_s}s."
        )
        for note in answer.notes:
            lines.append(f"Note: {note}")
        meta = {
            "depth": answer.depth,
            "covered": answer.covered,
            "verified": answer.verified,
            "retrieval": answer.retrieval_mode,
            "sub_questions": answer.sub_questions,
            "elapsed_s": answer.elapsed_s,
            "model_calls": answer.model_calls,
            "citations": [
                {
                    "id": f"S{n}",
                    "doc_id": answer.sources[n - 1].doc_id,
                    "filename": answer.sources[n - 1].filename,
                    "collection": answer.sources[n - 1].collection,
                    "version": answer.sources[n - 1].version or None,
                    "revision": answer.sources[n - 1].revision,
                    "page": answer.sources[n - 1].page,
                    "section": answer.sources[n - 1].section or None,
                }
                for n in answer.cited
                if 0 < n <= len(answer.sources)
            ],
        }
        return "\n".join(lines).strip(), meta

    # ------------------------------------------------------------ dispatch

    async def call_tool(self, name: str, arguments: dict[str, Any] | None, *, caller: str) -> dict[str, Any]:
        """Run one tool and return an MCP tool result. Every call is audited."""
        args = arguments if isinstance(arguments, dict) else {}
        action = f"tool.{name}"
        try:
            if name == "query":
                timeout = (self.settings.deep_timeout_s if args.get("depth", self.settings.default_depth) == "deep" else self.settings.quick_timeout_s) + 10
                collections = args.get("collections")
                answer = await asyncio.wait_for(
                    self.query(args.get("question", ""), args.get("depth"), collections), timeout=timeout
                )
                text, meta = self.render_answer(answer, collections or None)
                result = text_result(text, meta=meta)
                detail = f"depth={answer.depth} covered={answer.covered} cited={len(answer.cited)} calls={answer.model_calls}"
            elif name == "list_collections":
                result = text_result(await asyncio.wait_for(self.list_collections(), self.settings.list_timeout_s))
                detail = ""
            elif name == "list_documents":
                result = text_result(
                    await asyncio.wait_for(self.list_documents(str(args.get("collection", ""))), self.settings.list_timeout_s)
                )
                detail = ""
            elif name == "get_document":
                coll = args.get("collection")
                result = text_result(
                    await asyncio.wait_for(
                        self.get_document(str(args.get("filename", "")), str(coll) if coll else None),
                        self.settings.list_timeout_s,
                    )
                )
                detail = ""
            else:
                self.audit.record(action, caller=caller, args=args, outcome="unknown-tool")
                raise UnknownTool(name)
        except ToolError as exc:
            self.audit.record(action, caller=caller, args=args, outcome="rejected", detail=str(exc))
            return text_result(f"iraop {name}: {exc}", is_error=True)
        except asyncio.TimeoutError:
            self.audit.record(action, caller=caller, args=args, outcome="timeout")
            return text_result(f"iraop {name}: timed out", is_error=True)
        except UnknownTool:
            raise
        except Exception as exc:  # noqa: BLE001 - report as a tool error, keep the session alive
            log.exception("tool %s failed", name)
            self.audit.record(action, caller=caller, args=args, outcome="error", detail=type(exc).__name__)
            return text_result(f"iraop {name}: internal error ({type(exc).__name__})", is_error=True)
        self.audit.record(action, caller=caller, args=args, outcome="ok", detail=detail)
        return result
