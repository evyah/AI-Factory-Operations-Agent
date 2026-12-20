# SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
# SPDX-License-Identifier: Apache-2.0
"""HTTP surface of the open research agent.

- `/mcp/sse` + `/mcp/messages/`: the MCP contract the iraop plugin calls.
- REST mirrors of the tools, ingestion jobs and signed document downloads.
- `/healthz`, `/readyz` from afoa_common.create_app.
Everything except the probes needs the service token.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse

from afoa_common import AuditLog, LLMClient, TokenAuth, create_app

from afoa_research import SERVICE_NAME, __version__
from afoa_research.ingest import COLLECTION_RE, Indexer
from afoa_research.mcp_sse import MCPServer
from afoa_research.models import Embedder, Reranker
from afoa_research.research import Researcher
from afoa_research.retrieval import Retriever
from afoa_research.settings import Settings
from afoa_research.signing import LinkSigner
from afoa_research.store import Store, fts5_available
from afoa_research.tools import CONTENT_TYPES, Service, ToolError

log = logging.getLogger(__name__)


def build_service(
    settings: Settings,
    *,
    chat: LLMClient | None = None,
    embed: LLMClient | None = None,
    rerank: LLMClient | None = None,
) -> Service:
    if not fts5_available():
        raise RuntimeError("this Python's SQLite has no FTS5 support; the image must ship SQLite with FTS5")
    chat = chat if chat is not None else LLMClient.from_env("CHAT")
    embed = embed if embed is not None else LLMClient.from_env("EMBED")
    rerank = rerank if rerank is not None else LLMClient.from_env("RERANK")
    store = Store(settings.data_dir / "index.sqlite3")
    embedder = (
        Embedder(
            embed,
            dimension=settings.embed_dimension,
            input_type=settings.embed_input_type,
            batch_size=settings.embed_batch_size,
            max_concurrency=settings.embed_max_concurrency,
        )
        if embed.configured
        else None
    )
    reranker = Reranker(rerank, style=settings.rerank_style) if rerank.configured else None
    indexer = Indexer(
        store,
        settings.corpus_dir,
        embedder=embedder,
        default_collection=settings.default_collection,
        max_file_bytes=settings.max_file_bytes,
        max_pdf_pages=settings.max_pdf_pages,
        max_chunks_per_doc=settings.max_chunks_per_doc,
        chunk_chars=settings.chunk_chars,
        chunk_overlap_chars=settings.chunk_overlap_chars,
    )
    retriever = Retriever(store, embedder=embedder, reranker=reranker, max_per_doc=settings.max_chunks_per_doc_in_answer)
    researcher = Researcher(
        retriever,
        chat if chat.configured else None,
        model_gate=asyncio.Semaphore(settings.chat_max_concurrency),
        max_tokens=settings.chat_max_tokens,
        quick_top_k=settings.quick_top_k,
        deep_top_k=settings.deep_top_k_per_question,
        deep_max_subquestions=settings.deep_max_subquestions,
        deep_max_context_chunks=settings.deep_max_context_chunks,
        deep_max_calls=settings.deep_max_llm_calls,
        quick_token_budget=settings.quick_token_budget,
        deep_token_budget=settings.deep_token_budget,
        verify_deep=settings.verify_deep,
    )
    log.info(
        "retrieval: %s; chat model: %s; reranker: %s",
        f"hybrid (embedding model {embedder.model})" if embedder else "BM25 only (no embedding endpoint configured)",
        chat.model if chat.configured else "none (extractive answers)",
        rerank.model if reranker else "none",
    )
    return Service(
        settings=settings,
        store=store,
        indexer=indexer,
        researcher=researcher,
        audit=AuditLog(settings.audit_path, service=SERVICE_NAME),
        signer=LinkSigner(settings.auth_token, settings.download_url_ttl_s),
    )


def build_app(settings: Settings | None = None, service: Service | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    auth = TokenAuth(settings.auth_token, allow_unauthenticated=settings.allow_unauthenticated)
    service = service or build_service(settings)
    background: list[asyncio.Task] = []

    async def rescan_loop() -> None:
        while True:
            await asyncio.sleep(settings.rescan_interval_s)
            if not service.indexer.busy:
                service.indexer.submit()

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        if settings.ingest_on_start:
            service.indexer.submit()
        if settings.rescan_interval_s > 0:
            background.append(asyncio.create_task(rescan_loop()))
        try:
            yield
        finally:
            for task in background + list(service.indexer._tasks):  # noqa: SLF001
                task.cancel()
            for client in (service.researcher.chat, getattr(service.indexer.embedder, "client", None)):
                if client is not None:
                    await client.aclose()
            if service.researcher.retriever.reranker is not None:
                await service.researcher.retriever.reranker.client.aclose()

    async def ready() -> tuple[bool, str]:
        try:
            stats = await asyncio.to_thread(service.store.stats)
        except Exception as exc:  # noqa: BLE001
            return False, f"index unavailable: {type(exc).__name__}"
        if not settings.corpus_dir.is_dir():
            return False, f"corpus directory {settings.corpus_dir} is not mounted"
        return True, f"{stats['documents']} documents, {stats['chunks']} chunks"

    app = create_app(SERVICE_NAME, __version__, ready_check=ready, lifespan=lifespan)
    app.state.service = service

    def authorize(request: Request, action: str) -> None:
        try:
            auth.check(request)
        except HTTPException:
            service.audit.record(
                "auth", caller=request.client.host if request.client else "", outcome="denied", detail=action
            )
            raise

    def caller(request: Request) -> str:
        return f"http@{request.client.host if request.client else 'unknown'}"

    @app.middleware("http")
    async def cap_request_size(request: Request, call_next):
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > settings.max_request_bytes:
            return JSONResponse({"detail": "request body too large"}, status_code=413)
        return await call_next(request)

    mcp = MCPServer(
        service,
        authorize,
        max_sessions=settings.max_sessions,
        ping_s=settings.sse_ping_s,
        idle_s=settings.session_idle_s,
        max_body=settings.max_request_bytes,
    )
    app.include_router(mcp.router("/mcp"))
    app.include_router(mcp.router(""))  # /sse and /messages/ for generic MCP clients
    app.state.mcp = mcp

    def tool_payload(result: dict[str, Any]) -> JSONResponse:
        """REST mirrors return the tool's JSON body (or 400 with the tool error)."""
        text = result["content"][0]["text"]
        if result.get("isError"):
            return JSONResponse({"detail": text}, status_code=400)
        return JSONResponse(content=json.loads(text))

    # ------------------------------------------------------------ REST mirrors of the tools

    @app.get("/collections")
    async def collections(request: Request):
        authorize(request, "collections")
        return tool_payload(await service.call_tool("list_collections", {}, caller=caller(request)))

    @app.get("/collections/{collection}/documents")
    async def collection_documents(collection: str, request: Request):
        authorize(request, "documents")
        return tool_payload(await service.call_tool("list_documents", {"collection": collection}, caller=caller(request)))

    @app.get("/documents")
    async def document_by_name(filename: str, request: Request, collection: str | None = None):
        authorize(request, "document")
        args = {"filename": filename} | ({"collection": collection} if collection else {})
        return tool_payload(await service.call_tool("get_document", args, caller=caller(request)))

    @app.post("/query")
    async def query(request: Request, body: dict = Body(...)):
        authorize(request, "query")
        args = {k: body[k] for k in ("question", "depth", "collections") if k in body}
        try:
            answer = await service.query(args.get("question", ""), args.get("depth"), args.get("collections"))
        except ToolError as exc:
            service.audit.record("tool.query", caller=caller(request), args=args, outcome="rejected", detail=str(exc))
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        text, meta = service.render_answer(answer, args.get("collections"))
        service.audit.record("tool.query", caller=caller(request), args=args, outcome="ok", detail=f"covered={answer.covered}")
        return {"answer": text, **meta}

    # ------------------------------------------------------------ downloads

    @app.get("/documents/{doc_id}")
    async def document_meta(doc_id: str, request: Request):
        authorize(request, "document")
        doc = await asyncio.to_thread(service.store.get_document, doc_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="unknown document")
        return service.doc_summary(doc)

    @app.get("/documents/{doc_id}/download")
    async def download(doc_id: str, request: Request, exp: str | None = None, sig: str | None = None):
        signed = service.signer.check(doc_id, exp, sig)
        if not signed:
            authorize(request, "download")
        doc = await asyncio.to_thread(service.store.get_document, doc_id)
        path = None
        if doc is not None:
            root = settings.corpus_dir.resolve()
            candidate = (root / doc.corpus_path).resolve()
            if candidate.is_file() and candidate.is_relative_to(root):
                path = candidate
        outcome = "ok" if path else "not-found"
        service.audit.record(
            "download", caller=caller(request), args={"doc_id": doc_id}, outcome=outcome, detail="signed" if signed else "token"
        )
        if path is None:
            raise HTTPException(status_code=404, detail="unknown document or file no longer in the corpus")
        return FileResponse(path, media_type=CONTENT_TYPES.get(doc.kind, "application/octet-stream"), filename=doc.filename)

    # ------------------------------------------------------------ ingestion

    async def start_ingest(request: Request, collection: str | None, full: bool) -> JSONResponse:
        if collection is not None and not COLLECTION_RE.match(collection):
            raise HTTPException(status_code=400, detail="invalid collection name")
        job = service.indexer.submit(collection, full=full)
        service.audit.record(
            "ingest", caller=caller(request), args={"collection": collection, "full": full}, outcome="queued", detail=job.id
        )
        return JSONResponse(job.as_dict() | {"status_url": f"/ingest/jobs/{job.id}"}, status_code=202)

    @app.post("/ingest")
    @app.post("/reindex")
    async def ingest(request: Request, body: dict | None = Body(default=None)):
        authorize(request, "ingest")
        body = body or {}
        collection = body.get("collection")
        return await start_ingest(request, str(collection) if collection else None, bool(body.get("full", False)))

    @app.post("/collections/{collection}/ingest")
    @app.post("/collections/{collection}/reindex")
    async def ingest_collection(collection: str, request: Request, full: bool = False):
        authorize(request, "ingest")
        return await start_ingest(request, collection, full)

    @app.get("/ingest/jobs")
    async def jobs(request: Request):
        authorize(request, "ingest.status")
        return {"jobs": [j.as_dict() for j in sorted(service.indexer.jobs.values(), key=lambda j: j.created_at, reverse=True)]}

    @app.get("/ingest/jobs/{job_id}")
    async def job_status(job_id: str, request: Request):
        authorize(request, "ingest.status")
        job = service.indexer.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="unknown job")
        return job.as_dict()

    @app.get("/status")
    async def status(request: Request):
        authorize(request, "status")
        stats = await asyncio.to_thread(service.store.stats)
        embedder = service.indexer.embedder
        return {
            "service": SERVICE_NAME,
            "version": __version__,
            "index": stats,
            "retrieval": "hybrid" if embedder else "bm25",
            "embedding_model": embedder.model if embedder else None,
            "embedding_vectors": await asyncio.to_thread(service.store.vector_counts),
            "last_embedding_error": service.indexer.last_embed_error or None,
            "chat_configured": service.researcher.can_synthesize,
            "indexing": service.indexer.busy,
            "open_mcp_sessions": len(mcp.sessions),
        }

    return app

