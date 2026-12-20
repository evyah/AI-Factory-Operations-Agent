# SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
# SPDX-License-Identifier: Apache-2.0
"""Configuration from environment variables.

The open agent reads the shared CHAT_* / EMBED_* names used by every open agent,
and also accepts the names the upstream research agent's values use
(NVIDIA_CHAT_BASE_URL, NVIDIA_EMBEDDING_MODEL, EMBEDDING_DIMENSION, CORPUS_DIR, ...)
so an existing `researchAgent.iraop.config` block keeps working.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from afoa_common import env, env_bool, env_float, env_int

log = logging.getLogger(__name__)

# shared name -> upstream-compatible names, first one set wins
_COMPAT: dict[str, tuple[str, ...]] = {
    "CHAT_BASE_URL": ("NVIDIA_CHAT_BASE_URL",),
    "CHAT_MODEL": ("NVIDIA_CHAT_MODEL",),
    "CHAT_API_KEY": ("NVIDIA_CHAT_API_KEY",),
    "EMBED_BASE_URL": ("NVIDIA_EMBEDDING_BASE_URL", "NVIDIA_API_BASE_URL"),
    "EMBED_MODEL": ("NVIDIA_EMBEDDING_MODEL",),
    "EMBED_API_KEY": ("NVIDIA_API_KEY",),
    "EMBED_DIMENSION": ("EMBEDDING_DIMENSION",),
    "CHAT_MAX_TOKENS": ("MAX_TOKENS",),
    "AUTH_TOKEN": ("IRAOP_API_KEY", "API_TOKEN"),
}

# Upstream settings that only make sense for the closed agent's OpenSearch backend.
_IGNORED = ("OPENSEARCH_HOST", "OPENSEARCH_PORT")


def apply_compat_env(environ: os._Environ | dict | None = None) -> None:
    """Copy upstream-style variables onto the shared names when the shared name is unset."""
    environ = os.environ if environ is None else environ
    for shared, legacy_names in _COMPAT.items():
        if (environ.get(shared) or "").strip():
            continue
        for legacy in legacy_names:
            value = (environ.get(legacy) or "").strip()
            if value:
                environ[shared] = value
                break
    # An embedding model without an endpoint would silently do nothing; an endpoint
    # without a model is a configuration error that LLMClient.configured reports.
    for name in _IGNORED:
        if (environ.get(name) or "").strip():
            log.info("%s is set but ignored: the open research agent uses its embedded index", name)


@dataclass(frozen=True)
class Settings:
    auth_token: str
    allow_unauthenticated: bool
    corpus_dir: Path
    data_dir: Path
    default_collection: str
    public_base_url: str
    default_depth: str
    embed_dimension: int
    embed_input_type: bool
    embed_batch_size: int
    chat_max_tokens: int
    rerank_style: str
    # ingestion
    ingest_on_start: bool
    rescan_interval_s: float
    max_file_bytes: int
    max_pdf_pages: int
    max_chunks_per_doc: int
    chunk_chars: int
    chunk_overlap_chars: int
    # retrieval and answering
    quick_top_k: int
    deep_top_k_per_question: int
    deep_max_subquestions: int
    deep_max_context_chunks: int
    max_chunks_per_doc_in_answer: int
    quick_timeout_s: float
    deep_timeout_s: float
    list_timeout_s: float
    max_question_chars: int
    max_request_bytes: int
    chat_max_concurrency: int
    embed_max_concurrency: int
    deep_max_llm_calls: int
    quick_token_budget: int
    deep_token_budget: int
    verify_deep: bool
    # MCP transport
    max_sessions: int
    session_idle_s: float
    sse_ping_s: float
    download_url_ttl_s: int
    audit_path: str
    port: int

    @classmethod
    def from_env(cls) -> "Settings":
        apply_compat_env()
        depth = env("DEFAULT_DEPTH", "deep").lower()
        if depth not in {"quick", "deep"}:
            raise RuntimeError(f"DEFAULT_DEPTH must be quick or deep, got {depth!r}")
        rerank_style = env("RERANK_STYLE", "nim").lower()
        if rerank_style not in {"nim", "cohere"}:
            raise RuntimeError(f"RERANK_STYLE must be nim or cohere, got {rerank_style!r}")
        port = env_int("PORT", 8000)
        return cls(
            auth_token=env("AUTH_TOKEN"),
            allow_unauthenticated=env_bool("ALLOW_UNAUTHENTICATED", False),
            corpus_dir=Path(env("CORPUS_DIR", "/corpus")),
            data_dir=Path(env("DATA_DIR", "/data")),
            default_collection=env("DEFAULT_COLLECTION", "general"),
            public_base_url=env("PUBLIC_BASE_URL", f"http://iraop:{port}").rstrip("/"),
            default_depth=depth,
            embed_dimension=env_int("EMBED_DIMENSION", 0),
            embed_input_type=env_bool("EMBED_INPUT_TYPE", True),
            embed_batch_size=max(1, env_int("EMBED_BATCH_SIZE", 16)),
            chat_max_tokens=env_int("CHAT_MAX_TOKENS", 2048),
            rerank_style=rerank_style,
            ingest_on_start=env_bool("INGEST_ON_START", True),
            rescan_interval_s=env_float("RESCAN_INTERVAL_S", 300.0),
            max_file_bytes=env_int("MAX_FILE_BYTES", 200 * 1024 * 1024),
            max_pdf_pages=env_int("MAX_PDF_PAGES", 3000),
            max_chunks_per_doc=env_int("MAX_CHUNKS_PER_DOC", 5000),
            chunk_chars=env_int("CHUNK_CHARS", 1800),
            chunk_overlap_chars=env_int("CHUNK_OVERLAP_CHARS", 200),
            quick_top_k=env_int("QUICK_TOP_K", 8),
            deep_top_k_per_question=env_int("DEEP_TOP_K", 6),
            deep_max_subquestions=env_int("DEEP_MAX_SUBQUESTIONS", 5),
            deep_max_context_chunks=env_int("DEEP_MAX_CONTEXT_CHUNKS", 24),
            max_chunks_per_doc_in_answer=env_int("MAX_CHUNKS_PER_DOC_IN_ANSWER", 3),
            quick_timeout_s=env_float("QUICK_TIMEOUT_S", 150.0),
            deep_timeout_s=env_float("DEEP_TIMEOUT_S", 225.0),
            list_timeout_s=env_float("LIST_TIMEOUT_S", 25.0),
            max_question_chars=env_int("MAX_QUESTION_CHARS", 8000),
            max_request_bytes=env_int("MAX_REQUEST_BYTES", 1024 * 1024),
            chat_max_concurrency=max(1, env_int("CHAT_MAX_CONCURRENCY", 2)),
            embed_max_concurrency=max(1, env_int("EMBED_MAX_CONCURRENCY", 2)),
            deep_max_llm_calls=max(1, env_int("DEEP_MAX_LLM_CALLS", 4)),
            quick_token_budget=env_int("QUICK_TOKEN_BUDGET", 16000),
            deep_token_budget=env_int("DEEP_TOKEN_BUDGET", 48000),
            verify_deep=env_bool("VERIFY_DEEP", True),
            max_sessions=env_int("MAX_SSE_SESSIONS", 64),
            session_idle_s=env_float("SSE_SESSION_IDLE_S", 600.0),
            sse_ping_s=env_float("SSE_PING_S", 15.0),
            download_url_ttl_s=env_int("DOWNLOAD_URL_TTL_S", 900),
            audit_path=env("AUDIT_LOG_PATH", ""),
            port=port,
        )
