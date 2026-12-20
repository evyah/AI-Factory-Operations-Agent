# SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json

import httpx
import pytest

from afoa_common import LLMClient
from afoa_research.ingest import Indexer
from afoa_research.models import Embedder, Reranker
from afoa_research.retrieval import Retriever
from afoa_research.store import Store, fts_query

from conftest import EMBED_URL, embed_client


async def _index(tmp_path, corpus, embedder=None):
    store = Store(tmp_path / "idx.sqlite3")
    indexer = Indexer(store, corpus, embedder=embedder)
    job = indexer.submit()
    while job.status in {"queued", "running"}:
        await asyncio.sleep(0.01)
    assert job.status == "succeeded", job.errors
    return store, indexer, job


def test_fts_query_is_injection_safe():
    assert fts_query('power" OR text:* NEAR(') == '"power" OR "text" OR "near"'
    assert fts_query("the of and") == ""


async def test_bm25_only_finds_page_and_section(tmp_path, corpus):
    store, _, _ = await _index(tmp_path, corpus)
    result = await Retriever(store).search("replace a failed PSU power supply", collections=None, top_k=3)
    assert result.mode == "bm25"
    top = result.hits[0]
    assert top.filename == "dgx_user_guide.pdf" and top.page == 2 and top.section == "Power supplies"
    assert "p. 2" in top.locator() and "rev " in top.locator()


async def test_collection_filter(tmp_path, corpus):
    store, _, _ = await _index(tmp_path, corpus)
    result = await Retriever(store).search("firmware PFC ECN", collections=["networking"], top_k=5)
    assert result.hits and {h.collection for h in result.hits} == {"networking"}


async def test_version_label_in_locator_and_boost(tmp_path, corpus):
    store, _, _ = await _index(tmp_path, corpus)
    result = await Retriever(store).search("firmware update 2.3", collections=None, top_k=3)
    top = result.hits[0]
    assert top.version == "2.3" and "version 2.3" in top.locator()
    assert top.signals.get("version_match") == 1.0


async def test_hybrid_retrieval_with_embedding_endpoint(tmp_path, corpus, embed_endpoint):
    embedder = Embedder(embed_client(), dimension=64)
    store, _, job = await _index(tmp_path, corpus, embedder)
    assert job.counts["embedded"] == store.stats()["chunks"]
    assert {c["input_type"] for c in embed_endpoint} == {"passage"}
    result = await Retriever(store, embedder=embedder).search("hot swappable power supply", collections=None, top_k=3)
    assert result.mode == "hybrid"
    assert embed_endpoint[-1]["input_type"] == "query"
    assert result.hits[0].page == 2
    assert "vector" in result.hits[0].signals


async def test_plain_openai_embedding_request_without_input_type(tmp_path, corpus, embed_endpoint):
    embedder = Embedder(embed_client(), input_type=False)
    await _index(tmp_path, corpus, embedder)
    assert all("input_type" not in c for c in embed_endpoint)


async def test_falls_back_to_bm25_when_embedding_endpoint_fails(tmp_path, corpus, respx_mock):
    respx_mock.post(f"{EMBED_URL}/embeddings").mock(return_value=httpx.Response(500, text="down"))
    embedder = Embedder(embed_client())
    store, indexer, job = await _index(tmp_path, corpus, embedder)
    assert job.status == "succeeded" and any("embedding" in e for e in job.errors)
    assert indexer.last_embed_error
    result = await Retriever(store, embedder=embedder).search("thermal inlet temperature", collections=None, top_k=3)
    assert result.mode.startswith("bm25") and result.notes
    assert result.hits[0].section == "Thermal limits"


async def test_dimension_mismatch_is_an_error(tmp_path, corpus, embed_endpoint):
    embedder = Embedder(embed_client(), dimension=4096)
    store, indexer, job = await _index(tmp_path, corpus, embedder)
    assert "4096" in indexer.last_embed_error
    assert store.vector_counts() == {}


async def test_model_change_reembeds(tmp_path, corpus, embed_endpoint):
    store, _, _ = await _index(tmp_path, corpus, Embedder(embed_client()))
    other = Embedder(LLMClient(base_url=EMBED_URL, model="other-embed", max_retries=0))
    indexer = Indexer(store, corpus, embedder=other)
    await indexer.embed_pending()
    assert set(store.vector_counts()) == {"other-embed"}


async def test_nim_reranker_reorders(tmp_path, corpus, respx_mock):
    def rank(request):
        body = json.loads(request.content)
        scores = [10.0 if "Thermal" in p["text"] else 0.0 for p in body["passages"]]
        return httpx.Response(200, json={"rankings": [{"index": i, "logit": s} for i, s in enumerate(scores)]})

    respx_mock.post("http://rerank.test/v1/ranking").mock(side_effect=rank)
    store, _, _ = await _index(tmp_path, corpus)
    reranker = Reranker(LLMClient(base_url="http://rerank.test/v1", model="rr", max_retries=0))
    result = await Retriever(store, reranker=reranker).search("power supply temperature", collections=None, top_k=3)
    assert result.hits[0].section == "Thermal limits"
    assert "rerank" in result.hits[0].signals


@pytest.mark.parametrize("bad", ["", "   "])
async def test_empty_query_returns_nothing(tmp_path, corpus, bad):
    store, _, _ = await _index(tmp_path, corpus)
    assert (await Retriever(store).search(bad, collections=None, top_k=3)).hits == []
