# SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
# SPDX-License-Identifier: Apache-2.0
"""Embedding and reranking on top of afoa_common.LLMClient.

Both are optional. Without an embedding endpoint the agent runs BM25-only;
without a reranker it ranks with reciprocal rank fusion alone.
"""

from __future__ import annotations

import asyncio
from typing import Any

from afoa_common import LLMClient, LLMError


class Embedder:
    """Embeds passages and queries with an OpenAI-compatible /embeddings endpoint.

    Asymmetric retrieval models (for example NVIDIA's embedding NIMs) need to know
    whether the input is a query or a passage; with `input_type` enabled the field
    is sent, otherwise the plain OpenAI request is used.
    """

    def __init__(
        self, client: LLMClient, *, dimension: int = 0, input_type: bool = True, batch_size: int = 16, max_concurrency: int = 2
    ) -> None:
        self.client = client
        self._gate = asyncio.Semaphore(max(1, max_concurrency))
        self.dimension = dimension
        self.input_type = input_type
        self.batch_size = batch_size

    @property
    def configured(self) -> bool:
        return self.client.configured

    @property
    def model(self) -> str:
        return self.client.model

    async def _embed(self, texts: list[str], kind: str) -> list[list[float]]:
        async with self._gate:
            return await self._embed_unbounded(texts, kind)

    async def _embed_unbounded(self, texts: list[str], kind: str) -> list[list[float]]:
        if not self.input_type:
            vectors = await self.client.embed(texts, batch_size=self.batch_size)
        else:
            vectors = []
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                # LLMClient.embed has no hook for extra request fields yet; see README "Changes proposed".
                data = await self.client._post(  # noqa: SLF001
                    "/embeddings", {"model": self.client.model, "input": batch, "input_type": kind}
                )
                try:
                    items = sorted(data["data"], key=lambda item: item["index"])
                    got = [item["embedding"] for item in items]
                except (KeyError, TypeError) as exc:
                    raise LLMError("embedding response has no data[].embedding") from exc
                if len(got) != len(batch):
                    raise LLMError(f"embedding endpoint returned {len(got)} vectors for {len(batch)} inputs")
                vectors.extend(got)
        if self.dimension:
            for vec in vectors:
                if len(vec) != self.dimension:
                    raise LLMError(
                        f"embedding model {self.model} returned {len(vec)} dimensions, "
                        f"EMBED_DIMENSION is {self.dimension}"
                    )
        return vectors

    async def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return await self._embed(texts, "passage")

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([text], "query"))[0]


class Reranker:
    """Cross-encoder reranking through a NIM-style /ranking or Cohere-style /rerank endpoint."""

    def __init__(self, client: LLMClient, *, style: str = "nim") -> None:
        self.client = client
        self.style = style

    @property
    def configured(self) -> bool:
        return self.client.configured

    async def scores(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        if self.style == "nim":
            payload: dict[str, Any] = {
                "model": self.client.model,
                "query": {"text": query},
                "passages": [{"text": p} for p in passages],
                "truncate": "END",
            }
            data = await self.client._post("/ranking", payload)  # noqa: SLF001
            items, key = data.get("rankings"), "logit"
        else:
            payload = {"model": self.client.model, "query": query, "documents": passages, "top_n": len(passages)}
            data = await self.client._post("/rerank", payload)  # noqa: SLF001
            items, key = data.get("results"), "relevance_score"
        if not isinstance(items, list):
            raise LLMError("rerank response has no rankings/results list")
        out = [float("-inf")] * len(passages)
        for item in items:
            try:
                out[int(item["index"])] = float(item[key])
            except (KeyError, ValueError, TypeError, IndexError) as exc:
                raise LLMError("rerank response item is malformed") from exc
        return out
