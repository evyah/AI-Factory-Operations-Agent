# SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
# SPDX-License-Identifier: Apache-2.0
"""Minimal async client for OpenAI-compatible chat and embedding endpoints.

In the chart, chat goes through the `llm-openai-compat` service, which already
smooths over differences between vLLM and external endpoints. Embeddings go to
whatever OpenAI-compatible embedding endpoint the site runs (for example an
embedding NIM). Nothing here calls a public API by default.
"""

from __future__ import annotations

import asyncio
import random
import ssl
from dataclasses import dataclass, field
from typing import Any

import httpx

from afoa_common.config import env, env_float, env_int

_RETRYABLE = {408, 409, 425, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """The model endpoint failed or returned something unusable."""


@dataclass
class LLMClient:
    base_url: str
    model: str
    api_key: str = ""
    ca_file: str = ""
    timeout_s: float = 300.0
    max_retries: int = 3
    _client: httpx.AsyncClient | None = field(default=None, init=False, repr=False)

    @classmethod
    def from_env(cls, prefix: str) -> "LLMClient":
        """Build a client from <PREFIX>_BASE_URL, _MODEL, _API_KEY, _CA_FILE, _TIMEOUT_S, _MAX_RETRIES."""
        return cls(
            base_url=env(f"{prefix}_BASE_URL"),
            model=env(f"{prefix}_MODEL"),
            api_key=env(f"{prefix}_API_KEY"),
            ca_file=env(f"{prefix}_CA_FILE") or env("SSL_CERT_FILE"),
            timeout_s=env_float(f"{prefix}_TIMEOUT_S", 300.0),
            max_retries=env_int(f"{prefix}_MAX_RETRIES", 3),
        )

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.model)

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            verify: Any = True
            if self.ca_file:
                verify = ssl.create_default_context(cafile=self.ca_file)
            headers = {"Content-Type": "application/json"}
            # "EMPTY" is the conventional placeholder for keyless vLLM; never send it as a credential.
            if self.api_key and self.api_key != "EMPTY":
                headers["Authorization"] = f"Bearer {self.api_key}"
            self._client = httpx.AsyncClient(
                base_url=self.base_url.rstrip("/"),
                headers=headers,
                timeout=self.timeout_s,
                verify=verify,
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        """POST to any path under the base URL with the shared auth, TLS, timeout and retry rules.

        For endpoints beyond chat and embeddings, such as /ranking or /rerank.
        """
        return await self._post(path, payload)

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.configured:
            raise LLMError("LLM endpoint is not configured (base URL and model are required)")
        last_error = ""
        for attempt in range(self.max_retries + 1):
            try:
                response = await self._http().post(path, json=payload)
            except httpx.TransportError as exc:
                last_error = f"transport error: {exc}"
            else:
                if response.status_code < 400:
                    try:
                        return response.json()
                    except ValueError as exc:
                        raise LLMError(f"{path} returned non-JSON content") from exc
                last_error = f"HTTP {response.status_code}: {response.text[:500]}"
                if response.status_code not in _RETRYABLE:
                    break
            if attempt < self.max_retries:
                await asyncio.sleep(min(30.0, (2**attempt) + random.random()))
        raise LLMError(f"{path} failed: {last_error}")

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
        response_format: dict[str, Any] | None = None,
        extra: dict[str, Any] | None = None,
    ) -> str:
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if temperature is not None:
            payload["temperature"] = temperature
        if response_format is not None:
            payload["response_format"] = response_format
        if extra:
            payload.update(extra)
        data = await self._post("/chat/completions", payload)
        try:
            content = data["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("chat response has no choices[0].message") from exc
        return content.strip()

    async def embed(
        self, texts: list[str], *, batch_size: int = 32, extra: dict[str, Any] | None = None
    ) -> list[list[float]]:
        """Embed texts in batches. `extra` adds request fields some servers need, e.g. NIM's input_type."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            payload: dict[str, Any] = {"model": self.model, "input": batch}
            if extra:
                payload.update(extra)
            data = await self._post("/embeddings", payload)
            try:
                items = sorted(data["data"], key=lambda item: item["index"])
                vectors.extend(item["embedding"] for item in items)
            except (KeyError, TypeError) as exc:
                raise LLMError("embedding response has no data[].embedding") from exc
            if len(items) != len(batch):
                raise LLMError(f"embedding endpoint returned {len(items)} vectors for {len(batch)} inputs")
        return vectors
