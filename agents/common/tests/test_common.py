# SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
# SPDX-License-Identifier: Apache-2.0

import json

import httpx
import pytest
import respx
from fastapi import Depends
from fastapi.testclient import TestClient

from afoa_common import AuditLog, LLMClient, LLMError, TokenAuth, create_app, env_bool, env_int


def test_env_helpers(monkeypatch):
    monkeypatch.setenv("X_INT", "7")
    monkeypatch.setenv("X_BOOL", "yes")
    assert env_int("X_INT", 1) == 7
    assert env_int("X_MISSING", 3) == 3
    assert env_bool("X_BOOL", False) is True
    monkeypatch.setenv("X_BAD", "maybe")
    with pytest.raises(RuntimeError):
        env_bool("X_BAD", False)


def _app(auth: TokenAuth):
    app = create_app("test", "0.0.0")

    @app.get("/secret", dependencies=[Depends(auth)])
    async def secret():
        return {"ok": True}

    return TestClient(app)


def test_token_auth_accepts_bearer_and_api_key():
    client = _app(TokenAuth("s3cret"))
    assert client.get("/secret").status_code == 401
    assert client.get("/secret", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/secret", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert client.get("/secret", headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.get("/healthz").json()["status"] == "ok"


def test_token_auth_requires_token_unless_explicitly_open():
    with pytest.raises(RuntimeError):
        TokenAuth("")
    assert _app(TokenAuth("", allow_unauthenticated=True)).get("/secret").status_code == 200


def test_audit_hashes_args(tmp_path, capsys):
    log = AuditLog(str(tmp_path / "audit.jsonl"), service="svc")
    entry = log.record("query", caller="openclaw", args={"host": "gpu-node-17"}, outcome="ok")
    stored = json.loads((tmp_path / "audit.jsonl").read_text().strip())
    assert stored == entry
    assert "gpu-node-17" not in (tmp_path / "audit.jsonl").read_text()
    assert "AUDIT" in capsys.readouterr().out


@respx.mock
async def test_chat_and_embed():
    respx.post("http://llm/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={"choices": [{"message": {"content": " hi "}}]})
    )
    respx.post("http://llm/v1/embeddings").mock(
        side_effect=lambda request: httpx.Response(
            200,
            json={"data": [{"index": i, "embedding": [float(i)]} for i, _ in enumerate(json.loads(request.content)["input"])][::-1]},
        )
    )
    client = LLMClient(base_url="http://llm/v1", model="m", api_key="EMPTY", max_retries=0)
    assert await client.chat([{"role": "user", "content": "x"}]) == "hi"
    assert await client.embed(["a", "b", "c"], batch_size=2) == [[0.0], [1.0], [0.0]]
    sent = respx.calls[0].request
    assert "authorization" not in sent.headers
    await client.aclose()


@respx.mock
async def test_chat_retries_then_fails(monkeypatch):
    monkeypatch.setattr("afoa_common.llm.asyncio.sleep", lambda *_: _noop())
    route = respx.post("http://llm/v1/chat/completions").mock(return_value=httpx.Response(503, text="busy"))
    client = LLMClient(base_url="http://llm/v1", model="m", max_retries=2)
    with pytest.raises(LLMError, match="503"):
        await client.chat([{"role": "user", "content": "x"}])
    assert route.call_count == 3


async def _noop():
    return None


async def test_unconfigured_client_fails_clearly():
    with pytest.raises(LLMError, match="not configured"):
        await LLMClient(base_url="", model="").chat([])


@respx.mock
async def test_embed_extra_and_post_json():
    route = respx.post("http://llm/v1/embeddings").mock(
        return_value=httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})
    )
    respx.post("http://llm/v1/ranking").mock(return_value=httpx.Response(200, json={"rankings": []}))
    client = LLMClient(base_url="http://llm/v1", model="m", max_retries=0)
    assert await client.embed(["a"], extra={"input_type": "query"}) == [[1.0]]
    assert json.loads(route.calls[0].request.content)["input_type"] == "query"
    assert await client.post_json("/ranking", {"q": 1}) == {"rankings": []}
    await client.aclose()
