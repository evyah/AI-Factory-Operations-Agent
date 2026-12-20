# SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
# SPDX-License-Identifier: Apache-2.0

import time

import pytest
from fastapi.testclient import TestClient

from afoa_common import LLMClient
from afoa_research.app import build_app, build_service
from afoa_research.settings import Settings, apply_compat_env

from conftest import TOKEN, FakeChat, settings_for

AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _unconfigured() -> LLMClient:
    return LLMClient(base_url="", model="")


@pytest.fixture
def client(tmp_path, corpus, monkeypatch):
    settings = settings_for(tmp_path, corpus, monkeypatch, audit_path=str(tmp_path / "audit.jsonl"))
    service = build_service(settings, chat=FakeChat(), embed=_unconfigured(), rerank=_unconfigured())
    app = build_app(settings, service)
    with TestClient(app) as test_client:
        deadline = time.time() + 10
        while service.indexer.busy and time.time() < deadline:
            time.sleep(0.02)
        test_client.service = service
        yield test_client


def test_refuses_to_start_without_a_token(tmp_path, corpus, monkeypatch):
    settings = settings_for(tmp_path, corpus, monkeypatch)
    monkeypatch.delenv("AUTH_TOKEN")
    with pytest.raises(RuntimeError):
        build_app(Settings.from_env(), build_service(settings, chat=_unconfigured(), embed=_unconfigured(), rerank=_unconfigured()))


def test_upstream_env_names_are_accepted():
    environ = {
        "NVIDIA_CHAT_BASE_URL": "http://llm:8000/v1",
        "NVIDIA_CHAT_MODEL": "chat-model",
        "NVIDIA_EMBEDDING_MODEL": "embed-model",
        "EMBEDDING_DIMENSION": "4096",
        "IRAOP_API_KEY": "abc",
        "CHAT_MODEL": "explicit-wins",
    }
    apply_compat_env(environ)
    assert environ["CHAT_BASE_URL"] == "http://llm:8000/v1"
    assert environ["CHAT_MODEL"] == "explicit-wins"
    assert environ["EMBED_MODEL"] == "embed-model"
    assert environ["EMBED_DIMENSION"] == "4096"
    assert environ["AUTH_TOKEN"] == "abc"
    assert "EMBED_BASE_URL" not in environ  # never defaults to a public endpoint


def test_probes_need_no_token(client):
    assert client.get("/healthz").status_code == 200
    ready = client.get("/readyz")
    assert ready.status_code == 200 and "documents" in ready.json()["detail"]


@pytest.mark.parametrize("path", ["/collections", "/status", "/ingest/jobs", "/collections/dgx/documents", "/mcp/sse"])
def test_every_surface_requires_the_token(client, path):
    assert client.get(path).status_code == 401
    assert client.get(path, headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_bearer_and_api_key_both_work(client):
    assert client.get("/collections", headers=AUTH).status_code == 200
    assert client.get("/collections", headers={"X-API-Key": TOKEN}).status_code == 200


def test_denied_calls_are_audited(client, tmp_path):
    client.get("/collections")
    client.get("/collections", headers=AUTH)
    audit = (tmp_path / "audit.jsonl").read_text()
    assert '"outcome": "denied"' in audit
    assert '"action": "tool.list_collections"' in audit
    assert TOKEN not in audit


def test_rest_query_and_listing(client):
    collections = client.get("/collections", headers=AUTH).json()
    assert {c["name"] for c in collections["collections"]} == {"dgx", "networking", "general"}
    assert collections["retrieval"] == "bm25"
    docs = client.get("/collections/dgx/documents", headers=AUTH).json()
    assert {d["filename"] for d in docs["documents"]} == {"dgx_user_guide.pdf", "firmware_guide_v2.3.md"}
    result = client.post("/query", headers=AUTH, json={"question": "power supply hot swap", "depth": "quick"})
    assert result.status_code == 200
    body = result.json()
    assert body["covered"] and body["citations"][0]["page"] == 2 and "Sources:" in body["answer"]
    bad = client.post("/query", headers=AUTH, json={"question": "x", "collections": ["nope"]})
    assert bad.status_code == 400 and "unknown collection" in bad.json()["detail"]


def test_ingest_job_lifecycle(client, corpus):
    (corpus / "dgx" / "new_note.md").write_text("# New\n\nFreshly uploaded knowledge about NVSwitch trays.")
    started = client.post("/collections/dgx/ingest", headers=AUTH)
    assert started.status_code == 202
    job_id = started.json()["id"]
    for _ in range(200):
        status = client.get(f"/ingest/jobs/{job_id}", headers=AUTH).json()
        if status["status"] in {"succeeded", "failed"}:
            break
        time.sleep(0.02)
    assert status["status"] == "succeeded" and status["counts"]["added"] == 1
    assert client.post("/ingest", headers=AUTH, json={"collection": "../etc"}).status_code == 400
    assert client.post("/reindex", headers=AUTH, json={"full": True}).status_code == 202


def test_signed_download_links(client, corpus):
    doc = client.get("/documents", params={"filename": "dgx_user_guide.pdf"}, headers=AUTH).json()
    url = doc["url"]
    assert url.startswith("http://iraop:8000/documents/") and "sig=" in url
    path = url.removeprefix("http://iraop:8000")
    ok = client.get(path)  # no bearer: the signature authorizes this one document
    assert ok.status_code == 200
    assert ok.content == (corpus / "dgx" / "dgx_user_guide.pdf").read_bytes()
    assert ok.headers["content-type"] == "application/pdf"
    tampered = path.replace("sig=", "sig=0")
    assert client.get(tampered).status_code == 401
    bare = path.split("?")[0]
    assert client.get(bare).status_code == 401
    assert client.get(bare, headers=AUTH).status_code == 200
    expired = f"{bare}?exp={int(time.time()) - 5}&sig={path.split('sig=')[1]}"
    assert client.get(expired).status_code == 401
    # Root-level files (default collection) download too.
    notes = client.get("/documents", params={"filename": "notes.txt"}, headers=AUTH).json()
    assert client.get(notes["url"].removeprefix("http://iraop:8000")).status_code == 200


def test_request_size_cap(client):
    big = "x" * (2 * 1024 * 1024)
    assert client.post("/query", headers=AUTH, json={"question": big}).status_code == 413


def test_question_length_cap(client):
    response = client.post("/query", headers=AUTH, json={"question": "q" * 9000})
    assert response.status_code == 400
