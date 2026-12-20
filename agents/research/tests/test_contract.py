# SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
# SPDX-License-Identifier: Apache-2.0
"""Replays the iraop OpenClaw plugin's exact MCP-over-SSE flow against a real server.

Mirrors callMcpTool() in helm/mosaic-stack/files/openclaw-seed/extensions/iraop/index.ts:
GET the SSE URL with `Accept: text/event-stream` and the bearer token, normalise line
endings, split events on blank lines, skip `:` comments, take the `endpoint` event and
resolve it against the SSE URL, POST `initialize` (id 1), the `notifications/initialized`
notification, then `tools/call` (id 2) and match `event: message` responses by numeric
id. Checks the fields the plugin reads: `result.content[].text` and `result.isError`.
"""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from urllib.parse import urljoin

import httpx
import pytest
import uvicorn

from afoa_common import LLMClient
from afoa_research.app import build_app, build_service

from conftest import TOKEN, FakeChat, settings_for

PLUGIN_TOOL_NAMES = {"iraop_query": "query", "iraop_list_collections": "list_collections",
                     "iraop_list_documents": "list_documents", "iraop_get_document": "get_document"}


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def server(tmp_path, corpus, monkeypatch):
    port = _free_port()
    settings = settings_for(
        tmp_path, corpus, monkeypatch, public_base_url=f"http://127.0.0.1:{port}", sse_ping_s=0.2
    )
    unconfigured = LLMClient(base_url="", model="")
    service = build_service(settings, chat=FakeChat(), embed=unconfigured, rerank=unconfigured)
    app = build_app(settings, service)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="on")
    srv = uvicorn.Server(config)
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not srv.started and time.time() < deadline:
        time.sleep(0.02)
    while service.indexer.busy and time.time() < deadline:
        time.sleep(0.02)
    yield f"http://127.0.0.1:{port}", service, app
    srv.should_exit = True
    thread.join(timeout=5)


async def call_mcp_tool(sse_url: str, tool: str, args: dict, api_key: str = TOKEN, timeout: float = 30, method: str = "tools/call"):
    """Python port of the plugin's callMcpTool()."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    async with httpx.AsyncClient(timeout=timeout) as client:
        async with client.stream("GET", sse_url, headers={"Accept": "text/event-stream", **headers}) as stream:
            if stream.status_code != 200:
                return {"connect_status": stream.status_code}
            pending: dict[int, asyncio.Future] = {}
            session: asyncio.Future = asyncio.get_running_loop().create_future()
            seen_comments: list[str] = []

            async def pump():
                buffer = ""
                async for chunk in stream.aiter_text():
                    buffer += chunk
                    buffer = buffer.replace("\r\n", "\n").replace("\r", "\n")
                    while "\n\n" in buffer:
                        raw, buffer = buffer.split("\n\n", 1)
                        event, data = "message", ""
                        for line in raw.split("\n"):
                            if line.startswith(":"):
                                seen_comments.append(line)
                                continue
                            if line.startswith("event:"):
                                event = line[6:].strip()
                            elif line.startswith("data:"):
                                value = line[5:]
                                data += value[1:] if value.startswith(" ") else value
                        if event == "endpoint":
                            session.set_result(urljoin(sse_url, data.strip()))
                        elif event == "message" and data:
                            msg = json.loads(data)
                            if isinstance(msg.get("id"), int) and msg["id"] in pending:
                                pending.pop(msg["id"]).set_result(msg)

            pump_task = asyncio.create_task(pump())
            session_url = await asyncio.wait_for(session, timeout)
            next_id = 1

            async def post(body):
                return await client.post(session_url, json=body, headers={"Content-Type": "application/json", **headers})

            async def rpc(method, params=None):
                nonlocal next_id
                request_id = next_id
                next_id += 1
                fut = asyncio.get_running_loop().create_future()
                pending[request_id] = fut
                response = await post({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
                assert response.is_success, response.status_code
                return await asyncio.wait_for(fut, timeout)

            try:
                init = await rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                                                "clientInfo": {"name": "openclaw-iraop-plugin", "version": "0.1.0"}})
                notified = await post({"jsonrpc": "2.0", "method": "notifications/initialized"})
                assert notified.is_success
                params = {"name": tool, "arguments": args} if method == "tools/call" else {}
                reply = await rpc(method, params)
                return {"init": init, "reply": reply, "session_url": session_url, "comments": seen_comments}
            finally:
                pump_task.cancel()


def _text(result: dict) -> str:
    return "\n".join(item["text"] for item in result["content"] if isinstance(item, dict) and "text" in item)


def test_plugin_flow_query_quick(server):
    base, _, _ = server
    out = asyncio.run(call_mcp_tool(f"{base}/mcp/sse", "query", {"question": "Can a failed PSU be replaced without shutdown?", "depth": "quick"}))
    assert out["session_url"].startswith(f"{base}/mcp/messages/?session_id=")
    assert out["init"]["result"]["protocolVersion"] == "2024-11-05"
    assert out["init"]["result"]["serverInfo"]["name"] == "iraop"
    result = out["reply"]["result"]
    assert isinstance(result["content"], list) and result["isError"] is False
    text = _text(result)
    assert "[S1]" in text and "dgx_user_guide.pdf" in text and "p. 2" in text
    assert result["_meta"]["afoa/research"]["citations"][0]["page"] == 2


def test_plugin_flow_query_deep_and_collection_filter(server):
    base, _, _ = server
    out = asyncio.run(call_mcp_tool(f"{base}/mcp/sse", "query", {"question": "PSU replacement and thermal limits", "depth": "deep", "collections": ["dgx"]}))
    result = out["reply"]["result"]
    assert result["isError"] is False
    assert result["_meta"]["afoa/research"]["depth"] == "deep"


def test_plugin_flow_not_covered(server):
    base, _, _ = server
    out = asyncio.run(call_mcp_tool(f"{base}/mcp/sse", "query", {"question": "etcd quorum leader election", "depth": "quick"}))
    result = out["reply"]["result"]
    assert result["isError"] is False
    assert "does not cover" in _text(result)


def test_plugin_flow_listing_and_download(server, corpus):
    base, _, _ = server
    sse = f"{base}/mcp/sse"
    collections = json.loads(_text(asyncio.run(call_mcp_tool(sse, "list_collections", {}))["reply"]["result"]))
    assert {c["name"] for c in collections["collections"]} == {"dgx", "networking", "general"}
    assert all({"doc_count", "size_bytes"} <= set(c) for c in collections["collections"])

    documents = json.loads(_text(asyncio.run(call_mcp_tool(sse, "list_documents", {"collection": "dgx"}))["reply"]["result"]))
    pdf = next(d for d in documents["documents"] if d["filename"] == "dgx_user_guide.pdf")
    assert {"filename", "doc_id", "url", "chunk_count"} <= set(pdf)

    doc = json.loads(_text(asyncio.run(call_mcp_tool(sse, "get_document", {"filename": "dgx_user_guide.pdf"}))["reply"]["result"]))
    assert doc["doc_id"] == pdf["doc_id"] and doc["content_type"] == "application/pdf"
    response = httpx.get(doc["url"])  # fetched over HTTP, as the tool description says
    assert response.status_code == 200
    assert response.content == (corpus / "dgx" / "dgx_user_guide.pdf").read_bytes()


def test_plugin_flow_errors_are_iserror_content(server):
    base, _, _ = server
    out = asyncio.run(call_mcp_tool(f"{base}/mcp/sse", "get_document", {"filename": "../etc/passwd"}))
    assert out["reply"]["result"]["isError"] is True
    out = asyncio.run(call_mcp_tool(f"{base}/mcp/sse", "list_documents", {"collection": "missing"}))
    assert out["reply"]["result"]["isError"] is True and "Available" in _text(out["reply"]["result"])
    out = asyncio.run(call_mcp_tool(f"{base}/mcp/sse", "no_such_tool", {}))
    assert out["reply"]["error"]["code"] == -32602


def test_plugin_connect_without_or_with_wrong_token_is_401(server):
    base, _, _ = server
    assert asyncio.run(call_mcp_tool(f"{base}/mcp/sse", "list_collections", {}, api_key=""))["connect_status"] == 401
    assert asyncio.run(call_mcp_tool(f"{base}/mcp/sse", "list_collections", {}, api_key="wrong"))["connect_status"] == 401


def test_session_post_requires_the_token_and_a_live_session(server):
    base, _, _ = server

    async def flow():
        async with httpx.AsyncClient(timeout=10) as client:
            async with client.stream("GET", f"{base}/mcp/sse", headers={"Authorization": f"Bearer {TOKEN}"}) as stream:
                endpoint: asyncio.Future = asyncio.get_running_loop().create_future()

                async def reader():
                    buffer = ""
                    async for chunk in stream.aiter_text():  # keep consuming, as the plugin's pump does
                        buffer += chunk
                        if "\n\n" in buffer and not endpoint.done():
                            line = [x for x in buffer.split("\n") if x.startswith("data:")][0]
                            endpoint.set_result(line[5:].strip())

                task = asyncio.create_task(reader())
                url = urljoin(f"{base}/mcp/sse", await asyncio.wait_for(endpoint, 5))
                auth = {"Authorization": f"Bearer {TOKEN}"}
                body = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
                codes = (
                    (await client.post(url, json=body)).status_code,
                    (await client.post(f"{base}/mcp/messages/?session_id=nope", json=body, headers=auth)).status_code,
                    (await client.post(url, content=b"not json", headers=auth)).status_code,
                    (await client.post(url, content=b"x" * (2 * 1024 * 1024), headers=auth)).status_code,
                    (await client.post(url, json=body, headers=auth)).status_code,
                )
                task.cancel()
                return codes

    assert asyncio.run(flow()) == (401, 404, 400, 413, 202)


def test_keepalive_comments_are_sent_while_idle(server):
    base, _, _ = server

    async def flow():
        async with httpx.AsyncClient(timeout=10) as client:
            async with client.stream("GET", f"{base}/mcp/sse", headers={"Authorization": f"Bearer {TOKEN}"}) as stream:
                buffer = ""
                started = time.time()
                async for chunk in stream.aiter_text():
                    buffer += chunk
                    if ": ping" in buffer or time.time() - started > 3:
                        break
                return buffer

    assert ": ping" in asyncio.run(flow())


def test_tools_list_matches_the_plugin_tools(server):
    base, _, _ = server
    out = asyncio.run(call_mcp_tool(f"{base}/mcp/sse", "list_collections", {}, method="tools/list"))
    tools = {t["name"]: t for t in out["reply"]["result"]["tools"]}
    assert set(tools) == set(PLUGIN_TOOL_NAMES.values())
    assert tools["query"]["inputSchema"]["properties"]["depth"]["enum"] == ["quick", "deep"]
