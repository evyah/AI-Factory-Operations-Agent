# SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
# SPDX-License-Identifier: Apache-2.0
"""MCP over SSE (protocol 2024-11-05 HTTP+SSE transport), as the iraop plugin uses it.

1. `GET /mcp/sse` with `Accept: text/event-stream` and the bearer token opens a
   stream. The first event is `event: endpoint` whose data is the session URL
   (`/mcp/messages/?session_id=<id>`), resolved by the client against the SSE URL.
2. The client POSTs JSON-RPC messages to the session URL (bearer token again);
   each POST is answered `202 Accepted` at once.
3. Responses travel back on the stream as `event: message` with the JSON-RPC
   response as data. Comment lines (`: ping`) keep idle connections open.

Long `tools/call` requests run as tasks, so a deep query never blocks the POST,
and they are cancelled when the stream closes.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from afoa_research import SERVICE_NAME, __version__
from afoa_research.tools import TOOL_DEFINITIONS, Service, UnknownTool

log = logging.getLogger(__name__)

SUPPORTED_PROTOCOLS = ("2024-11-05", "2025-03-26", "2025-06-18")
INSTRUCTIONS = (
    "Documentation research over the site's indexed corpus. Answers cite document, version, page or section, "
    "and say when the documentation does not cover a question. Results are documentation, not live observations."
)


@dataclass
class Session:
    id: str
    caller_ip: str
    queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=256))
    client_name: str = ""
    last_seen: float = field(default_factory=time.monotonic)
    tasks: set[asyncio.Task] = field(default_factory=set)
    closed: bool = False

    @property
    def caller(self) -> str:
        return f"{self.client_name or 'mcp-client'}@{self.caller_ip}"

    async def send(self, message: dict[str, Any]) -> None:
        if not self.closed:
            await self.queue.put(message)


class MCPServer:
    def __init__(self, service: Service, authorize, *, max_sessions: int, ping_s: float, idle_s: float, max_body: int) -> None:
        self.service = service
        self.authorize = authorize
        self.max_sessions = max_sessions
        self.ping_s = ping_s
        self.idle_s = idle_s
        self.max_body = max_body
        self.sessions: dict[str, Session] = {}

    # ------------------------------------------------------------ transport

    def router(self, prefix: str = "/mcp") -> APIRouter:
        router = APIRouter()
        router.add_api_route(f"{prefix}/sse", self.open_stream, methods=["GET"], include_in_schema=False)
        router.add_api_route(f"{prefix}/messages/", self.post_message, methods=["POST"], include_in_schema=False)
        router.add_api_route(f"{prefix}/messages", self.post_message, methods=["POST"], include_in_schema=False)
        return router

    def _close(self, session: Session) -> None:
        session.closed = True
        for task in list(session.tasks):
            task.cancel()
        self.sessions.pop(session.id, None)

    def reap_idle(self) -> None:
        now = time.monotonic()
        for session in list(self.sessions.values()):
            if now - session.last_seen > self.idle_s and not session.tasks:
                log.info("closing idle MCP session %s", session.id[:8])
                if not session.queue.full():
                    session.queue.put_nowait({"_close": True})
                self._close(session)

    async def open_stream(self, request: Request) -> Response:
        self.authorize(request, "mcp.connect")
        self.reap_idle()
        if len(self.sessions) >= self.max_sessions:
            raise HTTPException(status_code=503, detail="too many open MCP sessions")
        session = Session(id=secrets.token_hex(16), caller_ip=request.client.host if request.client else "unknown")
        self.sessions[session.id] = session
        # Relative to the SSE URL's origin, as the reference MCP servers send it.
        endpoint = f"{request.url.path.rsplit('/', 1)[0]}/messages/?session_id={session.id}"

        async def events() -> AsyncIterator[str]:
            try:
                yield f"event: endpoint\ndata: {endpoint}\n\n"
                while True:
                    try:
                        message = await asyncio.wait_for(session.queue.get(), timeout=self.ping_s)
                    except asyncio.TimeoutError:
                        if await request.is_disconnected():
                            break
                        yield f": ping - {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n"
                        continue
                    if message.get("_close"):
                        break
                    yield f"event: message\ndata: {json.dumps(message, separators=(',', ':'))}\n\n"
            finally:
                self._close(session)

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
        )

    async def _read_body(self, request: Request) -> bytes:
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > self.max_body:
            raise HTTPException(status_code=413, detail="request body too large")
        body = bytearray()
        async for part in request.stream():
            body.extend(part)
            if len(body) > self.max_body:
                raise HTTPException(status_code=413, detail="request body too large")
        return bytes(body)

    async def post_message(self, request: Request) -> Response:
        self.authorize(request, "mcp.message")
        session_id = request.query_params.get("session_id", "")
        session = self.sessions.get(session_id)
        if session is None:
            return JSONResponse({"error": "unknown or closed session"}, status_code=404)
        body = await self._read_body(request)
        try:
            payload = json.loads(body)
        except (ValueError, UnicodeDecodeError):
            return JSONResponse({"error": "body is not JSON"}, status_code=400)
        messages = payload if isinstance(payload, list) else [payload]
        if not messages or not all(isinstance(m, dict) for m in messages):
            return JSONResponse({"error": "body is not a JSON-RPC message"}, status_code=400)
        session.last_seen = time.monotonic()
        for message in messages:
            if "method" not in message:
                continue  # a response to a server request; this server sends none
            if "id" not in message:
                self._notification(session, message)
                continue
            task = asyncio.get_running_loop().create_task(self._respond(session, message))
            session.tasks.add(task)
            task.add_done_callback(session.tasks.discard)
        return Response("Accepted", status_code=202, media_type="text/plain")

    # ------------------------------------------------------------ JSON-RPC

    def _notification(self, session: Session, message: dict[str, Any]) -> None:
        if message.get("method") == "notifications/cancelled":
            # Cancellation by request id is best-effort; the plugin closes the stream instead.
            log.debug("client cancelled a request in session %s", session.id[:8])

    async def _respond(self, session: Session, message: dict[str, Any]) -> None:
        request_id = message.get("id")
        try:
            result = await self.handle(session, message.get("method", ""), message.get("params") or {})
            reply: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "result": result}
        except JsonRpcError as exc:
            reply = {"jsonrpc": "2.0", "id": request_id, "error": {"code": exc.code, "message": exc.message}}
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            log.exception("MCP request failed")
            reply = {"jsonrpc": "2.0", "id": request_id, "error": {"code": -32603, "message": "internal error"}}
        session.last_seen = time.monotonic()
        await session.send(reply)

    async def handle(self, session: Session, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "initialize":
            info = params.get("clientInfo") if isinstance(params, dict) else None
            if isinstance(info, dict):
                session.client_name = str(info.get("name", ""))[:64]
            requested = params.get("protocolVersion") if isinstance(params, dict) else None
            return {
                "protocolVersion": requested if requested in SUPPORTED_PROTOCOLS else SUPPORTED_PROTOCOLS[0],
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVICE_NAME, "version": __version__},
                "instructions": INSTRUCTIONS,
            }
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": TOOL_DEFINITIONS}
        if method == "resources/list":
            return {"resources": []}
        if method == "prompts/list":
            return {"prompts": []}
        if method == "tools/call":
            if not isinstance(params, dict) or not isinstance(params.get("name"), str):
                raise JsonRpcError(-32602, "tools/call needs params.name")
            arguments = params.get("arguments") or {}
            if not isinstance(arguments, dict):
                raise JsonRpcError(-32602, "tools/call arguments must be an object")
            try:
                return await self.service.call_tool(params["name"], arguments, caller=session.caller)
            except UnknownTool as exc:
                raise JsonRpcError(-32602, f"unknown tool: {exc}") from exc
        raise JsonRpcError(-32601, f"method not found: {method}")


class JsonRpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
