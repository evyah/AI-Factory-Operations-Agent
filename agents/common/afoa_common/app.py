# SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
# SPDX-License-Identifier: Apache-2.0
"""FastAPI app factory with the probes and logging every agent shares."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

from fastapi import FastAPI
from fastapi.responses import JSONResponse

ReadyCheck = Callable[[], Awaitable[tuple[bool, str]]]


def create_app(name: str, version: str, *, ready_check: ReadyCheck | None = None, **kwargs) -> FastAPI:
    """Return an app with /healthz (process alive) and /readyz (dependencies reachable)."""
    logging.basicConfig(level=logging.INFO, format=f"%(asctime)s {name} %(levelname)s %(name)s: %(message)s")
    app = FastAPI(title=name, version=version, **kwargs)

    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> dict:
        return {"status": "ok", "service": name, "version": version}

    @app.get("/readyz", include_in_schema=False)
    async def readyz() -> JSONResponse:
        if ready_check is None:
            return JSONResponse({"status": "ready"})
        ok, detail = await ready_check()
        return JSONResponse({"status": "ready" if ok else "not-ready", "detail": detail}, status_code=200 if ok else 503)

    return app
