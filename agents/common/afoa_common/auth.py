# SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared-token authentication for agent HTTP and MCP surfaces.

The chart generates one token per service and mounts it into both the service
and the OpenClaw plugin that calls it. Plugins send it either as
`Authorization: Bearer <token>` or `X-API-Key: <token>`; both are accepted.
"""

from __future__ import annotations

import hmac

from fastapi import HTTPException, Request, status


class TokenAuth:
    def __init__(self, token: str, *, allow_unauthenticated: bool = False) -> None:
        if not token and not allow_unauthenticated:
            raise RuntimeError("an auth token is required; set allow_unauthenticated only for local tests")
        self._token = token

    def check(self, request: Request) -> None:
        if not self._token:
            return
        presented = request.headers.get("x-api-key", "")
        authorization = request.headers.get("authorization", "")
        if not presented and authorization.lower().startswith("bearer "):
            presented = authorization[7:].strip()
        if not presented or not hmac.compare_digest(presented.encode(), self._token.encode()):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="missing or wrong token",
                headers={"WWW-Authenticate": "Bearer"},
            )

    async def __call__(self, request: Request) -> None:
        self.check(request)
