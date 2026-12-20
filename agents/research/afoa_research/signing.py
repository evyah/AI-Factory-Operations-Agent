# SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
# SPDX-License-Identifier: Apache-2.0
"""Short-lived signed download links.

`iraop_get_document` returns a URL that the caller fetches over HTTP. Whoever
fetches it may not hold the service token, so the link carries an expiring HMAC
signature bound to one document (the same pattern as object-store presigned
URLs). The key is derived from the service token, so rotating the token
invalidates every link. Requests with the bearer token work without a signature.
"""

from __future__ import annotations

import hashlib
import hmac
import time


class LinkSigner:
    def __init__(self, token: str, ttl_s: int = 900) -> None:
        self._key = hmac.new(token.encode(), b"iraop-download-v1", hashlib.sha256).digest() if token else b""
        self.ttl_s = max(30, ttl_s)

    @property
    def enabled(self) -> bool:
        return bool(self._key)

    def _mac(self, doc_id: str, expires: int) -> str:
        return hmac.new(self._key, f"{doc_id}:{expires}".encode(), hashlib.sha256).hexdigest()[:32]

    def sign(self, doc_id: str, now: float | None = None) -> tuple[int, str]:
        expires = int((now or time.time()) + self.ttl_s)
        return expires, self._mac(doc_id, expires)

    def check(self, doc_id: str, expires: str | int | None, signature: str | None, now: float | None = None) -> bool:
        if not self.enabled or not expires or not signature:
            return False
        try:
            expires_at = int(expires)
        except (TypeError, ValueError):
            return False
        if expires_at < (now or time.time()) or expires_at > (now or time.time()) + self.ttl_s + 60:
            return False
        return hmac.compare_digest(self._mac(doc_id, expires_at), signature)
