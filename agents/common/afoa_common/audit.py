# SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
# SPDX-License-Identifier: Apache-2.0
"""Append-only JSON Lines audit log.

Every tool call an agent serves is recorded with who asked, what was asked
(arguments hashed, not stored, so secrets and hostnames do not leak into logs)
and how it ended. Records also go to stdout so the cluster's log pipeline
(for example Loki) keeps them even when no volume is mounted.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, default=str).encode()
    return hashlib.sha256(encoded).hexdigest()[:16]


class AuditLog:
    def __init__(self, path: str = "", *, service: str) -> None:
        self._path = Path(path) if path else None
        self._service = service
        self._lock = threading.Lock()
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, action: str, *, caller: str = "", args: Any = None, outcome: str, detail: str = "") -> dict:
        entry = {
            "ts": time.time(),
            "service": self._service,
            "action": action,
            "caller": caller,
            "args_sha256": _digest(args) if args is not None else "",
            "outcome": outcome,
            "detail": detail[:500],
        }
        line = json.dumps(entry, sort_keys=True)
        with self._lock:
            print(f"AUDIT {line}", file=sys.stdout, flush=True)
            if self._path is not None:
                with self._path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
        return entry
