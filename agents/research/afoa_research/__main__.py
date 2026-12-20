# SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
# SPDX-License-Identifier: Apache-2.0
"""Entry point: `python -m afoa_research` or the `afoa-research` script."""

from __future__ import annotations

import uvicorn

from afoa_research.app import build_app
from afoa_research.settings import Settings


def main() -> None:
    settings = Settings.from_env()
    app = build_app(settings)
    # One worker: the embedded index is a single SQLite file with one writer.
    uvicorn.run(app, host="0.0.0.0", port=settings.port, workers=1, log_level="info", access_log=False,
                timeout_keep_alive=75, proxy_headers=False)


if __name__ == "__main__":
    main()
