# SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared building blocks for the open AFOA agents.

Every open agent imports from here instead of rolling its own LLM client,
auth check or health endpoints, so they behave the same way in the cluster.
"""

from afoa_common.app import create_app
from afoa_common.audit import AuditLog
from afoa_common.auth import TokenAuth
from afoa_common.config import env, env_bool, env_float, env_int, require_env
from afoa_common.llm import LLMClient, LLMError

__all__ = [
    "AuditLog",
    "LLMClient",
    "LLMError",
    "TokenAuth",
    "create_app",
    "env",
    "env_bool",
    "env_float",
    "env_int",
    "require_env",
]
