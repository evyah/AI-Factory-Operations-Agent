# SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
# SPDX-License-Identifier: Apache-2.0
#
# Open research agent (serves the iraop contract). Build context is agents/:
#   docker build -f agents/research/Dockerfile -t afoa-research:0.1.0 agents
# Every dependency is resolved, hash-checked and baked in at build time; the
# running container needs no network access except to the endpoints configured.
# Pin the base image by digest for reproducible builds:
#   --build-arg PYTHON_IMAGE=python:3.12-slim@sha256:<digest>

ARG PYTHON_IMAGE=python:3.12-slim

FROM ${PYTHON_IMAGE} AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /src
COPY research/requirements.lock /src/requirements.lock
# Third-party wheels, verified against the hashes in the lock file.
RUN python -m pip download --require-hashes --only-binary=:all: --dest /wheels -r /src/requirements.lock
COPY common /src/common
COPY research /src/research
# The two local packages, without re-resolving their dependencies.
RUN python -m pip wheel --no-deps --wheel-dir /wheels /src/common /src/research

FROM ${PYTHON_IMAGE}
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HOME=/tmp DATA_DIR=/data CORPUS_DIR=/corpus PORT=8000
COPY --from=build /wheels /wheels
COPY research/requirements.lock /tmp/requirements.lock
# The sqlite3 check fails the build, not the pod, if this Python's SQLite lacks FTS5 (needed for BM25).
RUN python -m pip install --no-index --find-links /wheels --require-hashes -r /tmp/requirements.lock \
 && python -m pip install --no-index --no-deps /wheels/afoa_common-*.whl /wheels/afoa_research-*.whl \
 && python -m pip check \
 && rm -rf /wheels /tmp/requirements.lock \
 && python -c "import sqlite3; sqlite3.connect(':memory:').execute('CREATE VIRTUAL TABLE t USING fts5(x)')" \
 && groupadd --gid 1000 app \
 && useradd --uid 1000 --gid 1000 --no-create-home --home-dir /data --shell /usr/sbin/nologin app \
 && mkdir -p /data /corpus \
 && chown 1000:1000 /data
USER 1000:1000
WORKDIR /data
EXPOSE 8000
# Writes only to /data (index, optional audit log) and /tmp; works with a read-only root filesystem.
ENTRYPOINT ["python", "-m", "afoa_research"]
