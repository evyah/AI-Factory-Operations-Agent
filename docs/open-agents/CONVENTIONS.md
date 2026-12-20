# Open agents: shared conventions

This fork rebuilds the AI Factory Operations Agent components that NVIDIA ships only as private
registry images, so the whole stack can run from open source in a disconnected cluster. Every open
agent follows the rules below so they install, authenticate, log and fail the same way and work
together in one release.

## Ground rules

1. **Clean-room.** Build from the public contract only: the OpenClaw plugins under
   `helm/mosaic-stack/files/openclaw-seed/extensions/`, the skills, the chart templates and values,
   and the documentation in this repository. Never pull, unpack or inspect the private registry
   images, and never copy code or text from them.
2. **Drop-in compatible.** An open agent serves the exact service name, port, paths, tool names,
   request and response shapes that the existing plugin calls. The plugin, the skill and the UI do
   not change. Where the contract is ambiguous, follow what the plugin code does with the response.
3. **Air-gap first.** No network access at runtime except to in-cluster services and endpoints the
   operator configures. No package installs, model downloads or public APIs at startup. Every
   dependency is baked into the image at build time and pinned.
4. **Upstream behavior unchanged.** With default values, the chart renders exactly as upstream does.
   An open agent is opt-in through `openAgents.<name>.enabled`, and chart validation fails if both
   the NVIDIA component and its open replacement are enabled at once.
5. **Read-only by default.** Agents observe and diagnose. Any action that changes a cluster goes
   through the existing edit mode and human approval in OpenClaw, never directly from a service.
6. **Nothing site-specific.** No hostnames, IP ranges, topology, runbooks or credentials of any real
   environment in this public repository. Site content is mounted at install time from the
   operator's own private sources.

## Layout

```
agents/
  common/                 shared library (afoa_common): config, LLM client, auth, audit, app factory
  <name>/
    pyproject.toml        name "afoa-<name>", depends on afoa-common, all versions pinned
    afoa_<name>/          the service package
    tests/                pytest, fully offline (fake LLM, fake backends)
    Dockerfile            build context is agents/: docker build -f agents/<name>/Dockerfile agents
    README.md             what it does, the contract it serves, configuration, limits
docs/open-agents/<name>.md  operator documentation
helm/mosaic-stack/templates/open-<name>.yaml
helm/mosaic-stack/tests/open-<name>.test.mjs
```

Source files start with the contributors' SPDX header (checked by `utils/spdx.test.mjs`):

```
# SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
# SPDX-License-Identifier: Apache-2.0
```

Markdown outside `helm/` must spell out "Base Command Manager"; a repository test rejects the
acronym there.

## Runtime contract shared by every agent

| Concern | Rule |
| --- | --- |
| Language | Python 3.12, FastAPI, async. Use `afoa_common` instead of writing new clients. |
| Image | `python:3.12-slim` base, multi-stage, wheels built at image build time, runs as UID/GID 1000, works with a read-only root filesystem, writes only under `/data` and `/tmp`. |
| Probes | `GET /healthz` (alive) and `GET /readyz` (dependencies reachable) from `create_app`. |
| Auth | `TokenAuth` with a token from a chart-generated Secret. Accept `Authorization: Bearer` and `X-API-Key`. Refuse to start without a token. |
| Chat LLM | `LLMClient.from_env("CHAT")`: `CHAT_BASE_URL` defaults in the chart to the `llm-openai-compat` service, `CHAT_MODEL` to the chart's served model name. |
| Embeddings | `LLMClient.from_env("EMBED")`, pointed at a site-run OpenAI-compatible embedding endpoint. No public default. |
| TLS | `<PREFIX>_CA_FILE` or `SSL_CERT_FILE` for internal CAs. Never disable verification. |
| Audit | `AuditLog` records every tool call: caller, hashed arguments, outcome. |
| Logs | Plain text to stdout. Never log tokens, prompts containing secrets, or full documents. |
| Limits | Every external call has a timeout. Every request has a size cap. Long work runs as a job with a status endpoint, not a blocking request. |

## Helm wiring

- Values live under `openAgents.<name>` with `enabled: false` by default, an `image` block
  (`repository`, `tag`, optional `digest`, `pullPolicy`) so sites can mirror it, `resources`, and
  any agent-specific settings.
- Templates use the existing helpers: `mosaic-stack.image`, `mosaic-stack.imagePullSecrets`,
  `mosaic-stack.nodeSelector`, `mosaic-stack.tolerations`, `mosaic-stack.labels`.
- Pods run with `runAsNonRoot`, `allowPrivilegeEscalation: false`, all capabilities dropped and
  `seccompProfile: RuntimeDefault`.
- The Service keeps the name and port the plugin already calls, so the plugin needs no change.
- Put each agent's fail-fast checks at the top of its own `templates/open-<name>.yaml`, not in the
  shared `validation.yaml`, and edit only your own `openAgents.<name>` block in `values.yaml`, so
  agents built in parallel merge without conflicts. Leave `agents/README.md` to the integrator.

## Testing

- `pytest` per agent, offline, run in CI by the "Test open agents" step for every
  `agents/*/pyproject.toml`.
- Chart render tests in `helm/mosaic-stack/tests/open-<name>.test.mjs`, in the style of the existing
  `chart-render.test.mjs`: default values render no open-agent objects; enabling the agent renders
  the expected Service name and port, image, Secret and security context; enabling both the NVIDIA
  component and the open one fails.
- A contract test per agent that replays the exact requests the plugin sends and checks the
  response fields the plugin reads.

## Git

Each agent is built on its own branch from `open-agents/base` and arrives as its own pull request.
Commits are small and say why. Nothing merges without a human review.
