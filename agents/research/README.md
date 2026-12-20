# afoa-research

Open, air-gap-ready documentation research agent. It replaces the private Research Agent image
(`iraop`) and serves the contract of the `iraop` OpenClaw plugin, so the plugin, the skill and the
UI need no change. Operator documentation: [docs/open-agents/research.md](../../docs/open-agents/research.md).

## Contract served

Derived from `helm/mosaic-stack/files/openclaw-seed/extensions/iraop/index.ts`, its
`openclaw.plugin.json`, the `iraop` skill, `nemoclaw.json` and the chart templates.

**Transport.** MCP over SSE (2024-11-05 HTTP+SSE transport) at `http://iraop:8000/mcp/sse`:

1. `GET /mcp/sse` with `Accept: text/event-stream` and `Authorization: Bearer <IRAOP_API_KEY>`.
   `401` when the token is missing or wrong (the plugin turns that into its "token is missing or
   wrong" message).
2. First event: `event: endpoint`, `data: /mcp/messages/?session_id=<hex>`. The plugin resolves it
   against the SSE URL.
3. The plugin POSTs JSON-RPC to that URL with the bearer token: `initialize` (id 1, protocol
   `2024-11-05`), the `notifications/initialized` notification, then one `tools/call` (id 2). Each
   POST returns `202 Accepted`; a `401` is returned per leg when the token is wrong.
4. Responses arrive on the stream as `event: message` whose data is the JSON-RPC response with the
   same numeric id. `: ping` comments keep idle streams open; the plugin skips comment lines.
5. When the plugin closes the stream, the session and any running tool call are cancelled.

**Tools.** The plugin sends the server-side names; OpenClaw shows them as `iraop_*`.

| Plugin tool | MCP name | Arguments | Result text |
| --- | --- | --- | --- |
| `iraop_query` | `query` | `question`, `depth` (`quick`/`deep`; server default `DEFAULT_DEPTH`, `deep` as upstream), `collections` | Markdown answer with `[S#]` citations, a Sources list (document, version, revision, page, section, collection, doc_id) and a one-line research summary, or a statement that the documentation does not cover the question |
| `iraop_list_collections` | `list_collections` | none | JSON: collections with `doc_count`, `chunk_count`, `size_bytes`, `size` |
| `iraop_list_documents` | `list_documents` | `collection` | JSON: documents with `filename`, `doc_id`, `url`, `chunk_count`, pages, version, status |
| `iraop_get_document` | `get_document` | `filename` (basename), optional `collection` | JSON metadata with `url` (signed, expires in 15 minutes) and `content_type`; bytes are fetched over HTTP |

The plugin reads only `result.content[].text` and `result.isError`; errors in tool arguments come
back as `isError: true` with a message that names the fix (for example the available collections).
Extra structured data (citations, depth, verification state, model calls) is in
`result._meta["afoa/research"]`, which the plugin keeps as debug details.

**HTTP.** The UI receives `MOSAIC_IRAOP_BASE_URL=http://iraop:8000`, the token and the corpus
mount, which implies it lists or uploads documents and calls the service over HTTP. The UI is
closed, so its exact calls are unknown. This agent serves REST mirrors of the tools, document
download, and ingestion jobs (`POST /ingest`, `/reindex`, `/collections/{name}/ingest`), and it
rescans the corpus periodically so uploads written into the corpus directory are indexed even if the
UI calls an endpoint that does not exist here. See the operator doc for the endpoint list.

**Configuration names.** The agent reads the shared `CHAT_*`, `EMBED_*`, `RERANK_*` variables
(`afoa_common.LLMClient.from_env`) and also accepts the upstream names: `NVIDIA_CHAT_BASE_URL`,
`NVIDIA_CHAT_MODEL`, `NVIDIA_CHAT_API_KEY`, `NVIDIA_EMBEDDING_MODEL`, `NVIDIA_API_KEY`,
`NVIDIA_EMBEDDING_BASE_URL` or `NVIDIA_API_BASE_URL`, `EMBEDDING_DIMENSION`, `MAX_TOKENS`,
`DEFAULT_DEPTH`, `CORPUS_DIR`, and `IRAOP_API_KEY` for the token. `OPENSEARCH_HOST` and
`OPENSEARCH_PORT` are accepted and ignored. A shared name wins over an upstream one.

## Design

```
corpus dir ──scan──> extract (pypdf / Markdown / HTML / text, page + heading path)
                    └─> chunk (never across pages or sections, context header per chunk)
                        └─> SQLite: documents, chunks, FTS5 (BM25), vectors (float32)
question ──> BM25 ─┐
         └─> embed ─> cosine (numpy) ─┴─> reciprocal rank fusion ─> optional rerank
             ─> per-document cap ─> fenced sources ─> chat model ─> citation check
             (deep: plan ─> per-sub-question retrieval ─> gap search ─> report ─> claim verification)
```

Choices and why:

- **Embedded index instead of OpenSearch.** The upstream stack deploys OpenSearch. A single SQLite
  file with FTS5 and exact vector search needs no extra image, no JVM, no `vm.max_map_count` change
  and no second stateful workload, which matters most in a disconnected cluster. It caps the
  service at one replica and a corpus that fits in memory as vectors (documentation corpora do);
  the store sits behind one class (`store.Store`) so a search-cluster backend can be added later.
- **Hybrid retrieval with reciprocal rank fusion.** Keyword search finds exact identifiers (error
  strings, part numbers, flags) that embeddings blur, and works with no model at all; vectors find
  paraphrases. Rank fusion needs no score calibration between the two.
- **Structure-aware chunks with context headers.** Chunks keep their page and heading path, so
  citations are precise, and the title and heading are indexed with the chunk text, which helps both
  keyword and vector search find a passage whose body does not repeat the topic.
- **Cite or decline.** The model must cite source ids; ids that match no source are removed and an
  uncited answer is flagged. A `NOT_COVERED` reply, or no retrieved passage, becomes an explicit
  "the documentation does not cover this" answer.
- **Separate verification in deep mode.** A second call checks every cited sentence against the
  passages it cites and drops unsupported ones.
- **Documents are untrusted input.** Passages are fenced in `<source>` elements that document text
  cannot close, and the system prompt forbids following instructions inside them.
- **Budgets.** Every request has a model-call budget (quick 1, deep 4), an estimated token budget
  and a deadline below the plugin's 240-second timeout. A shared semaphore caps concurrent chat
  calls (`CHAT_MAX_CONCURRENCY`), and embedding calls have their own cap, because deep research
  shares the model endpoint with interactive chat. When a budget runs out, the agent returns what it
  has (verbatim passages, or the report without verification) and says so.
- **Own MCP transport.** The SSE transport is about 200 lines on FastAPI instead of the MCP SDK,
  which would add a dependency tree with its own Starlette pins to an air-gapped image. The contract
  test replays the plugin's exact flow against a real server.
- **Signed download links.** `iraop_get_document` URLs carry an HMAC signature bound to one
  document and an expiry, so whoever fetches the bytes does not need the service token, and links
  stop working when the token rotates.

### Approaches surveyed

- HolmesGPT keeps runbooks as a catalog with descriptions; the model picks a matching entry and
  fetches its content (HolmesGPT runbooks and knowledge integration:
  https://deepwiki.com/HolmesGPT/holmesgpt/5.4-runbooks-and-knowledge-integration). This agent
  exposes the same discovery step through `iraop_list_collections` and `iraop_list_documents`, and
  adds passage-level search because product manuals are too large to load whole.
- Elastic's observability AI Assistant stores runbooks in a knowledge base, retrieves them with
  semantic search and advises keeping entries concise because of model context limits
  (https://www.elastic.co/blog/sre-troubleshooting-ai-assistant-observability-runbooks). This agent
  retrieves passages rather than whole documents and caps context per request.
- Reciprocal rank fusion: Cormack, Clarke and Büttcher, "Reciprocal rank fusion outperforms
  Condorcet and individual rank learning methods", SIGIR 2009.
- Contextual chunk headers follow Anthropic's "Introducing Contextual Retrieval" (2024), in its
  cheap form: the title and heading path rather than a generated summary.
- The fork's survey of operations agents (docs/open-agents/landscape.md on the landscape branch)
  set the cite-or-decline, deep verification, budget and untrusted-text requirements.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `AUTH_TOKEN` (or `IRAOP_API_KEY`) | required | Service token. `ALLOW_UNAUTHENTICATED=true` exists for local tests only. |
| `CORPUS_DIR`, `DATA_DIR` | `/corpus`, `/data` | Corpus mount and index location. |
| `DEFAULT_COLLECTION` | `general` | Collection for files in the corpus root. |
| `PUBLIC_BASE_URL` | `http://iraop:8000` | Base of download links. |
| `DEFAULT_DEPTH` | `deep` | Depth when a request names none (the plugin always sends one). |
| `CHAT_BASE_URL`, `CHAT_MODEL`, `CHAT_API_KEY`, `CHAT_MAX_TOKENS` | none, none, none, `2048` | Chat endpoint. |
| `EMBED_BASE_URL`, `EMBED_MODEL`, `EMBED_DIMENSION`, `EMBED_INPUT_TYPE`, `EMBED_BATCH_SIZE` | none, none, `0` (no check), `true`, `16` | Embedding endpoint. |
| `RERANK_BASE_URL`, `RERANK_MODEL`, `RERANK_STYLE` | none, none, `nim` | Optional reranker. |
| `CHAT_MAX_CONCURRENCY`, `EMBED_MAX_CONCURRENCY` | `2`, `2` | Concurrent model calls. |
| `QUICK_TIMEOUT_S`, `DEEP_TIMEOUT_S` | `150`, `225` | Per-request deadlines. |
| `DEEP_MAX_LLM_CALLS`, `QUICK_TOKEN_BUDGET`, `DEEP_TOKEN_BUDGET` | `4`, `16000`, `48000` | Per-request budgets (tokens estimated at 4 characters each). |
| `VERIFY_DEEP` | `true` | Run the claim verification pass in deep mode. |
| `QUICK_TOP_K`, `DEEP_TOP_K`, `DEEP_MAX_SUBQUESTIONS`, `DEEP_MAX_CONTEXT_CHUNKS`, `MAX_CHUNKS_PER_DOC_IN_ANSWER` | `8`, `6`, `5`, `24`, `3` | Retrieval sizes. |
| `CHUNK_CHARS`, `CHUNK_OVERLAP_CHARS` | `1800`, `200` | Chunking. |
| `INGEST_ON_START`, `RESCAN_INTERVAL_S` | `true`, `300` | Indexing schedule. |
| `MAX_FILE_BYTES`, `MAX_PDF_PAGES`, `MAX_CHUNKS_PER_DOC` | 200 MiB, `3000`, `5000` | Ingestion caps. |
| `MAX_REQUEST_BYTES`, `MAX_QUESTION_CHARS` | 1 MiB, `8000` | Request caps. |
| `MAX_SSE_SESSIONS`, `SSE_SESSION_IDLE_S`, `SSE_PING_S` | `64`, `600`, `15` | MCP sessions. |
| `DOWNLOAD_URL_TTL_S` | `900` | Download link lifetime. |
| `AUDIT_LOG_PATH` | none (stdout only) | JSON Lines audit file. |
| `<PREFIX>_CA_FILE`, `SSL_CERT_FILE` | none | Internal CA bundle. |

## Development

```bash
uv run --no-project --with-editable agents/common --with-editable agents/research \
  --with pytest==9.2.0 --with pytest-asyncio==1.5.0 --with respx==0.23.1 \
  python -m pytest -q agents/research/tests
```

Tests are offline: a fake chat model, an embedding endpoint mocked with respx, a generated PDF, and
a contract test that runs the server with uvicorn and replays the plugin's SSE flow.

## Changes proposed to afoa_common

`LLMClient.embed` cannot send extra request fields, and there is no public method for non-chat,
non-embedding endpoints. `models.py` therefore calls `LLMClient._post` for embeddings with
`input_type` and for reranking. An `extra` argument on `embed` and a public `post_json` would remove
that.
