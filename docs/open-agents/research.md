# Open research agent

The open research agent replaces the Research Agent that NVIDIA ships only as a private registry
image (service `iraop`). It serves the same contract, so the `iraop` OpenClaw plugin, the `iraop`
skill and the UI work unchanged, and it runs fully disconnected: documents are indexed in the pod,
retrieval works without any model endpoint, and every model endpoint it uses is one you configure.

## What it does

- Indexes a corpus directory (PDF, Markdown, HTML, plain text). Each top-level directory is a
  collection; files directly in the corpus root go to the `general` collection.
- Answers `iraop_query` in two depths:
  - `quick`: one retrieval round and one model call.
  - `deep`: plans sub-questions, retrieves for each, searches once more for gaps, writes a report,
    then a separate verification pass removes any claim its cited passage does not support.
- Cites every claim with document, version and indexed revision, page or section. When the corpus
  does not cover a question, it says so instead of answering from model memory.
- Lists collections and documents, and returns short-lived signed download links for documents.
- Treats document text as untrusted: it is fenced in the prompt and the model is told never to
  follow instructions found inside it.
- Shares the chat endpoint politely: at most `chat.maxConcurrency` model calls at once, and every
  request has a model-call, token and wall-clock budget.

It never inspects the cluster. Answers are documentation, which the skill and the plugin already
label as such.

## Install

The open agent needs the research module (which wires the plugin, skill, UI and token) with the
private subchart turned off:

```bash
helm upgrade aifoa "$MOSAIC_CHART" \
  -n aifoa \
  --reuse-values \
  --set modules.research.enabled=true \
  --set researchAgent.enabled=false \
  --set openAgents.research.enabled=true \
  --set-string researchAgent.iraop.corpus.hostPath=/srv/research-corpus \
  --wait
```

Rendering fails with a clear message if `openAgents.research.enabled=true` is set without
`modules.research.enabled=true` or without `researchAgent.enabled=false`, if both the chart's
managed research Secret and the open agent's Secret are requested, or if `researchAgent.enabled=false`
is set while nothing else serves `iraop`.

### Token

By default the chart generates the Secret named by `researchAgent.iraop.secretName`
(`iraop-secrets`) with one key, `IRAOP_API_KEY`, and keeps its value across upgrades. OpenClaw and
the UI already read that key, so no other change is needed. If you created `iraop-secrets` yourself
(as the upstream instructions do), set `openAgents.research.createSecret=false`; the agent reads
`IRAOP_API_KEY` from it and ignores the other keys.

### Corpus

The agent mounts the same directory the UI mounts: `researchAgent.iraop.corpus.hostPath` on the
node, at `researchAgent.iraop.config.CORPUS_DIR` in the pod, read-only. Use a directory that every
node sees (a shared filesystem), or pin the pod with `openAgents.research.nodeSelector`. To use a
PersistentVolumeClaim instead, set `openAgents.research.corpus.existingClaim`. Files must be
readable by UID 1000.

```
research-corpus/
  platform/           collection "platform"
    user-guide.pdf
    firmware/notes.md
  networking/         collection "networking"
    roce-tuning.html
  release-notes.txt   collection "general"
```

The agent indexes the corpus at startup and rescans it every `rescanIntervalSeconds` (default 300),
so files the UI uploads into the corpus appear without a restart. A rescan only re-reads files
whose size, modification time and content hash changed, and removes documents whose files are
gone. A document keeps its id when its file is edited, so earlier citations and links still point at
it.

Version labels come from a Markdown front matter `version:` field, or from a version in the
document title or file name (`v2.3`, `Release 10.24`, `4.1.0`). Citations also carry the indexed
revision (content hash prefix and modification date), so two copies of a guide can be told apart.

### Index storage

The index (`/data/index.sqlite3`) and the audit log (`/data/audit.jsonl`) live on a 10 GiB
PersistentVolumeClaim by default. Set `openAgents.research.persistence.enabled=false` to use an
emptyDir; the corpus is then indexed again at every start (and embedded again, if embeddings are
on).

### Model endpoints

| Setting | Default | Purpose |
| --- | --- | --- |
| `openAgents.research.chat.baseUrl` / `.model` | the chart's LLM endpoint and served model | Answer synthesis, planning, verification. Without a chat model the agent returns the most relevant passages verbatim. |
| `openAgents.research.chat.maxConcurrency` | `2` | Concurrent calls to the shared chat endpoint. |
| `openAgents.research.embeddings.baseUrl` | empty | Site-run OpenAI-compatible `/embeddings` endpoint. Empty means keyword (BM25) retrieval only. |
| `openAgents.research.embeddings.model` / `.dimension` | `researchAgent.iraop.config.NVIDIA_EMBEDDING_MODEL` / `EMBEDDING_DIMENSION` | Model and expected vector size. |
| `openAgents.research.embeddings.inputType` | `true` | Send `input_type: query/passage`, as NVIDIA retrieval embedding models expect. Set `false` for servers that reject the field. |
| `openAgents.research.reranker.baseUrl` / `.model` / `.style` | empty / empty / `nim` | Optional cross-encoder reranker, NIM `/ranking` or Cohere-style `/rerank`. |
| `*.apiKeySecret.name` / `.key` | empty | Secret holding the endpoint's API key. |
| `openAgents.research.caSecret.name` / `.key` | empty / `ca.crt` | CA bundle for internal TLS endpoints, used as `SSL_CERT_FILE`. Include every CA those endpoints need. |

The chart never sets a public embedding endpoint. The upstream `NVIDIA_API_BASE_URL` value is not
passed to the open agent.

## Air-gapped installation

1. Build the image on a connected machine and push it to your registry:

   ```bash
   docker build -f agents/research/Dockerfile -t registry.example.internal/afoa/afoa-research:0.1.0 agents
   docker push registry.example.internal/afoa/afoa-research:0.1.0
   ```

   All Python dependencies are installed from wheels verified against
   `agents/research/requirements.lock` at build time. The running container downloads nothing.
   Pin the base image by digest with `--build-arg PYTHON_IMAGE=python:3.12-slim@sha256:<digest>`.

2. Point the chart at the mirror, preferably by digest:

   ```bash
   --set openAgents.research.image.repository=registry.example.internal/afoa/afoa-research \
   --set openAgents.research.image.digest=sha256:<digest>
   ```

   This is the only image the open agent adds. It does not need OpenSearch or any other search
   image, and it needs no `vm.max_map_count` change on the nodes.

   The chart still declares the private `iraop-stack` subchart, and `helm dependency build` fetches
   every declared dependency even when it is disabled. Without access to the private registry,
   place an empty stand-in with the same name and version in `charts/` instead, as the repository's
   CI does; it renders nothing because `researchAgent.enabled=false` disables it:

   ```bash
   chart=helm/mosaic-stack
   version="$(awk '/name: iraop-stack/{f=1} f&&/version:/{print $2; exit}' "$chart/Chart.yaml")"
   stub="$(mktemp -d)"
   printf 'apiVersion: v2\nname: iraop-stack\nversion: %s\n' "$version" >"$stub/Chart.yaml"
   helm package "$stub" --destination "$chart/charts"
   ```

3. Optional: point it at a site embedding service, for example an embedding NIM you already
   mirror and run in the cluster:

   ```bash
   --set openAgents.research.embeddings.baseUrl=http://embedding-nim.ai.svc:8000/v1 \
   --set-string openAgents.research.embeddings.model=nvidia/nemotron-3.5-embed-8b \
   --set-string openAgents.research.embeddings.dimension=4096 \
   --set openAgents.research.embeddings.apiKeySecret.name=embedding-api-key \
   --set openAgents.research.embeddings.apiKeySecret.key=token
   ```

   Changing the embedding model needs no manual cleanup: vectors from the previous model are
   dropped and the corpus is embedded again in the background, while keyword search keeps serving.

## Operating it

All endpoints except `/healthz` and `/readyz` need the token as `Authorization: Bearer` or
`X-API-Key`.

| Endpoint | Purpose |
| --- | --- |
| `GET /mcp/sse`, `POST /mcp/messages/?session_id=` | MCP over SSE, used by the plugin. |
| `GET /collections`, `GET /collections/{name}/documents` | Same data as the list tools. |
| `GET /documents?filename=`, `GET /documents/{doc_id}` | Document metadata with a download link. |
| `GET /documents/{doc_id}/download` | File bytes; accepts the token or a valid link signature. |
| `POST /query` | `{"question", "depth", "collections"}`; same answer as `iraop_query`, as JSON. |
| `POST /ingest`, `POST /reindex` | Queue a rescan: `{"collection": "...", "full": false}`. Returns `202` with a job. |
| `POST /collections/{name}/ingest` | Rescan one collection. |
| `GET /ingest/jobs`, `GET /ingest/jobs/{id}` | Job status with added, updated, unchanged, removed, failed and embedded counts. |
| `GET /status` | Document and chunk counts, retrieval mode, embedding state, open sessions. |

```bash
kubectl -n aifoa port-forward svc/iraop 8000:8000 &
TOKEN="$(kubectl -n aifoa get secret iraop-secrets -o jsonpath='{.data.IRAOP_API_KEY}' | base64 -d)"
curl -s -H "Authorization: Bearer $TOKEN" localhost:8000/status
curl -s -X POST -H "Authorization: Bearer $TOKEN" localhost:8000/reindex -d '{"full": true}' -H 'Content-Type: application/json'
```

Every tool call, ingest request, download and rejected credential is written to the audit log with
the caller, a hash of the arguments and the outcome, and also to stdout.

## Limits and known gaps

- One replica. The index is one SQLite file; vectors are searched exactly in memory. This fits
  documentation corpora up to a few hundred thousand chunks (about 1.6 GB of memory for 100,000
  chunks of 4,096-dimension vectors); raise `resources.limits.memory` for large corpora.
- Scanned PDFs without a text layer are listed with status `empty`; there is no OCR.
- Encrypted PDFs are read only when they open with an empty password.
- The UI's own calls to `http://iraop:8000` are not documented publicly. The agent serves the
  endpoints above and picks up uploaded files by rescanning, but a UI feature that relies on an
  undocumented endpoint may not work.
- Each answer is checked for citation tags that match no source; only deep mode runs the separate
  claim verification pass.

See [the agent's README](../../agents/research/README.md) for the design and the contract details.
