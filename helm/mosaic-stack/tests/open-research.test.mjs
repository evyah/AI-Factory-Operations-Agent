// SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import test from "node:test";

const chart = fileURLToPath(new URL("..", import.meta.url));
const OPEN = ["--set", "modules.research.enabled=true", "--set", "researchAgent.enabled=false", "--set", "openAgents.research.enabled=true"];

function render(...args) {
  return execFileSync("helm", ["template", "mosaic", chart, "--namespace", "mosaic-test", ...args], {
    encoding: "utf8",
  });
}

function renderOpen(...args) {
  return render(...OPEN, "--show-only", "templates/open-research.yaml", ...args);
}

function renderFails(...args) {
  const result = spawnSync("helm", ["template", "mosaic", chart, "--namespace", "mosaic-test", ...args], { encoding: "utf8" });
  assert.notEqual(result.status, 0, "render should fail");
  return result.stderr;
}

function documentOf(output, kind, name) {
  const doc = output.split(/^---$/m).find(d => new RegExp(`kind: ${kind}\\s`).test(d) && new RegExp(`name: ${name}\\s`).test(d));
  assert.ok(doc, `missing ${kind} ${name}`);
  return doc;
}

test("default values render no open research objects", () => {
  for (const args of [[], ["--set", "modules.research.enabled=true"]]) {
    const output = render(...args);
    assert.doesNotMatch(output, /app\.kubernetes\.io\/component: open-research/);
    assert.doesNotMatch(output, /iraop-open-data|afoa-research/);
  }
});

test("the private subchart keeps its upstream condition as the fallback", () => {
  const chartYaml = readFileSync(new URL("../Chart.yaml", import.meta.url), "utf8");
  assert.match(chartYaml, /alias: researchAgent[\s\S]*?condition: researchAgent\.enabled,modules\.research\.enabled/);
});

test("enabling the open agent renders the iraop Service, image, Secret and hardened pod", () => {
  const output = renderOpen();
  const service = documentOf(output, "Service", "iraop");
  assert.match(service, /port: 8000\s+targetPort: http/);
  assert.match(service, /app\.kubernetes\.io\/component: open-research/);

  const deployment = documentOf(output, "Deployment", "iraop");
  assert.match(deployment, /image: "ghcr\.io\/evyah\/afoa-research:0\.1\.0"/);
  assert.match(deployment, /replicas: 1\s+strategy:\s+type: Recreate/);
  assert.match(deployment, /automountServiceAccountToken: false/);
  assert.match(deployment, /runAsNonRoot: true\s+runAsUser: 1000\s+runAsGroup: 1000\s+fsGroup: 1000\s+seccompProfile:\s+type: RuntimeDefault/);
  assert.match(deployment, /allowPrivilegeEscalation: false\s+readOnlyRootFilesystem: true\s+capabilities:\s+drop: \["ALL"\]/);
  assert.match(deployment, /name: AUTH_TOKEN\s+valueFrom:\s+secretKeyRef:\s+name: iraop-secrets\s+key: IRAOP_API_KEY/);
  assert.match(deployment, /name: PUBLIC_BASE_URL\s+value: "http:\/\/iraop:8000"/);
  assert.match(deployment, /name: CORPUS_DIR\s+value: "\/cm\/shared\/iraop-corpus"/);
  assert.match(deployment, /name: corpus\s+mountPath: \/cm\/shared\/iraop-corpus\s+readOnly: true/);
  assert.match(deployment, /hostPath:\s+path: \/cm\/shared\/iraop-corpus\s+type: Directory/);
  assert.match(deployment, /name: CHAT_BASE_URL\s+value: "http:\/\/llm-openai-compat:8000\/v1"/);
  assert.match(deployment, /name: CHAT_MODEL\s+value: "qwen3\.8-flash-next"/);
  assert.match(deployment, /path: \/readyz/);
  assert.match(deployment, /path: \/healthz/);
  // No embedding endpoint by default: keyword retrieval, and never a public API.
  assert.doesNotMatch(deployment, /EMBED_BASE_URL|integrate\.api\.nvidia\.com/);

  const secret = documentOf(output, "Secret", "iraop-secrets");
  assert.match(secret, /IRAOP_API_KEY: "[A-Za-z0-9]{48}"/);
  assert.match(documentOf(output, "PersistentVolumeClaim", "iraop-open-data"), /storage: "10Gi"/);
});

test("the plugin, UI and agent share one token Secret", () => {
  const output = render(...OPEN);
  assert.equal((output.match(/kind: Secret\s+metadata:\s+name: iraop-secrets/g) || []).length, 1);
  assert.match(output, /name: IRAOP_API_KEY\s+valueFrom:\s+secretKeyRef:\s+name: iraop-secrets\s+key: IRAOP_API_KEY/);
  assert.match(output, /name: MOSAIC_IRAOP_API_KEY\s+valueFrom:\s+secretKeyRef:\s+name: iraop-secrets\s+key: IRAOP_API_KEY/);
  assert.match(output, /"baseUrl": "http:\/\/iraop:8000\/mcp\/sse"/);
});

test("an existing token Secret is used when createSecret is false", () => {
  const output = renderOpen("--set", "openAgents.research.createSecret=false");
  assert.doesNotMatch(output, /kind: Secret/);
  assert.match(output, /secretKeyRef:\s+name: iraop-secrets\s+key: IRAOP_API_KEY/);
});

test("a site embedding endpoint inherits the upstream model settings", () => {
  const output = renderOpen(
    "--set", "openAgents.research.embeddings.baseUrl=http://embedding.example.internal/v1",
    "--set", "openAgents.research.embeddings.apiKeySecret.name=embed-key",
    "--set", "openAgents.research.embeddings.apiKeySecret.key=token",
    "--set", "openAgents.research.caSecret.name=site-ca",
  );
  assert.match(output, /name: EMBED_BASE_URL\s+value: "http:\/\/embedding\.example\.internal\/v1"/);
  assert.match(output, /name: EMBED_MODEL\s+value: "nvidia\/nemotron-3\.5-embed-8b"/);
  assert.match(output, /name: EMBED_DIMENSION\s+value: "4096"/);
  assert.match(output, /name: EMBED_API_KEY\s+valueFrom:\s+secretKeyRef:\s+name: embed-key\s+key: token/);
  assert.match(output, /name: SSL_CERT_FILE\s+value: \/etc\/afoa-ca\/ca\.crt/);
  assert.match(output, /secretName: site-ca/);
});

test("mirrored images can be pinned by digest", () => {
  const digest = "sha256:" + "a".repeat(64);
  const output = renderOpen(
    "--set", "openAgents.research.image.repository=registry.example.internal/afoa-research",
    "--set", `openAgents.research.image.digest=${digest}`,
  );
  assert.match(output, new RegExp(`image: "registry\\.example\\.internal/afoa-research@${digest}"`));
});

test("a corpus claim and an existing data claim replace the hostPath and generated PVC", () => {
  const output = renderOpen(
    "--set", "openAgents.research.corpus.existingClaim=docs",
    "--set", "openAgents.research.persistence.existingClaim=index",
  );
  assert.doesNotMatch(output, /hostPath:|kind: PersistentVolumeClaim/);
  assert.match(output, /claimName: docs\s+readOnly: true/);
  assert.match(output, /claimName: index/);
});

test("the open agent fails fast on conflicting or missing settings", () => {
  assert.match(
    renderFails("--set", "openAgents.research.enabled=true"),
    /requires modules\.research\.enabled=true/,
  );
  assert.match(
    renderFails("--set", "modules.research.enabled=true", "--set", "openAgents.research.enabled=true"),
    /requires researchAgent\.enabled=false/,
  );
  assert.match(
    renderFails("--set", "modules.research.enabled=true", "--set", "researchAgent.enabled=true", "--set", "openAgents.research.enabled=true"),
    /requires researchAgent\.enabled=false/,
  );
  assert.match(
    renderFails(...OPEN, "--set", "modules.research.secrets.create=true", "--set", "modules.research.secrets.nvidiaApiKey=x"),
    /not both/,
  );
  assert.match(
    renderFails("--set", "modules.research.enabled=true", "--set", "researchAgent.enabled=false"),
    /leaves nothing serving iraop/,
  );
  assert.match(renderFails(...OPEN, "--set", "openAgents.research.reranker.style=other"), /nim or cohere/);
});
