# SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline fixtures: a small corpus (PDF, Markdown, HTML, text), a fake chat model
and a deterministic embedding endpoint served through respx."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import math
import re
from pathlib import Path

import httpx
import pytest

from afoa_common import LLMClient
from afoa_research.settings import Settings

TOKEN = "test-token-0123456789"
EMBED_URL = "http://embed.test/v1"
DIM = 64


def make_pdf(pages: list[str], outline: list[tuple[str, int]] | None = None, title: str = "") -> bytes:
    """Build a small text PDF by hand (no PDF writer dependency), then add an outline with pypdf."""
    objects: list[bytes] = []
    n = len(pages)
    page_ids = [3 + i * 2 for i in range(n)]
    font_id = 3 + n * 2
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode())
    for i, text in enumerate(pages):
        content_id = page_ids[i] + 1
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_id} 0 R "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>".encode()
        )
        lines = []
        y = 740
        for line in text.split("\n"):
            safe = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            lines.append(f"BT /F1 11 Tf 50 {y} Td ({safe}) Tj ET")
            y -= 16
        stream = "\n".join(lines).encode()
        objects.append(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{number} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        out.write(f"{offset:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    data = out.getvalue()
    if not outline and not title:
        return data
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(data)))
    for heading, page_index in outline or []:
        writer.add_outline_item(title=heading, page_number=page_index)
    if title:
        writer.add_metadata({"/Title": title})
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    dgx = root / "dgx"
    net = root / "networking"
    dgx.mkdir(parents=True)
    net.mkdir(parents=True)
    (dgx / "firmware_guide_v2.3.md").write_text(
        "---\ntitle: Firmware Guide\nversion: 2.3\n---\n"
        "# Firmware Guide\n\nIntro text about the platform firmware.\n\n"
        "## Updating firmware\n\nTo update the BMC firmware run the update tool with the bundle path.\n\n"
        "```\nsudo fwupdate --bundle /path/to/bundle.tar\n```\n\n"
        "## Rollback\n\nA failed update can be rolled back from the recovery console.\n"
    )
    (dgx / "dgx_user_guide.pdf").write_bytes(
        make_pdf(
            [
                "Chapter 1 Overview\nThe DGX system contains eight GPUs connected by NVLink.",
                "Chapter 2 Power\nEach power supply unit is hot swappable.\nReplace a failed PSU without shutdown.",
                "Chapter 3 Thermal\nKeep the inlet temperature below 35 degrees Celsius.",
            ],
            outline=[("Overview", 0), ("Power supplies", 1), ("Thermal limits", 2)],
            title="DGX User Guide",
        )
    )
    (net / "roce_tuning.html").write_text(
        "<html><head><title>RoCE Tuning</title><script>ignore()</script></head><body>"
        "<h1>RoCE Tuning</h1><p>Enable PFC on the switch ports that carry RoCE traffic.</p>"
        "<h2>ECN</h2><p>Configure ECN marking thresholds to avoid congestion collapse.</p>"
        "</body></html>"
    )
    (root / "notes.txt").write_text("General notes.\n\nThe cluster uses a shared parallel filesystem.")
    (root / ".hidden").mkdir()
    (root / ".hidden" / "secret.md").write_text("# hidden\nshould not be indexed")
    return root


def settings_for(tmp_path: Path, corpus: Path, monkeypatch, **overrides) -> Settings:
    for name in list(__import__("os").environ):
        if name.startswith(("CHAT_", "EMBED_", "RERANK_", "NVIDIA_")) or name in {"IRAOP_API_KEY", "AUTH_TOKEN", "EMBEDDING_DIMENSION"}:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("CORPUS_DIR", str(corpus))
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("RESCAN_INTERVAL_S", "0")
    settings = Settings.from_env()
    return dataclasses.replace(settings, **overrides)


def fake_vector(text: str) -> list[float]:
    """Deterministic bag-of-words embedding: similar wording gives similar vectors."""
    vec = [0.0] * DIM
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        bucket = int(hashlib.sha256(token.encode()).hexdigest(), 16) % DIM
        vec[bucket] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


@pytest.fixture
def embed_endpoint(respx_mock):
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        data = [{"index": i, "embedding": fake_vector(t)} for i, t in enumerate(body["input"])]
        return httpx.Response(200, json={"data": data, "model": body["model"]})

    respx_mock.post(f"{EMBED_URL}/embeddings").mock(side_effect=handler)
    return calls


def embed_client() -> LLMClient:
    return LLMClient(base_url=EMBED_URL, model="fake-embed", max_retries=0, timeout_s=5)


class FakeChat:
    """Stands in for LLMClient.chat. Each reply is chosen by a rule on the prompt."""

    def __init__(self, synth=None, plan=None, gaps=None, verify=None, delay: float = 0.0) -> None:
        self.model = "fake-chat"
        self.configured = True
        self.calls: list[list[dict]] = []
        self.synth = synth or (lambda prompt: "Each power supply unit is hot swappable [S1].")
        self.plan = plan or (lambda prompt: json.dumps({"sub_questions": ["How are power supplies replaced?", "What are the thermal limits?"]}))
        self.gaps = gaps or (lambda prompt: json.dumps({"queries": []}))
        self.verify = verify or (lambda prompt: json.dumps({"unsupported": []}))
        self.delay = delay

    async def chat(self, messages, **kwargs) -> str:
        import asyncio

        self.calls.append(messages)
        if self.delay:
            await asyncio.sleep(self.delay)
        user = messages[-1]["content"]
        if "sub_questions" in user:
            return self.plan(user)
        if '{"queries"' in user:
            return self.gaps(user)
        if '"unsupported"' in user:
            return self.verify(user)
        return self.synth(user)

    async def aclose(self) -> None:
        return None
