# SPDX-FileCopyrightText: Copyright (c) 2026 AFOA open-agents contributors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import os

from afoa_research.chunking import chunk_blocks
from afoa_research.extract import Block, detect_version, extract
from afoa_research.ingest import Indexer, doc_id_for
from afoa_research.store import Store

from conftest import make_pdf


def test_markdown_keeps_heading_path_front_matter_and_code(corpus):
    doc = extract(corpus / "dgx" / "firmware_guide_v2.3.md")
    assert doc.title == "Firmware Guide"
    assert doc.version == "2.3"
    sections = [b.section for b in doc.blocks]
    assert "Firmware Guide > Updating firmware" in sections
    update = next(b for b in doc.blocks if b.section.endswith("Updating firmware"))
    assert "sudo fwupdate --bundle /path/to/bundle.tar" in update.text


def test_html_sections_skip_scripts(corpus):
    doc = extract(corpus / "networking" / "roce_tuning.html")
    assert doc.title == "RoCE Tuning"
    assert all("ignore()" not in b.text for b in doc.blocks)
    assert any(b.section == "RoCE Tuning > ECN" and "ECN marking" in b.text for b in doc.blocks)


def test_pdf_pages_and_outline_sections(corpus):
    doc = extract(corpus / "dgx" / "dgx_user_guide.pdf")
    assert doc.pages == 3
    assert doc.title == "DGX User Guide"
    power = next(b for b in doc.blocks if "hot swappable" in b.text)
    assert power.page == 2
    assert power.section == "Power supplies"


def test_detect_version():
    assert detect_version("Firmware Guide v2.3") == "2.3"
    assert detect_version("Release 10.24 notes") == "10.24"
    assert detect_version("platform_4.1.0_guide") == "4.1.0"
    assert detect_version("dgx_h100_user_guide") == ""


def test_chunks_never_cross_sections_and_respect_size():
    blocks = [
        Block("alpha " * 400, page=1, headings=["A"]),
        Block("beta paragraph.\n\n" * 50, page=2, headings=["B"]),
    ]
    chunks = chunk_blocks(blocks, size=500, overlap=50)
    assert all(len(c.text) <= 500 for c in chunks)
    assert {c.section for c in chunks if "alpha" in c.text} == {"A"}
    assert {c.page for c in chunks if "beta" in c.text} == {2}
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


async def _scan(indexer, **kwargs):
    job = indexer.submit(**kwargs)
    while job.status in {"queued", "running"}:
        await asyncio.sleep(0.01)
    return job


async def test_ingest_collections_stable_ids_and_incremental(tmp_path, corpus):
    store = Store(tmp_path / "idx.sqlite3")
    indexer = Indexer(store, corpus, embedder=None, default_collection="general")
    job = await _scan(indexer)
    assert job.status == "succeeded", job.errors
    assert job.counts["added"] == 4
    names = {c["name"]: c for c in store.list_collections()}
    assert set(names) == {"dgx", "networking", "general"}
    assert names["dgx"]["doc_count"] == 2 and names["dgx"]["size_bytes"] > 0
    docs = {d.filename: d for d in store.list_documents("dgx")}
    md = docs["firmware_guide_v2.3.md"]
    assert md.doc_id == doc_id_for("dgx", "firmware_guide_v2.3.md")
    assert md.version == "2.3"
    assert docs["dgx_user_guide.pdf"].pages == 3
    assert store.documents_by_filename("secret.md") == []

    job = await _scan(indexer)
    assert job.counts["unchanged"] == 4 and job.counts["added"] == 0

    # Same content, new mtime: hash check keeps it unchanged.
    path = corpus / "dgx" / "firmware_guide_v2.3.md"
    os.utime(path, (1, 1))
    job = await _scan(indexer)
    assert job.counts["unchanged"] == 4

    # Edit: same doc_id, new content.
    path.write_text(path.read_text() + "\n## Verification\n\nCheck the reported version after reboot.\n")
    job = await _scan(indexer, collection="dgx")
    assert job.counts["updated"] == 1
    assert any(d.doc_id == md.doc_id for d in store.list_documents("dgx"))
    assert store.bm25_search("reported version after reboot", ["dgx"], 5)

    # Delete: removed from the index.
    (corpus / "networking" / "roce_tuning.html").unlink()
    job = await _scan(indexer)
    assert job.counts["removed"] == 1
    assert store.list_documents("networking") == []


async def test_failed_and_oversized_files_are_reported(tmp_path, corpus):
    (corpus / "dgx" / "broken.pdf").write_bytes(b"%PDF-1.4 not really a pdf")
    (corpus / "dgx" / "big.txt").write_text("x" * 5000)
    store = Store(tmp_path / "idx.sqlite3")
    indexer = Indexer(store, corpus, embedder=None, max_file_bytes=4000)
    job = await _scan(indexer, collection="dgx")
    assert job.status == "succeeded"
    assert job.counts["skipped"] == 1
    assert any("big.txt" in e for e in job.errors)
    broken = store.documents_by_filename("broken.pdf")
    assert broken and broken[0].status in {"failed", "empty"}


async def test_symlink_outside_corpus_is_ignored(tmp_path, corpus):
    outside = tmp_path / "outside.md"
    outside.write_text("# Outside\nprivate")
    (corpus / "dgx" / "link.md").symlink_to(outside)
    store = Store(tmp_path / "idx.sqlite3")
    indexer = Indexer(store, corpus, embedder=None)
    await _scan(indexer)
    assert store.documents_by_filename("link.md") == []


def test_make_pdf_helper_roundtrip(tmp_path):
    path = tmp_path / "a.pdf"
    path.write_bytes(make_pdf(["hello world"]))
    assert "hello world" in extract(path).blocks[0].text
