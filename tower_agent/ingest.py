"""Ingestion: knowledge base -> section chunks with deterministic IDs -> Chroma (idempotent).

Chunk ID = "<SECTION>#<sha1(source|section|normalized_text)[:8]>", e.g. "EM-02#3f9a1c2b".
  * same content -> same ID on every run, so re-indexing upserts instead of duplicating;
  * fused BM25 + dense results collapse on the ID;
  * the section prefix makes citations human-checkable and maps chunks to evaluation sections.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from . import config

SECTION_RE = re.compile(r"^((?:EM|TG|SOP)-\d{2})\s*\|\s*(.+)$", re.M)
REVISION_RE = re.compile(r"Revision\s+([\d.]+)")
# Accept naming variations, e.g. safety_escalation_sop.txt / _faq.txt / _fas.txt.
KB_ROLES = {"equipment_manual": "EM", "troubleshooting_guide": "TG", "safety_escalation": "SOP"}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def make_chunk_id(source: str, section_id: str, text: str) -> str:
    digest = hashlib.sha1(f"{source}|{section_id}|{normalize(text)}".encode("utf-8")).hexdigest()[:8]
    return f"{section_id}#{digest}"


def discover_kb_files() -> tuple[dict[str, Path], list[str]]:
    """Map role -> file, tolerating filename variations. Returns (found, warnings)."""
    found, warnings = {}, []
    if not config.KB_DIR.exists():
        return found, [f"knowledge_base/ directory missing at {config.KB_DIR}"]
    for path in sorted(config.KB_DIR.glob("*.txt")):
        role = next((r for key, r in KB_ROLES.items() if path.stem.lower().startswith(key)), None)
        if role is None:  # fall back to sniffing section prefixes
            m = SECTION_RE.search(path.read_text(encoding="utf-8", errors="replace"))
            role = m.group(1).split("-")[0] if m else None
        if role and role not in found:
            found[role] = path
    for role in ("EM", "TG", "SOP"):
        if role not in found:
            warnings.append(f"No knowledge-base file found for {role} sections; answers will lack them.")
    return found, warnings


def load_kb_chunks() -> tuple[list[Document], list[str]]:
    files, warnings = discover_kb_files()
    chunks: dict[str, Document] = {}
    for role, path in files.items():
        text = path.read_text(encoding="utf-8", errors="replace")
        rev = REVISION_RE.search(text)
        rel = path.relative_to(config.PROJECT).as_posix()
        matches = list(SECTION_RE.finditer(text))
        for i, m in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            body = text[m.end():end].strip()
            section_id, title = m.group(1), m.group(2).strip()
            content = f"{section_id} | {title}\n{body}"
            cid = make_chunk_id(rel, section_id, content)
            chunks[cid] = Document(page_content=content, metadata={
                "chunk_id": cid, "section_id": section_id, "title": title, "source_file": rel,
                "revision": rev.group(1) if rev else "unknown", "source_type": "knowledge_base"})
    return list(chunks.values()), warnings


# ---------------------------------------------------------------------------------- embeddings
class LocalEmbeddings(Embeddings):
    """sentence-transformers wrapper (avoids langchain-huggingface version coupling)."""

    def __init__(self, model_name: str = config.EMBED_MODEL):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()


def build_vector_store(chunks: list[Document], embeddings: Embeddings, collection: str = "tower_kb"):
    """Idempotent upsert keyed by chunk ID; stale IDs (edited sections) are deleted."""
    from langchain_chroma import Chroma

    store = Chroma(collection_name=collection, embedding_function=embeddings,
                   persist_directory=str(config.INDEX_DIR / "chroma"),
                   collection_metadata={"hnsw:space": "cosine"})
    existing = set(store.get()["ids"])
    wanted = {c.metadata["chunk_id"] for c in chunks}
    if stale := sorted(existing - wanted):
        store.delete(ids=stale)
    if new := [c for c in chunks if c.metadata["chunk_id"] not in existing]:
        store.add_documents(new, ids=[c.metadata["chunk_id"] for c in new])
    return store


# ---------------------------------------------------------------------------------- tariff OCR
def tariff_ocr_chunks(image_path: Path) -> list[Document]:
    """Tesseract OCR of an image-based tariff/reference table -> one chunk per table row.

    The Tower pack ships no tariff image, so this runs only when one is supplied
    (`python run_agent.py ingest --tariff-image path.png`) and its chunks are tagged
    source_type="tariff_ocr" so they can be filtered or audited separately."""
    from .vision import ocr_lines

    rel = image_path.name
    lines = [ln for ln in ocr_lines(image_path) if len(ln) > 3]
    docs = []
    for i, line in enumerate(lines):
        section = f"OCR-{image_path.stem.upper()}-{i:02d}"
        cid = make_chunk_id(rel, section, line)
        docs.append(Document(page_content=f"{section} | OCR row from {rel}\n{line}", metadata={
            "chunk_id": cid, "section_id": section, "title": f"OCR row {i}", "source_file": rel,
            "revision": "ocr", "source_type": "tariff_ocr"}))
    return docs
