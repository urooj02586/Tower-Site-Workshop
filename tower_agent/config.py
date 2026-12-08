"""Central configuration. Every tunable lives here so components stay testable."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from dotenv import load_dotenv

PROJECT = Path(__file__).resolve().parent.parent          # Tower_Site_Workshop/
KB_DIR = PROJECT / "knowledge_base"
IMAGES_DIR = PROJECT / "images"
DATA_DIR = PROJECT / "data"
EVAL_DIR = PROJECT / "evaluation"
INDEX_DIR = PROJECT / ".index"                             # Chroma store + generated catalogue
RESULTS_DIR = PROJECT / "results"

SITE_REGISTER = DATA_DIR / "site_register.csv"
INCIDENTS = DATA_DIR / "incident_history.csv"
ARTIFACT_CATALOGUE = DATA_DIR / "artifact_catalogue.json"
DIAGRAM_CATALOGUE = INDEX_DIR / "diagram_catalogue.json"   # enriched, generated (source data untouched)

# ---- models -----------------------------------------------------------------------------------
# Free-tier Gemini keys get ~20 requests/day PER MODEL, so we fall through a list on 429/503.
LLM_MODELS = [m.strip() for m in os.environ.get(
    "LLM_MODELS", "gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-3.5-flash").split(",") if m.strip()]
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"      # local, deterministic, no API quota
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"        # as specified (HF also serves ...-L-6-v2)

# ---- retrieval: K selection (rationale in README "Choosing k") ---------------------------------
# Corpus = 27 sections (EM-01..09, TG-01..09, SOP-01..09), one chunk per section.
K_PRE = 8            # per retriever (BM25 and dense), per query facet. ~30% of corpus: a section that
                     # either retriever ranks in its top 8 reaches the reranker. Fused pool stays <= ~16.
K_FINAL = 6          # sections passed to the LLM after cross-encoder rerank. Chosen as the smallest k at
                     # which advanced Recall@k plateaus (`python evaluate.py retrieval`, 10 knowledge
                     # questions): k=4 0.85, k=5 0.93, k=6 0.97, k=7-8 0.97. Six ~550-char sections is
                     # ~3.3 KB of context: cheap for the LLM, while k>6 only adds distractors such as
                     # the other model's A-17 section.
ENSEMBLE_WEIGHTS = {"bm25": 0.5, "dense": 0.5}   # exact codes (A-17 vs A-71) need BM25; paraphrase needs dense
RRF_C = 60
MIN_RERANK_SCORE = -8.0                          # below this a section is noise even if it made the pool

# ---- agent bounds -----------------------------------------------------------------------------
MAX_TOOL_CALLS = 6
MAX_IMAGES_TO_LLM = 2        # attached field photo + at most one reference diagram

# ---- OCR --------------------------------------------------------------------------------------
TESSERACT_CANDIDATES = [
    os.environ.get("TESSERACT_CMD", ""),
    shutil.which("tesseract") or "",
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
]


def tesseract_cmd() -> str | None:
    for c in TESSERACT_CANDIDATES:
        if c and Path(c).exists():
            return c
    return None


def api_key() -> str:
    # The key lives in Build 2/.env for this course; allow a local .env or the environment too.
    for env in (PROJECT / ".env", PROJECT.parent.parent / "Build 2" / ".env"):
        if env.exists():
            load_dotenv(env)
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY (env var or .env) - never hard-code it.")
    return key.strip().strip('"').strip("'")
