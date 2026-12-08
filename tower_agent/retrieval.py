"""Retrieval: BM25 + dense ensemble (weighted Reciprocal Rank Fusion) -> cross-encoder rerank.

`basic_search`   = dense similarity only (the baseline for evaluation).
`advanced_search`= per-facet hybrid retrieval, chunk-ID dedup, multi-facet cross-encoder rerank.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from . import config
from .ingest import LocalEmbeddings, build_vector_store, load_kb_chunks


def tokenize(text: str) -> list[str]:
    """Keep codes intact: "A-17," -> ["a-17", "a", "17"], "NS-200" -> ["ns-200", "ns", "200"].
    The joined token makes A-17 and A-71 lexically distinct; the parts keep partial matching."""
    toks = []
    for t in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()):
        toks.append(t)
        if "-" in t:
            toks.extend(t.split("-"))
    return toks


@dataclass
class Hit:
    doc: Document
    score: float           # cross-encoder logit (advanced) or cosine similarity (basic)

    @property
    def chunk_id(self) -> str:
        return self.doc.metadata["chunk_id"]

    @property
    def section_id(self) -> str:
        return self.doc.metadata["section_id"]


class KnowledgeIndex:
    def __init__(self):
        self.chunks, self.warnings = load_kb_chunks()
        self.by_id = {c.metadata["chunk_id"]: c for c in self.chunks}
        self.by_section = {c.metadata["section_id"]: c for c in self.chunks}
        self.embeddings = LocalEmbeddings()
        self.store = build_vector_store(self.chunks, self.embeddings)
        self.bm25 = BM25Retriever.from_documents(self.chunks, preprocess_func=tokenize, k=config.K_PRE)
        self._reranker = None

    @property
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(config.RERANK_MODEL)
        return self._reranker

    # ---------------------------------------------------------------- primitives
    def dense(self, query: str, k: int) -> list[tuple[Document, float]]:
        res = self.store.similarity_search_with_score(query, k=k)
        return [(self.by_id.get(d.metadata["chunk_id"], d), 1 - dist) for d, dist in res]

    def lexical(self, query: str, k: int) -> list[Document]:
        self.bm25.k = k
        return self.bm25.invoke(query)

    def fuse(self, query: str, k: int = config.K_PRE) -> list[Document]:
        """Weighted RRF; duplicates across retrievers collapse on chunk_id."""
        scores: dict[str, float] = {}
        w_b, w_d = config.ENSEMBLE_WEIGHTS["bm25"], config.ENSEMBLE_WEIGHTS["dense"]
        for rank, d in enumerate(self.lexical(query, k), 1):
            cid = d.metadata["chunk_id"]
            scores[cid] = scores.get(cid, 0) + w_b / (config.RRF_C + rank)
        for rank, (d, _) in enumerate(self.dense(query, k), 1):
            cid = d.metadata["chunk_id"]
            scores[cid] = scores.get(cid, 0) + w_d / (config.RRF_C + rank)
        return [self.by_id[c] for c in sorted(scores, key=scores.get, reverse=True)]

    # ---------------------------------------------------------------- public
    def basic_search(self, query: str, k: int = config.K_FINAL) -> list[Hit]:
        return [Hit(d, s) for d, s in self.dense(query, k)]

    def advanced_search(self, facets: list[str], k: int = config.K_FINAL,
                        min_score: float = config.MIN_RERANK_SCORE) -> list[Hit]:
        """Each facet is retrieved and reranked on its own; winners are interleaved so a
        multi-part question ("meaning + procedure + safety") gets slots for every part."""
        facets = [f for f in dict.fromkeys(facets) if f.strip()] or [""]
        pool: dict[str, Document] = {}
        for f in facets:
            for d in self.fuse(f):
                pool.setdefault(d.metadata["chunk_id"], d)          # chunk-ID dedup
        docs = list(pool.values())
        if not docs:
            return []
        per_facet = []
        for f in facets:
            scores = self.reranker.predict([(f, d.page_content) for d in docs])
            per_facet.append(sorted(zip(docs, map(float, scores)), key=lambda x: -x[1]))
        best = {}
        for ranked in per_facet:
            for d, s in ranked:
                cid = d.metadata["chunk_id"]
                best[cid] = max(best.get(cid, -1e9), s)
        out, seen = [], set()
        for rank in range(len(docs)):
            for ranked in per_facet:
                d, _ = ranked[rank]
                cid = d.metadata["chunk_id"]
                if cid in seen or best[cid] < min_score:
                    continue
                seen.add(cid)
                out.append(Hit(d, best[cid]))
                if len(out) == k:
                    return out
        return out

    def ensure_family(self, hits: list[Hit], prefix: str, query: str, k: int = config.K_FINAL) -> list[Hit]:
        """Metadata-filtered guarantee: if no section of `prefix` (e.g. "SOP") made the top-k, rerank that
        family alone with `query` and swap its best section in for the lowest-ranked hit."""
        if any(h.section_id.startswith(prefix) for h in hits):
            return hits
        family = [c for c in self.chunks if c.metadata["section_id"].startswith(prefix)]
        if not family:
            return hits
        scores = self.reranker.predict([(query, d.page_content) for d in family])
        best_doc, best = max(zip(family, map(float, scores)), key=lambda x: x[1])
        return (hits[: k - 1] if len(hits) >= k else hits) + [Hit(best_doc, best)]

    def get_section(self, section_id: str) -> Document | None:
        """Direct, non-search lookup (used when a tool implements a specific documented rule)."""
        return self.by_section.get(section_id)
