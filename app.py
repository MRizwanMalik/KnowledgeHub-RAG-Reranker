"""
Production RAG: bi-encoder retrieval + cross-encoder reranking + local HF grounded generation.
"""
from __future__ import annotations

import pickle
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.hf_cache import ensure_hf_cache_writable

ensure_hf_cache_writable()

import faiss
import numpy as np
import streamlit as st
from sentence_transformers import CrossEncoder, SentenceTransformer

from shared.production_ui import (
    admin_panel,
    app_footer,
    app_header,
    configure_page,
    loading,
    render_citations,
    sidebar_brand,
    status_row,
)
from shared.live_data import fetch_arxiv_papers
from shared.local_llm import DEFAULT_MODEL_KEY, MODEL_CATALOG, rag_generate
from shared.streamlit_llm import admin_model_picker, get_llm

BASE_DIR = Path(__file__).resolve().parent
CORPUS_PATH = BASE_DIR / "sample_corpus.txt"
INDEX_PATH = BASE_DIR / "faiss_index.pkl"
BI_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"

SYSTEM_PROMPT = "Answer using only the bullet context. If insufficient, say what is missing."


@st.cache_data(show_spinner=False)
def load_chunks() -> list[str]:
    if not CORPUS_PATH.exists():
        return []
    raw = CORPUS_PATH.read_text(encoding="utf-8")
    parts = re.split(r"\n\s*\n", raw.strip())
    return [p.strip() for p in parts if p.strip()]


@st.cache_resource
def models():
    bi = SentenceTransformer(BI_ENCODER)
    ce = CrossEncoder(RERANKER)
    return bi, ce


def build_faiss(texts: list[str], bi: SentenceTransformer):
    emb = bi.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(np.asarray(emb, dtype=np.float32))
    return index, emb


def load_or_build_index(texts: list[str], bi: SentenceTransformer, corpus_mtime: float):
    if INDEX_PATH.exists():
        with open(INDEX_PATH, "rb") as f:
            cached = pickle.load(f)
        if cached.get("mtime") == corpus_mtime and cached.get("n") == len(texts):
            index = faiss.IndexFlatIP(cached["dim"])
            index.add(np.asarray(cached["emb"], dtype=np.float32))
            return index
    index, emb = build_faiss(texts, bi)
    with open(INDEX_PATH, "wb") as f:
        pickle.dump({"mtime": corpus_mtime, "n": len(texts), "dim": emb.shape[1], "emb": emb}, f)
    return index


def retrieve_then_rerank(
    query: str,
    texts: list[str],
    index,
    bi: SentenceTransformer,
    ce: CrossEncoder,
    retrieve_k: int = 12,
    rerank_k: int = 4,
):
    q = bi.encode([query], normalize_embeddings=True)
    bi_scores, idxs = index.search(np.asarray(q, dtype=np.float32), min(retrieve_k, len(texts)))
    cand_idx = [int(i) for i in idxs[0] if 0 <= i < len(texts)]
    bi_ranked = [(float(bi_scores[0][j]), texts[cand_idx[j]]) for j in range(len(cand_idx))]
    pairs = [[query, texts[i]] for i in cand_idx]
    ce_scores = ce.predict(pairs)
    order = np.argsort(ce_scores)[::-1][:rerank_k]
    reranked = [(float(ce_scores[i]), texts[cand_idx[i]]) for i in order]
    return bi_ranked[:retrieve_k], reranked, [float(s) for s in bi_scores[0][: len(cand_idx)]], [float(s) for s in ce_scores]


def main():
    configure_page("KnowledgeHub", icon="📊")
    app_header(
        product="KnowledgeHub",
        title="Enterprise knowledge search",
        subtitle="Grounded answers from your document library with verified citations.",
    )

    sidebar_brand("KnowledgeHub")
    model_id = MODEL_CATALOG[DEFAULT_MODEL_KEY]
    retrieve_k, rerank_k, use_arxiv = 12, 4, True
    with admin_panel():
        _, model_id = admin_model_picker("rerank_model")
        retrieve_k = st.slider("Retrieval depth", 4, 24, 12)
        rerank_k = st.slider("Precision filter (top results)", 1, 8, 4)
        use_arxiv = st.checkbox("Include live research papers", value=True)
        st.caption("Retrieval diagnostics available after each search.")

    texts = load_chunks()
    if not texts:
        st.error("Document library not found. Contact your administrator.")
        return

    mtime = CORPUS_PATH.stat().st_mtime if CORPUS_PATH.exists() else 0.0
    bi, ce = models()
    index = load_or_build_index(texts, bi, mtime)
    status_row([("Documents", str(len(texts))), ("Status", "Ready")])

    q = st.text_input("Search", placeholder="How should we monitor service reliability?", label_visibility="collapsed")
    if st.button("Search", type="primary") and q:
        arxiv_docs: list[str] = []
        if use_arxiv:
            with loading("Checking research databases…"):
                arxiv_docs = fetch_arxiv_papers(q, limit=3)

        bi_ranked, reranked, _, _ = retrieve_then_rerank(q, texts, index, bi, ce, retrieve_k=retrieve_k, rerank_k=rerank_k)
        ctx_only = [c for _, c in reranked] + arxiv_docs
        source_labels = [c[:280] for _, c in reranked] + [a[:280] for a in arxiv_docs]

        tokenizer, llm, device = get_llm(model_id)
        with loading("Generating answer…"):
            ans = rag_generate(tokenizer, llm, device, SYSTEM_PROMPT, q, ctx_only, max_new_tokens=400)

        st.markdown("### Answer")
        st.write(ans)
        render_citations(source_labels)

        with st.expander("Technical details", expanded=False):
            st.markdown("**Retrieval pipeline**")
            for score, chunk in bi_ranked[:5]:
                st.caption(f"{score:.3f} — {chunk[:120]}…")

    app_footer("KnowledgeHub")


if __name__ == "__main__":
    main()
