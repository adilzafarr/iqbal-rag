"""
rag.py
──────
Embeds user queries with the same SentenceTransformer model used during
indexing and retrieves semantically relevant sher/section context from
Qdrant. Builds a structured prompt ready to be sent to an LLM.

Model is loaded ONCE at module import — no reload on every query.
"""

import os
from typing import Optional
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

load_dotenv()

# ── Configuration (mirrors your notebook config) ──────────────────────────────
EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
MAIN_COLLECTION  = "iqbal_masnavi"   # section + poem granularities
AUX_COLLECTION   = "iqbal_sher"      # sher-level (quote search)

QDRANT_MODE      = os.getenv("QDRANT_MODE", "local")   # "local" | "server"
QDRANT_PATH      = os.getenv("QDRANT_PATH", "./qdrant_store")
QDRANT_URL       = os.getenv("QDRANT_URL",  "http://localhost:6333")
QDRANT_API_KEY   = os.getenv("QDRANT_API_KEY", None)

TOP_K_SECTIONS   = int(os.getenv("RAG_TOP_K_SECTIONS", 3))   # primary context chunks
TOP_K_POEMS      = int(os.getenv("RAG_TOP_K_POEMS",    1))   # thematic poem matches
SCORE_THRESHOLD  = float(os.getenv("RAG_SCORE_THRESHOLD", 0.35))


# ── Load model ONCE at import time ────────────────────────────────────────────
print("[RAG] Loading embedding model...")
_model = SentenceTransformer(EMBED_MODEL_NAME)
print(f"[RAG] Model ready: {EMBED_MODEL_NAME}")

# ── Qdrant client ─────────────────────────────────────────────────────────────
if QDRANT_MODE == "local":
    _qdrant = QdrantClient(path=QDRANT_PATH)
else:
    _qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)


# ── Core functions ────────────────────────────────────────────────────────────

def _embed(text: str) -> list[float]:
    return _model.encode(
        text,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).tolist()


def _search(collection: str, query_vec: list[float], top_k: int, granularity_filter: Optional[str] = None) -> list:
    query_filter = None
    if granularity_filter:
        query_filter = Filter(
            must=[
                FieldCondition(
                    key="granularity",
                    match=MatchValue(value=granularity_filter),
                )
            ]
        )

    return _qdrant.search(
        collection_name=collection,
        query_vector=query_vec,
        limit=top_k,
        query_filter=query_filter,
        score_threshold=SCORE_THRESHOLD,
        with_payload=True,
    )


def _format_section_result(hit) -> str:
    p = hit.payload
    lines = [
        f"📖 {p.get('book_title_english')} — {p.get('poem_title_english') or p.get('poem_title_urdu', '')}",
        f"   Verses {p.get('sher_start')}–{p.get('sher_end')}  (relevance: {hit.score:.3f})",
        "",
    ]
    for sher in p.get("shers", []):
        lines.append(f"  Sher {sher['sher_index']}:")
        if sher.get("sher_urdu"):
            lines.append(f"    Urdu:    {sher['sher_urdu']}")
        if sher.get("sher_english"):
            lines.append(f"    English: {sher['sher_english']}")
        if sher.get("sher_romanurdu"):
            lines.append(f"    Roman:   {sher['sher_romanurdu']}")
        lines.append("")
    return "\n".join(lines)


def _format_poem_result(hit) -> str:
    p = hit.payload
    desc = p.get("description_english", "").strip()
    lines = [
        f"📚 Thematic match: {p.get('book_title_english')} — "
        f"{p.get('poem_title_english') or p.get('poem_title_urdu', '')}",
        f"   ({p.get('total_shers')} verses total, relevance: {hit.score:.3f})",
    ]
    if desc:
        lines.append(f"   Note: {desc}")
    return "\n".join(lines)


def retrieve_context(query: str) -> dict:
    vec = _embed(query)

    section_hits = _search(
        MAIN_COLLECTION, vec, TOP_K_SECTIONS, granularity_filter="section"
    )
    poem_hits = _search(
        MAIN_COLLECTION, vec, TOP_K_POEMS, granularity_filter="poem"
    )

    return {
        "query":        query,
        "section_hits": section_hits,
        "poem_hits":    poem_hits,
    }


def build_rag_prompt(query: str, system_persona: str = "") -> str:
    ctx = retrieve_context(query)

    section_blocks = [
        _format_section_result(h) for h in ctx["section_hits"]
    ]
    poem_blocks = [
        _format_poem_result(h) for h in ctx["poem_hits"]
    ]

    has_context = bool(section_blocks or poem_blocks)

    parts = []

    # ── System persona ────────────────────────────────────────────────────────
    persona = system_persona or (
        "You are a scholar of Iqbal's poetry. Answer the user's question "
        "using the provided verses as your primary reference. If the context "
        "contains Urdu/Persian text, you may transliterate or translate as needed. "
        "Do not fabricate verses. If the context is insufficient, say so."
    )
    parts.append(f"SYSTEM:\n{persona}\n")

    # ── Retrieved context ─────────────────────────────────────────────────────
    if has_context:
        parts.append("CONTEXT FROM IQBAL'S WORKS:")
        parts.append("=" * 60)

        if section_blocks:
            parts.append("[ Relevant Passages ]\n")
            parts.extend(section_blocks)

        if poem_blocks:
            parts.append("[ Related Poems (thematic) ]\n")
            parts.extend(poem_blocks)

        parts.append("=" * 60)
        parts.append("")
    else:
        parts.append(
            "CONTEXT: No sufficiently relevant passages were found in the "
            "indexed corpus for this query. Answer from general knowledge.\n"
        )

    # ── User question ─────────────────────────────────────────────────────────
    parts.append(f"USER QUESTION:\n{query}\n")
    parts.append("ANSWER:")

    return "\n".join(parts)


def add_rag_context(query: str) -> str:
    """
    Drop-in replacement for your existing stub in rag.py.
    Returns the fully structured prompt string.
    """
    return build_rag_prompt(query)