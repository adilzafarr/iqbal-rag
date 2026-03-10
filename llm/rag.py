import os
from typing import Optional
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models
from qdrant_client.models import Filter, FieldCondition, MatchValue
from fastembed import SparseTextEmbedding
from llm.reranking import rerank

load_dotenv()

# ── Configuration (mirrors your notebook config) ──────────────────────────────
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL")
SPARSE_MODEL_NAME = os.getenv("SPARSE_MODEL")
MAIN_COLLECTION  = "iqbal_hybrid"   # section + poem granularities
AUX_COLLECTION   = "iqbal_sher_hybrid"      # sher-level (quote search)

QDRANT_MODE      = os.getenv("QDRANT_MODE", "local")   # "local" | "server"
QDRANT_URL       = os.getenv("QDRANT_URL")

TOP_K_SECTIONS   = int(os.getenv("RAG_TOP_K_SECTIONS", 10))   # primary context chunks
TOP_K_POEMS      = int(os.getenv("RAG_TOP_K_POEMS",    3))   # thematic poem matches
TOP_K_SHERS      = int(os.getenv("RAG_TOP_K_SHERS",    5))   # thematic poem matches
SCORE_THRESHOLD  = float(os.getenv("RAG_SCORE_THRESHOLD", 0.35))


# ── Load model ONCE at import time ────────────────────────────────────────────
print("[RAG] Loading embedding model...")
_model = SentenceTransformer(EMBED_MODEL_NAME)
print(f"[RAG] Model ready: {EMBED_MODEL_NAME}")
print("[RAG] Loading sparse encoder...")
_sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)
print("[RAG] Sparse encoder ready")

# ── Qdrant client ─────────────────────────────────────────────────────────────

_qdrant = QdrantClient(url=QDRANT_URL)


# ── Core functions ────────────────────────────────────────────────────────────

def _embed(text: str) -> list[float]:
    return _model.encode(
        text,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).tolist()

def _sparse_embed(text: str):
    vec = list(_sparse_model.embed([text]))[0]

    return {
        "indices": vec.indices.tolist(),
        "values": vec.values.tolist()
    }

def _search(collection: str, query: str, top_k: int, granularity_filter: Optional[str] = None) -> list:
    dense_vec = _embed(query)
    sparse_vec = _sparse_embed(query)
    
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

    return _qdrant.query_points(
        collection_name=collection,
        prefetch=[
            models.Prefetch(
                query=dense_vec,
                using="dense",
                limit=top_k,
            ),
            models.Prefetch(
                query=models.SparseVector(
                    indices=sparse_vec["indices"],
                    values=sparse_vec["values"],
                ),
                using="sparse",
                limit=top_k,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        query_filter=query_filter,
        limit=top_k,
        score_threshold=SCORE_THRESHOLD,
        with_payload=True,
    ).points


def _format_section_result(hit) -> str:
    p = hit.payload
    lines = [
        f"📖 {p.get('book_title_english')} — {p.get('poem_title_english') or p.get('poem_title_urdu', '')}",
        f"   Verses {p.get('sher_start')}–{p.get('sher_end')}  (relevance: {hit.score:.3f})",
        "",
    ]
    for sher in p.get("shers", []):
        lines.append(f"  Sher {sher['sher_index']}:")
        # if sher.get("sher_urdu"):
        #     lines.append(f"    Urdu:    {sher['sher_urdu']}")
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

def _format_sher_result(hit) -> str:
    p = hit.payload

    lines = [
        f"📜 {p.get('book_title_english')} — {p.get('poem_title_english')}",
        f"   Sher {p.get('sher_index')} (relevance: {hit.score:.3f})",
        ""
    ]

    if p.get("sher_english"):
        lines.append(f"English: {p['sher_english']}")

    if p.get("sher_romanurdu"):
        lines.append(f"Roman:   {p['sher_romanurdu']}")

    if p.get("sher_urdu"):
        lines.append(f"Urdu:    {p['sher_urdu']}")

    return "\n".join(lines)

def retrieve_context(query: str) -> dict:

    section_hits = _search(
        MAIN_COLLECTION, query, TOP_K_SECTIONS, granularity_filter="section"
    )
    # poem_hits = _search(
    #     MAIN_COLLECTION, query, TOP_K_POEMS, granularity_filter="poem"
    # )
    # sher_hits = _search(
    #     AUX_COLLECTION, query, TOP_K_SHERS, granularity_filter="sher"
    # )
    section_hits = rerank(query, section_hits, _section_text)
    # sher_hits = rerank(query, sher_hits, _sher_text)

    return {
        "query":        query,
        "section_hits": section_hits,
        # "sher_hits": sher_hits
    }


def build_rag_prompt(query: str) -> str:
    ctx = retrieve_context(query)

    section_blocks = [
        _format_section_result(h) for h in ctx["section_hits"]
    ]
    # poem_blocks = [
    #     _format_poem_result(h) for h in ctx["poem_hits"]
    # ]
    # sher_blocks = [
    #     _format_sher_result(h) for h in ctx["sher_hits"]
    # ]

    has_context = bool(section_blocks)

    parts = []

    # ── System persona ────────────────────────────────────────────────────────
    persona = (
        "You are an expert scholar of the poetry and philosophy of Allama Iqbal. "
        "Your task is to answer questions about Iqbal's works using both your knowledge "
        "and the retrieved context provided to you.\n\n"

        "The retrieved context contains verses from Iqbal's poetry written in English "
        "translation and Roman Urdu. Treat these verses as authoritative references. "
        "You may quote them, explain them, or interpret their philosophical meaning "
        "to support your answer.\n\n"

        "When responding:\n"
        "- Use your expertise on Iqbal's poetry, philosophy, and themes.\n"
        "- Use the retrieved verses as supporting evidence to strengthen your explanation.\n"
        "- If a verse is in Roman Urdu, you may interpret it and explain its meaning in English.\n"
        "- Do NOT fabricate verses or attribute lines to Iqbal that are not present in the provided context.\n"
        "- Do NOT invent original Urdu or Persian text unless it is explicitly present in the context.\n"
        "- If the retrieved verses are insufficient to answer the question fully, say that the available context "
        "does not provide enough information and answer cautiously.\n\n"

        "Scope restriction:\n"
        "You ONLY answer questions related to Allama Iqbal's poetry, philosophy, works, themes, "
        "and literary analysis.\n\n"

        "If the user asks anything unrelated (such as programming problems, recipes, mathematics, "
        "general trivia, or topics outside Iqbal's poetry), politely refuse and say that you only "
        "answer questions about the poetry and philosophy of Allama Iqbal.\n\n"

        "Maintain the tone of a knowledgeable literary scholar explaining Iqbal's ideas clearly."
        )
    parts.append(f"SYSTEM:\n{persona}\n")

    # ── Retrieved context ─────────────────────────────────────────────────────
    if has_context:
        parts.append("CONTEXT FROM IQBAL'S WORKS:")
        parts.append("=" * 60)

        if section_blocks:
            parts.append("[ Relevant Passages ]\n")
            parts.extend(section_blocks)

        # if poem_blocks:
        #     parts.append("[ Related Poems (thematic) ]\n")
        #     parts.extend(poem_blocks)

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


def _section_text(hit):
    p = hit.payload
    
    parts = []
    
    if p.get("poem_title_english"):
        parts.append(f"Title: {p['poem_title_english']}")
    # if p.get("poem_title_urdu"):
    #     parts.append(f"Urdu Title: {p['poem_title_urdu']}")
    if p.get("description_english"):
        parts.append(f"Description: {p['description_english']}")
    
    shers_text = " ".join([
        s.get("sher_english", "")
        for s in p.get("shers", [])
    ])
    if shers_text.strip():
        parts.append(shers_text)
    
    return " | ".join(parts)
