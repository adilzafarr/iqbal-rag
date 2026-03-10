# logger.py
import json
import logging
from datetime import datetime, timezone

_logger = logging.getLogger("iqbal_rag")

if not _logger.handlers:
    _logger.setLevel(logging.INFO)
    _handler = logging.FileHandler("logs/rag_queries.log")
    _handler.setFormatter(logging.Formatter("%(message)s"))
    _logger.addHandler(_handler)


class QueryTracer:

    def __init__(self, query: str):
        self.trace = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "query": query,
            "retrieved": [],
            "reranked": [],
            "llm_response": None,
        }

    def log_hits(self, hits: list, cat: str):
        self.trace[cat] = [
            {
                "id": str(h.id),
                "score": round(h.score, 4),
                "book": h.payload.get("book_title_english"),
                "poem": h.payload.get("poem_title_english"),
                "sher_range": f"{h.payload.get('sher_start')}–{h.payload.get('sher_end')}",
            }
            for h in hits
        ]

    def log_llm_response(self, response: str):
        self.trace["llm_response"] = response

    def flush(self):
        _logger.info(json.dumps(self.trace, ensure_ascii=False))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type:
            self.trace["error"] = str(exc_val)
        self.flush()
        return False