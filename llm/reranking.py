# from sentence_transformers import CrossEncoder
# import numpy as np
# import os
# from dotenv import load_dotenv

# load_dotenv()

# CROSS_ENCODER_MODEL = os.getenv("CROSS_ENCODER_MODEL")
# MAX_LENGTH_RERANK = int(os.getenv("MAX_LENGTH_RERANK", 512))

# model = CrossEncoder(CROSS_ENCODER_MODEL)
# model.tokenizer.model_max_length = MAX_LENGTH_RERANK

# def rerank(query, hits, text_extractor, top_n=10):
#     documents = [text_extractor(hit) for hit in hits]
#     pairs = [(query, doc) for doc in documents]
#     scores = model.predict(pairs)

#     top_n = min(top_n, len(hits))
#     top_indices = np.argsort(scores)[::-1][:top_n]

#     ranked_hits = [hits[i] for i in top_indices]
#     return ranked_hits


#======================================================================
import cohere
import os
from dotenv import load_dotenv

load_dotenv()

COHERE_API = os.getenv("COHERE_API_KEY")
COHERE_MODEL = os.getenv("COHERE_MODEL")

co = cohere.Client(COHERE_API)


def rerank(query, hits, text_extractor):

    documents = [
        text_extractor(hit)
        for hit in hits
    ]

    results = co.rerank(
        model=COHERE_MODEL,
        query=query,
        documents=documents,
        top_n= 10#len(documents)
    )

    ranked_hits = [
        hits[r.index]
        for r in results.results
    ]

    return ranked_hits


#======================================================================

# import os
# import requests
# from dotenv import load_dotenv

# load_dotenv()

# HF_API_KEY = os.getenv("HF_ACCESS_TOKEN")
# HF_MODEL = os.getenv("LLM_RERANKER")

# API_URL = f"https://api-inference.huggingface.co/models/{HF_MODEL}"
# headers = {"Authorization": f"Bearer {HF_API_KEY}"}


# def query_hf(payload):
#     response = requests.post(API_URL, headers=headers, json=payload)
#     response.raise_for_status()
#     return response.json()


# def rerank(query, hits, text_extractor, top_n = 10):

#     documents = [
#         text_extractor(hit)
#         for hit in hits
#     ]

#     scores = []

#     for i, doc in enumerate(documents):
#         payload = {
#             "inputs": {
#                 "query": query,
#                 "passage": doc
#             }
#         }

#         result = query_hf(payload)

#         score = result.get("score", result)
#         scores.append((i, score))

#     # sort by score descending
#     scores.sort(key=lambda x: x[1], reverse=True)

#     top_n = min(top_n, len(hits))
#     top_indices = [idx for idx, _ in scores[:top_n]]

#     ranked_hits = [hits[i] for i in top_indices]

#     return ranked_hits