import numpy as np
from rank_bm25 import BM25Okapi

from src.tokenizer import tokenize_text


def build_bm25_retriever(corpus: dict[str, str], config: dict):
    """Build a BM25 keyword retriever over the corpus."""
    doc_ids = list(corpus.keys())
    if not doc_ids:
        return lambda query_text, top_k: []

    tokenized_corpus = [tokenize_text(corpus[doc_id]) for doc_id in doc_ids]
    bm25 = BM25Okapi(tokenized_corpus)

    def retrieve(query_text: str, top_k: int) -> list[tuple[str, float]]:
        if top_k <= 0:
            return []

        query_tokens = tokenize_text(query_text)
        scores = np.asarray(bm25.get_scores(query_tokens), dtype="float64")
        limit = min(top_k, len(doc_ids))
        top_indices = np.argsort(-scores, kind="stable")[:limit]
        return [(doc_ids[int(idx)], float(scores[idx])) for idx in top_indices]

    return retrieve
