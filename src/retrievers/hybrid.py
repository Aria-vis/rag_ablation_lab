from src.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion
from src.retrievers.bm25 import build_bm25_retriever
from src.retrievers.dense import build_dense_retriever


def build_hybrid_rrf_retriever(corpus: dict[str, str], config: dict):
    """Build a hybrid retriever merging dense and BM25 rankings with RRF."""
    dense_retrieve = build_dense_retriever(corpus, config)
    bm25_retrieve = build_bm25_retriever(corpus, config)
    rrf_k = int(config.get("rrf_k", DEFAULT_RRF_K))

    def retrieve(query_text: str, top_k: int) -> list[tuple[str, float]]:
        if top_k <= 0:
            return []

        pool_k = max(100, top_k)
        dense_hits = dense_retrieve(query_text, pool_k)
        bm25_hits = bm25_retrieve(query_text, pool_k)
        fused = reciprocal_rank_fusion([dense_hits, bm25_hits], rrf_k=rrf_k)
        return fused[:top_k]

    return retrieve
