from src.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion
from src.query_rewriting import dedupe_queries, generate_query_variants
from src.retrievers.dense import build_dense_retriever


def build_rag_fusion_retriever(corpus: dict[str, str], config: dict):
    """Build a RAG-Fusion retriever merging multi-query results with RRF."""
    dense_retrieve = build_dense_retriever(corpus, config)
    rrf_k = int(config.get("rrf_k", DEFAULT_RRF_K))

    def retrieve(query_text: str, top_k: int) -> list[tuple[str, float]]:
        if top_k <= 0:
            return []

        variants = generate_query_variants(query_text, config)
        all_queries = dedupe_queries(query_text, variants)
        pool_k = max(100, top_k)
        ranked_lists = [dense_retrieve(query, pool_k) for query in all_queries]
        return reciprocal_rank_fusion(ranked_lists, rrf_k=rrf_k)[:top_k]

    return retrieve
