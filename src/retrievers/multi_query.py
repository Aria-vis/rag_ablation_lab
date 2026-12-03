from src.fusion import max_score_fusion
from src.query_rewriting import dedupe_queries, generate_query_variants
from src.retrievers.dense import build_dense_retriever


def build_multi_query_retriever(corpus: dict[str, str], config: dict):
    """Build a multi-query retriever merging dense results by max similarity score."""
    dense_retrieve = build_dense_retriever(corpus, config)

    def retrieve(query_text: str, top_k: int) -> list[tuple[str, float]]:
        if top_k <= 0:
            return []

        variants = generate_query_variants(query_text, config)
        all_queries = dedupe_queries(query_text, variants)
        pool_k = max(100, top_k)
        scored_lists = [dense_retrieve(query, pool_k) for query in all_queries]
        return max_score_fusion(scored_lists)[:top_k]

    return retrieve
