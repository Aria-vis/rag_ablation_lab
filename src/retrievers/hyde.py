from src.embedder import encode_query, encode_texts
from src.llm_client import get_call_stats
from src.query_rewriting import generate_hypothetical_passage
from src.retrievers.dense import build_corpus_vector_index
from src.vector_index import search_vector_index


def build_hyde_retriever(corpus: dict[str, str], config: dict):
    """Build a HyDE retriever embedding hypothetical passages without query prefix."""
    vector_index = build_corpus_vector_index(corpus, config)
    model_name = config["embedding_model_name"]

    def retrieve(query_text: str, top_k: int) -> list[tuple[str, float]]:
        if top_k <= 0:
            return []

        fallbacks_before = int(get_call_stats()["llm_fallbacks"])
        passage = generate_hypothetical_passage(query_text, config)
        fallbacks_after = int(get_call_stats()["llm_fallbacks"])

        if fallbacks_after > fallbacks_before:
            query_vector = encode_query(query_text, config)
        else:
            query_vector = encode_texts([passage], model_name, batch_size=1, show_progress=False)

        return search_vector_index(vector_index, query_vector, top_k)

    return retrieve
