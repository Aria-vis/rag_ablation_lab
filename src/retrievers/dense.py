from src.embedder import encode_query, get_or_build_embeddings
from src.vector_index import build_vector_index, search_vector_index


def build_corpus_vector_index(corpus: dict[str, str], config: dict) -> dict:
    """Build or load cached corpus embeddings and return a FAISS vector index."""
    doc_ids = list(corpus.keys())
    texts = [corpus[doc_id] for doc_id in doc_ids]
    embeddings = get_or_build_embeddings(doc_ids, texts, config)
    return build_vector_index(doc_ids, embeddings)


def build_dense_retriever(corpus: dict[str, str], config: dict):
    """Build a dense cosine-similarity retriever over the corpus."""
    vector_index = build_corpus_vector_index(corpus, config)

    def retrieve(query_text: str, top_k: int) -> list[tuple[str, float]]:
        query_vector = encode_query(query_text, config)
        return search_vector_index(vector_index, query_vector, top_k)

    return retrieve
