import math


def to_relevant_set(relevant_doc_ids: set[str] | dict[str, int]) -> set[str]:
    if isinstance(relevant_doc_ids, dict):
        return {doc_id for doc_id, rel in relevant_doc_ids.items() if rel > 0}
    return set(relevant_doc_ids)


def compute_dcg(relevances: list[int]) -> float:
    total = 0.0
    for rank, relevance in enumerate(relevances, start=1):
        if relevance > 0:
            total += relevance / math.log2(rank + 1)
    return total


def recall_at_k(
    ranked_doc_ids: list[str], relevant_doc_ids: set[str] | dict[str, int], k: int
) -> float:
    """Compute recall at cutoff k for one query."""
    relevant = to_relevant_set(relevant_doc_ids)
    if k <= 0 or not relevant:
        return 0.0

    hits = len(set(ranked_doc_ids[:k]) & relevant)
    return hits / len(relevant)


def all_gold_recall_at_k(
    ranked_doc_ids: list[str], relevant_doc_ids: set[str] | dict[str, int], k: int
) -> float:
    """Return 1.0 only when every relevant document appears in the top k."""
    relevant = to_relevant_set(relevant_doc_ids)
    if k <= 0 or not relevant:
        return 0.0

    top_doc_ids = set(ranked_doc_ids[:k])
    return 1.0 if relevant.issubset(top_doc_ids) else 0.0


def reciprocal_rank_at_k(
    ranked_doc_ids: list[str], relevant_doc_ids: set[str] | dict[str, int], k: int
) -> float:
    """Compute reciprocal rank at cutoff k for one query."""
    relevant = to_relevant_set(relevant_doc_ids)
    if k <= 0 or not relevant:
        return 0.0

    for rank, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_doc_ids: list[str], qrel_for_query: dict[str, int], k: int) -> float:
    """Compute nDCG at cutoff k using linear relevance gain."""
    if k <= 0 or not qrel_for_query:
        return 0.0

    ideal_relevances = sorted((rel for rel in qrel_for_query.values() if rel > 0), reverse=True)[:k]
    ideal_dcg = compute_dcg(ideal_relevances)
    if ideal_dcg == 0.0:
        return 0.0

    ranked_relevances: list[int] = []
    seen_doc_ids: set[str] = set()
    for doc_id in ranked_doc_ids[:k]:
        if doc_id in seen_doc_ids:
            ranked_relevances.append(0)
        else:
            seen_doc_ids.add(doc_id)
            ranked_relevances.append(max(0, qrel_for_query.get(doc_id, 0)))

    dcg = compute_dcg(ranked_relevances)
    return dcg / ideal_dcg
