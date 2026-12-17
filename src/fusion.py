DEFAULT_RRF_K = 60


def extract_doc_id(entry: str | tuple[str, float]) -> str:
    if isinstance(entry, tuple):
        return str(entry[0])
    return str(entry)


def reciprocal_rank_fusion(
    ranked_lists: list[list],
    rrf_k: int = DEFAULT_RRF_K,
    weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    """Merge ranked lists using weighted 1-based reciprocal rank fusion."""
    if rrf_k < 0:
        raise ValueError("rrf_k must be non-negative")
    list_weights = [1.0] * len(ranked_lists) if weights is None else weights
    if len(list_weights) != len(ranked_lists):
        raise ValueError("weights length must match ranked_lists length")

    fused_scores: dict[str, float] = {}
    best_ranks: dict[str, int] = {}

    for ranked_list, weight in zip(ranked_lists, list_weights):
        seen_in_list: set[str] = set()
        for rank, entry in enumerate(ranked_list, start=1):
            doc_id = extract_doc_id(entry)
            if doc_id in seen_in_list:
                continue
            seen_in_list.add(doc_id)

            fused_scores[doc_id] = fused_scores.get(doc_id, 0.0) + float(weight) / (rrf_k + rank)
            if doc_id not in best_ranks or rank < best_ranks[doc_id]:
                best_ranks[doc_id] = rank

    ordered = sorted(
        fused_scores.items(),
        key=lambda item: (-item[1], best_ranks[item[0]], item[0]),
    )
    return [(doc_id, float(score)) for doc_id, score in ordered]


def max_score_fusion(scored_lists: list[list[tuple[str, float]]]) -> list[tuple[str, float]]:
    """Merge scored lists by keeping each document's highest score."""
    best_scores: dict[str, float] = {}

    for scored_list in scored_lists:
        for doc_id, score in scored_list:
            score_value = float(score)
            if doc_id not in best_scores or score_value > best_scores[doc_id]:
                best_scores[doc_id] = score_value

    ordered = sorted(best_scores.items(), key=lambda item: (-item[1], item[0]))
    return [(doc_id, score) for doc_id, score in ordered]
