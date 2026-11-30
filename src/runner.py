import json
import time
from pathlib import Path

from tqdm import tqdm


def default_llm_stats() -> dict[str, float | int]:
    return {
        "llm_calls": 0,
        "actual_llm_seconds": 0.0,
        "original_llm_seconds": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "llm_fallbacks": 0,
    }


def run_retriever_on_queries(
    retrieve,
    queries: dict[str, str],
    top_k: int,
    reset_stats_fn=None,
    read_stats_fn=None,
    progress_label: str = "Queries",
) -> dict[str, dict]:
    """Run a retriever over all queries, timing each query after a warm-up call."""
    if not queries:
        return {}

    warmup_query = next(iter(queries.values()))
    if reset_stats_fn is not None:
        reset_stats_fn()
    retrieve(warmup_query, top_k)

    query_runs: dict[str, dict] = {}
    for query_id, query_text in tqdm(queries.items(), desc=progress_label):
        if reset_stats_fn is not None:
            reset_stats_fn()

        start_time = time.perf_counter()
        hits = retrieve(query_text, top_k)[:top_k]
        wall_ms = (time.perf_counter() - start_time) * 1000.0

        stats = read_stats_fn() if read_stats_fn is not None else default_llm_stats()
        query_runs[query_id] = {
            "ranked_doc_ids": [doc_id for doc_id, score in hits],
            "scores": [float(score) for doc_id, score in hits],
            "wall_ms": wall_ms,
            "llm_calls": int(stats["llm_calls"]),
            "actual_llm_seconds": float(stats["actual_llm_seconds"]),
            "original_llm_seconds": float(stats["original_llm_seconds"]),
            "prompt_tokens": int(stats["prompt_tokens"]),
            "completion_tokens": int(stats["completion_tokens"]),
            "llm_fallbacks": int(stats["llm_fallbacks"]),
        }

    return query_runs


def write_raw_run(
    dataset_name: str,
    retriever_name: str,
    config: dict,
    query_runs: dict[str, dict],
) -> Path:
    """Save per-query rankings and runtime stats to results/raw/."""
    raw_dir = Path(config.get("results_dir", "results")) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    output_path = raw_dir / f"{dataset_name}__{retriever_name}.json"

    payload = {
        "dataset_name": dataset_name,
        "retriever_name": retriever_name,
        "config_snapshot": dict(config),
        "queries": query_runs,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path
