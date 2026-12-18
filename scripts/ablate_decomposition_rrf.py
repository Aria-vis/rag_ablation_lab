import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_beir_dataset
from src.fusion import reciprocal_rank_fusion
from src.metrics import all_gold_recall_at_k, ndcg_at_k, recall_at_k, reciprocal_rank_at_k
from src.query_rewriting import decompose_question, dedupe_queries
from src.retrievers.dense import build_dense_retriever
from src.significance import paired_bootstrap_ci


def collect_decomposition_pools(
    queries: dict[str, str],
    dense_retrieve,
    config: dict,
    pool_k: int,
) -> dict[str, list[list[tuple[str, float]]]]:
    pools: dict[str, list[list[tuple[str, float]]]] = {}
    for query_id, query_text in queries.items():
        sub_questions = decompose_question(query_text, config)
        all_queries = dedupe_queries(query_text, sub_questions)
        pools[query_id] = [dense_retrieve(query, pool_k) for query in all_queries]
    return pools


def rrf_weights(num_lists: int, orig_weight_mode: str) -> list[float]:
    sub_count = max(1, num_lists - 1)
    orig_weight = (
        float(sub_count)
        if orig_weight_mode == "match_subs"
        else (3.0 if orig_weight_mode == "fixed_3" else 1.0)
    )
    return [orig_weight] + [1.0] * (num_lists - 1)


def score_rrf_variant(
    variant_name: str,
    pools: dict[str, list[list[tuple[str, float]]]],
    qrels: dict[str, dict[str, int]],
    rrf_k: int,
    orig_weight_mode: str,
    top_k: int,
    dense_scores: dict[str, float] | None = None,
    bootstrap_samples: int = 1000,
    random_seed: int = 42,
) -> dict:
    sorted_qids = sorted(pools.keys())
    ndcg_scores, mrr_scores, r10_scores, r100_scores, ag10_scores = [], [], [], [], []
    for query_id in sorted_qids:
        ranked_lists = pools[query_id]
        weights = rrf_weights(len(ranked_lists), orig_weight_mode)
        fused = reciprocal_rank_fusion(ranked_lists, rrf_k=rrf_k, weights=weights)[:top_k]
        ranked = [doc_id for doc_id, score in fused]
        qrel = qrels[query_id]
        ndcg_scores.append(ndcg_at_k(ranked, qrel, 10))
        mrr_scores.append(reciprocal_rank_at_k(ranked, qrel, 10))
        r10_scores.append(recall_at_k(ranked, qrel, 10))
        r100_scores.append(recall_at_k(ranked, qrel, 100))
        ag10_scores.append(all_gold_recall_at_k(ranked, qrel, 10))

    count = len(sorted_qids)
    row = {
        "variant_name": variant_name,
        "rrf_k": rrf_k,
        "orig_weight_mode": orig_weight_mode,
        "recall_at_10": sum(r10_scores) / count,
        "recall_at_100": sum(r100_scores) / count,
        "mrr_at_10": sum(mrr_scores) / count,
        "ndcg_at_10": sum(ndcg_scores) / count,
        "all_gold_recall_at_10": sum(ag10_scores) / count,
    }
    if dense_scores is not None:
        base_list = [dense_scores[qid] for qid in sorted_qids]
        stats = paired_bootstrap_ci(
            ndcg_scores, base_list, bootstrap_samples=bootstrap_samples, random_seed=random_seed
        )
        row["mean_diff_vs_dense"] = stats["mean_diff"]
        row["ci_low_vs_dense"] = stats["ci_low"]
        row["ci_high_vs_dense"] = stats["ci_high"]
        row["interval_excludes_zero"] = stats["interval_excludes_zero"]
    return row


def rank_of_doc(ranked_doc_ids: list[str], doc_id: str) -> int:
    return ranked_doc_ids.index(doc_id) + 1 if doc_id in ranked_doc_ids else 0


def build_trace_example_rows(
    pools: dict[str, list[list[tuple[str, float]]]],
    qrels: dict[str, dict[str, int]],
    query_id: str = "5a79c1335542994bb9457066",
    distractor_doc_id: str = "dc3e537d61dcbde2",
) -> list[dict]:
    if query_id not in pools:
        return []
    lists = pools[query_id]
    gold_ids = sorted(doc_id for doc_id, rel in qrels[query_id].items() if rel > 0)
    tracked_ids = gold_ids + [distractor_doc_id]
    rankings = {
        "dense": [doc_id for doc_id, score in lists[0]],
        "unweighted_k60": [
            doc_id for doc_id, score in reciprocal_rank_fusion(lists, rrf_k=60)[:100]
        ],
        "orig_matched_k5": [
            doc_id
            for doc_id, score in reciprocal_rank_fusion(
                lists, rrf_k=5, weights=rrf_weights(len(lists), "match_subs")
            )[:100]
        ],
    }
    rows: list[dict] = []
    for doc_id in tracked_ids:
        role = "gold" if doc_id in gold_ids else "distractor"
        sub_ranks = [[doc for doc, unused_score in sub_list] for sub_list in lists[1:]]
        rows.append(
            {
                "query_id": query_id,
                "doc_id": doc_id,
                "role": role,
                "dense_rank": rank_of_doc(rankings["dense"], doc_id),
                "sub_query_1_rank": rank_of_doc(sub_ranks[0], doc_id) if len(sub_ranks) > 0 else 0,
                "sub_query_2_rank": rank_of_doc(sub_ranks[1], doc_id) if len(sub_ranks) > 1 else 0,
                "unweighted_k60_rank": rank_of_doc(rankings["unweighted_k60"], doc_id),
                "orig_matched_k5_rank": rank_of_doc(rankings["orig_matched_k5"], doc_id),
            }
        )
    return rows


def build_dense_scores_map(per_query_path: Path) -> dict[str, float] | None:
    if not per_query_path.exists():
        return None
    pq_df = pd.read_csv(per_query_path, dtype={"query_id": str})
    sub = pq_df[pq_df["retriever_name"] == "dense"]
    return {str(qid): float(val) for qid, val in zip(sub["query_id"], sub["ndcg_at_10"])}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablate RRF k and original-query weight.")
    parser.add_argument("--config_path", default="configs/default.yaml")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config_path).read_text(encoding="utf-8"))
    run_config = {**config, "dataset_name": "hotpot_subset"}
    top_k = int(config.get("top_k", 100))
    tables_dir = Path(config.get("results_dir", "results")) / "tables"
    dense_scores = build_dense_scores_map(tables_dir / "hotpot_subset_per_query.csv")

    corpus, queries, qrels = load_beir_dataset("hotpot_subset", split="test")
    dense_retrieve = build_dense_retriever(corpus, run_config)
    pools = collect_decomposition_pools(queries, dense_retrieve, run_config, max(100, top_k))

    variants = [
        ("unweighted_k60", 60, "equal"),
        ("orig_matched_k60", 60, "match_subs"),
        ("orig_3x_k60", 60, "fixed_3"),
        ("unweighted_k5", 5, "equal"),
        ("orig_matched_k5", 5, "match_subs"),
    ]
    rows = [
        score_rrf_variant(
            name,
            pools,
            qrels,
            k,
            mode,
            top_k,
            dense_scores=dense_scores,
            bootstrap_samples=int(config.get("bootstrap_samples", 1000)),
            random_seed=int(config.get("random_seed", 42)),
        )
        for name, k, mode in variants
    ]
    out_path = tables_dir / "hotpot_decomposition_ablation.csv"
    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_path, index=False)
    print(f"Saved ablation table -> {out_path}")
    print(out_df.to_string(index=False))

    trace_rows = build_trace_example_rows(pools, qrels)
    if trace_rows:
        trace_path = tables_dir / "hotpot_decomposition_trace_example.csv"
        pd.DataFrame(trace_rows).to_csv(trace_path, index=False)
        print(f"Saved trace example -> {trace_path}")


if __name__ == "__main__":
    main()
