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


def score_rrf_variant(
    variant_name: str,
    pools: dict[str, list[list[tuple[str, float]]]],
    qrels: dict[str, dict[str, int]],
    rrf_k: int,
    orig_weight_mode: str,
    top_k: int,
) -> dict:
    ndcg_scores, mrr_scores, r10_scores, r100_scores, ag10_scores = [], [], [], [], []
    for query_id, ranked_lists in pools.items():
        sub_count = max(1, len(ranked_lists) - 1)
        orig_weight = (
            float(sub_count)
            if orig_weight_mode == "match_subs"
            else (3.0 if orig_weight_mode == "fixed_3" else 1.0)
        )
        weights = [orig_weight] + [1.0] * (len(ranked_lists) - 1)
        ranked = [
            doc_id
            for doc_id, score in reciprocal_rank_fusion(ranked_lists, rrf_k=rrf_k, weights=weights)[
                :top_k
            ]
        ]
        qrel = qrels[query_id]
        ndcg_scores.append(ndcg_at_k(ranked, qrel, 10))
        mrr_scores.append(reciprocal_rank_at_k(ranked, qrel, 10))
        r10_scores.append(recall_at_k(ranked, qrel, 10))
        r100_scores.append(recall_at_k(ranked, qrel, 100))
        ag10_scores.append(all_gold_recall_at_k(ranked, qrel, 10))
    count = len(pools)
    return {
        "variant_name": variant_name,
        "rrf_k": rrf_k,
        "orig_weight_mode": orig_weight_mode,
        "recall_at_10": sum(r10_scores) / count,
        "recall_at_100": sum(r100_scores) / count,
        "mrr_at_10": sum(mrr_scores) / count,
        "ndcg_at_10": sum(ndcg_scores) / count,
        "all_gold_recall_at_10": sum(ag10_scores) / count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablate RRF k and original-query weight.")
    parser.add_argument("--config_path", default="configs/default.yaml")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config_path).read_text(encoding="utf-8"))
    run_config = {**config, "dataset_name": "hotpot_subset"}
    top_k = int(config.get("top_k", 100))
    corpus, queries, qrels = load_beir_dataset("hotpot_subset", split="test")
    dense_retrieve = build_dense_retriever(corpus, run_config)
    pools = collect_decomposition_pools(queries, dense_retrieve, run_config, max(100, top_k))

    variants = [
        ("unweighted_k60", 60, "equal"),
        ("orig_matched_k60", 60, "match_subs"),
        ("orig_3x_k60", 60, "fixed_3"),
        ("orig_matched_k5", 5, "match_subs"),
    ]
    rows = [score_rrf_variant(name, pools, qrels, k, mode, top_k) for name, k, mode in variants]
    out_path = (
        Path(config.get("results_dir", "results"))
        / "tables"
        / ("hotpot_decomposition_ablation.csv")
    )
    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_path, index=False)
    print(f"Saved ablation table -> {out_path}")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
