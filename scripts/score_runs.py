import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_beir_dataset
from src.metrics import (
    all_gold_recall_at_k,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)
from src.retriever_registry import RETRIEVER_BUILDERS


def estimate_query_seconds(query_entry: dict) -> float:
    wall_seconds = float(query_entry.get("wall_ms", 0.0)) / 1000.0
    actual_llm = float(query_entry.get("actual_llm_seconds", 0.0))
    original_llm = float(query_entry.get("original_llm_seconds", 0.0))
    return (wall_seconds - actual_llm) + original_llm


def score_single_query(
    query_id: str,
    entry: dict,
    qrel_for_query: dict[str, int],
    retriever_name: str,
    question_types: dict[str, str] | None = None,
) -> dict:
    ranked_doc_ids = entry["ranked_doc_ids"]
    row: dict = {
        "query_id": query_id,
        "retriever_name": retriever_name,
        "recall_at_10": recall_at_k(ranked_doc_ids, qrel_for_query, 10),
        "recall_at_100": recall_at_k(ranked_doc_ids, qrel_for_query, 100),
        "mrr_at_10": reciprocal_rank_at_k(ranked_doc_ids, qrel_for_query, 10),
        "ndcg_at_10": ndcg_at_k(ranked_doc_ids, qrel_for_query, 10),
    }
    if question_types is not None:
        row["all_gold_recall_at_10"] = all_gold_recall_at_k(ranked_doc_ids, qrel_for_query, 10)
        row["all_gold_recall_at_100"] = all_gold_recall_at_k(ranked_doc_ids, qrel_for_query, 100)
        row["question_type"] = question_types.get(query_id, "unknown")
    return row


def score_raw_run(
    raw_path: Path,
    qrels: dict[str, dict[str, int]],
    question_types: dict[str, str] | None = None,
) -> tuple[dict, list[dict]]:
    payload = json.loads(raw_path.read_text(encoding="utf-8"))
    retriever_name = payload["retriever_name"]
    query_runs = payload["queries"]

    missing_ids = [query_id for query_id in qrels if query_id not in query_runs]
    if missing_ids:
        raise ValueError(
            f"{raw_path} is missing {len(missing_ids)} judged queries (first: {missing_ids[0]})"
        )

    per_query_rows: list[dict] = []
    total_llm_calls = 0
    total_fallbacks = 0
    total_estimated_seconds = 0.0

    for query_id, qrel_for_query in qrels.items():
        entry = query_runs[query_id]
        per_query_rows.append(
            score_single_query(query_id, entry, qrel_for_query, retriever_name, question_types)
        )
        total_llm_calls += int(entry.get("llm_calls", 0))
        total_fallbacks += int(entry.get("llm_fallbacks", 0))
        total_estimated_seconds += estimate_query_seconds(entry)

    query_count = len(per_query_rows)
    fallback_rate = total_fallbacks / total_llm_calls if total_llm_calls > 0 else 0.0
    summary_row: dict = {
        "retriever_name": retriever_name,
        "recall_at_10": sum(row["recall_at_10"] for row in per_query_rows) / query_count,
        "recall_at_100": sum(row["recall_at_100"] for row in per_query_rows) / query_count,
        "mrr_at_10": sum(row["mrr_at_10"] for row in per_query_rows) / query_count,
        "ndcg_at_10": sum(row["ndcg_at_10"] for row in per_query_rows) / query_count,
        "avg_llm_calls": total_llm_calls / query_count,
        "estimated_seconds_per_query": total_estimated_seconds / query_count,
        "fallback_rate": fallback_rate,
    }
    if question_types is not None:
        summary_row["all_gold_recall_at_10"] = (
            sum(row["all_gold_recall_at_10"] for row in per_query_rows) / query_count
        )
        summary_row["all_gold_recall_at_100"] = (
            sum(row["all_gold_recall_at_100"] for row in per_query_rows) / query_count
        )
    return summary_row, per_query_rows


def sort_key_for_retriever(retriever_name: str) -> tuple[int, str]:
    order = list(RETRIEVER_BUILDERS.keys())
    if retriever_name in order:
        return (order.index(retriever_name), retriever_name)
    return (len(order), retriever_name)


def score_dataset(dataset_name: str, results_dir: Path, data_dir: Path = Path("data")) -> None:
    raw_dir = results_dir / "raw"
    tables_dir = results_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    raw_files = sorted(raw_dir.glob(f"{dataset_name}__*.json"))
    if not raw_files:
        print(f"No raw runs found for {dataset_name} in {raw_dir}")
        return

    corpus, queries, qrels = load_beir_dataset(dataset_name, split="test")
    extra_counts = (len(corpus), len(queries))
    if not qrels:
        raise ValueError(f"No qrels loaded for {dataset_name} {extra_counts}")

    question_types_path = data_dir / dataset_name / "question_types.json"
    question_types = (
        json.loads(question_types_path.read_text(encoding="utf-8"))
        if question_types_path.exists()
        else None
    )

    summary_rows: list[dict] = []
    per_query_rows: list[dict] = []
    for raw_path in raw_files:
        summary_row, query_rows = score_raw_run(raw_path, qrels, question_types)
        summary_rows.append(summary_row)
        per_query_rows.extend(query_rows)

    summary_rows.sort(key=lambda row: sort_key_for_retriever(row["retriever_name"]))
    per_query_rows.sort(
        key=lambda row: (sort_key_for_retriever(row["retriever_name"]), row["query_id"])
    )

    scores_df = pd.DataFrame(summary_rows)
    per_query_df = pd.DataFrame(per_query_rows)

    scores_path = tables_dir / f"{dataset_name}_scores.csv"
    per_query_path = tables_dir / f"{dataset_name}_per_query.csv"
    scores_df.to_csv(scores_path, index=False)
    per_query_df.to_csv(per_query_path, index=False)

    print(f"\nScores for {dataset_name} -> {scores_path}")
    print(scores_df.to_string(index=False))


def write_all_scores(tables_dir: Path, configured_datasets: list[str]) -> Path:
    score_files = sorted(tables_dir.glob("*_scores.csv"))
    by_dataset: dict[str, Path] = {}
    for path in score_files:
        if path.name == "all_scores.csv":
            continue
        dataset_name = path.name.removesuffix("_scores.csv")
        by_dataset[dataset_name] = path

    ordered_datasets = [name for name in configured_datasets if name in by_dataset]
    ordered_datasets.extend(sorted(set(by_dataset.keys()) - set(ordered_datasets)))

    frames: list[pd.DataFrame] = []
    for dataset_name in ordered_datasets:
        df = pd.read_csv(by_dataset[dataset_name])
        df.insert(0, "dataset_name", dataset_name)
        frames.append(df)

    combined_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    all_scores_path = tables_dir / "all_scores.csv"
    combined_df.to_csv(all_scores_path, index=False)
    print(f"\nCombined scores ({len(combined_df)} rows) -> {all_scores_path}")
    return all_scores_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Score raw retrieval runs.")
    parser.add_argument("--dataset_name", nargs="*", default=None)
    parser.add_argument("--config_path", default="configs/default.yaml")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config_path).read_text(encoding="utf-8"))
    results_dir = Path(config.get("results_dir", "results"))
    raw_dir = results_dir / "raw"
    configured_datasets = list(config.get("dataset_names", []))

    if args.dataset_name:
        dataset_names = args.dataset_name
    else:
        found = {path.name.split("__", 1)[0] for path in raw_dir.glob("*__*.json")}
        configured = [name for name in configured_datasets if name in found]
        extras = sorted(found - set(configured))
        dataset_names = configured + extras

    for dataset_name in dataset_names:
        score_dataset(dataset_name, results_dir)

    write_all_scores(results_dir / "tables", configured_datasets)


if __name__ == "__main__":
    main()
