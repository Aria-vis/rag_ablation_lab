import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_beir_dataset
from src.tokenizer import tokenize_text

SMALL_SLICE_THRESHOLD = 30
RETRIEVER_ORDER = (
    "dense",
    "bm25",
    "hybrid_rrf",
    "dense_rerank",
    "hybrid_rerank",
    "multi_query",
    "rag_fusion",
    "hyde",
    "step_back",
    "decomposition",
    "raptor",
)


def sort_key_for_retriever(retriever_name: str) -> tuple[int, str]:
    if retriever_name in RETRIEVER_ORDER:
        return (RETRIEVER_ORDER.index(retriever_name), retriever_name)
    return (len(RETRIEVER_ORDER), retriever_name)


def compute_best_lexical_overlap(
    query_text: str,
    qrel_for_query: dict[str, int],
    corpus: dict[str, str],
) -> float:
    query_tokens = set(tokenize_text(query_text))
    if not query_tokens:
        return 0.0

    best_overlap = 0.0
    for doc_id, relevance in qrel_for_query.items():
        if relevance <= 0 or doc_id not in corpus:
            continue
        doc_tokens = set(tokenize_text(corpus[doc_id]))
        overlap = len(query_tokens & doc_tokens) / len(query_tokens)
        best_overlap = max(best_overlap, overlap)
    return best_overlap


def compute_tercile_cutpoints(values: list[float]) -> tuple[float, float] | None:
    value_counts = sorted(Counter(values).items())
    if len(value_counts) < 3:
        return None

    total = len(values)
    target = total / 3.0
    prefix_sums = [0]
    for unused_val, count in value_counts:
        prefix_sums.append(prefix_sums[-1] + count)

    best_score: tuple[float, int, int] | None = None
    best_cuts: tuple[float, float] | None = None
    num_unique = len(value_counts)
    for first_idx in range(1, num_unique - 1):
        for second_idx in range(first_idx + 1, num_unique):
            low_count = prefix_sums[first_idx]
            mid_count = prefix_sums[second_idx] - low_count
            high_count = total - prefix_sums[second_idx]
            error = (
                (low_count - target) ** 2 + (mid_count - target) ** 2 + (high_count - target) ** 2
            )
            candidate = (error, first_idx, second_idx)
            if best_score is None or candidate < best_score:
                best_score = candidate
                best_cuts = (value_counts[first_idx - 1][0], value_counts[second_idx - 1][0])
    return best_cuts


def format_tercile_detail(
    bucket_idx: int,
    low_cut: float,
    high_cut: float,
    is_integer: bool,
) -> str:
    if is_integer:
        low_int = int(low_cut)
        high_int = int(high_cut)
        if bucket_idx == 0:
            return f"<= {low_int} tokens"
        if bucket_idx == 1:
            return f"{low_int + 1}-{high_int} tokens"
        return f">= {high_int + 1} tokens"

    if bucket_idx == 0:
        return f"<= {low_cut:.3f}"
    if bucket_idx == 1:
        return f"({low_cut:.3f}, {high_cut:.3f}]"
    return f"> {high_cut:.3f}"


def assign_tercile_slices(
    values_by_query: dict[str, float],
    labels: tuple[str, str, str],
    is_integer: bool,
) -> dict[str, tuple[str, str]]:
    cutpoints = compute_tercile_cutpoints(list(values_by_query.values()))
    if cutpoints is None:
        distinct = sorted(set(values_by_query.values()))
        assignments: dict[str, tuple[str, str]] = {}
        for query_id, value in values_by_query.items():
            idx = 0 if len(distinct) == 1 or value == distinct[0] else 2
            suffix = " tokens" if is_integer else ""
            detail = f"= {value}{suffix}" if is_integer else f"= {value:.3f}"
            assignments[query_id] = (labels[idx], detail)
        return assignments

    low_cut, high_cut = cutpoints
    assignments = {}
    for query_id, value in values_by_query.items():
        if value <= low_cut:
            bucket_idx = 0
        elif value <= high_cut:
            bucket_idx = 1
        else:
            bucket_idx = 2
        assignments[query_id] = (
            labels[bucket_idx],
            format_tercile_detail(bucket_idx, low_cut, high_cut, is_integer),
        )
    return assignments


def group_queries_by_slice(
    assignments: dict[str, tuple[str, str]],
    slice_group: str,
    ordered_labels: tuple[str, ...],
) -> list[tuple[str, str, str, list[str]]]:
    grouped: dict[str, list[str]] = {label: [] for label in ordered_labels}
    details: dict[str, str] = {}
    for query_id, (label, detail) in sorted(assignments.items()):
        grouped.setdefault(label, []).append(query_id)
        details[label] = detail

    rows: list[tuple[str, str, str, list[str]]] = []
    seen = set(ordered_labels)
    extra_labels = sorted(label for label in grouped if label not in seen)
    for label in [*ordered_labels, *extra_labels]:
        query_ids = grouped.get(label, [])
        if query_ids:
            rows.append((slice_group, label, details[label], query_ids))
        else:
            print(f"Note: slice {slice_group}={label} has 0 queries (omitted).")
    return rows


def build_dataset_slices(
    corpus: dict[str, str],
    queries: dict[str, str],
    qrels: dict[str, dict[str, int]],
    question_types: dict[str, str] | None = None,
) -> list[tuple[str, str, str, list[str]]]:
    lengths: dict[str, float] = {qid: len(tokenize_text(queries[qid])) for qid in qrels}
    overlaps = {
        qid: compute_best_lexical_overlap(queries[qid], qrels[qid], corpus) for qid in qrels
    }
    rel_slices = {
        qid: ("one", "1 relevant doc")
        if sum(1 for rel in qrels[qid].values() if rel > 0) == 1
        else ("more_than_one", ">1 relevant docs")
        for qid in qrels
    }

    length_map = assign_tercile_slices(lengths, ("short", "medium", "long"), is_integer=True)
    overlap_map = assign_tercile_slices(overlaps, ("low", "medium", "high"), is_integer=False)
    slices = group_queries_by_slice(length_map, "query_length", ("short", "medium", "long"))
    slices.extend(group_queries_by_slice(overlap_map, "lexical_overlap", ("low", "medium", "high")))
    slices.extend(group_queries_by_slice(rel_slices, "num_relevant_docs", ("one", "more_than_one")))

    if question_types:
        qtype_map = {
            qid: (question_types[qid], question_types[qid])
            for qid in qrels
            if qid in question_types
        }
        slices.extend(group_queries_by_slice(qtype_map, "question_type", ("bridge", "comparison")))
    return slices


def build_slice_rows(
    dataset_name: str,
    slice_info: tuple[str, str, str, list[str]],
    retrievers: list[str],
    scores_by_retriever: dict[str, dict[str, float]],
) -> list[dict]:
    slice_group, slice_label, slice_detail, query_ids = slice_info
    num_queries = len(query_ids)
    small_slice = num_queries < SMALL_SLICE_THRESHOLD
    if small_slice:
        print(
            f"Warning: {dataset_name} slice {slice_group}={slice_label} has only "
            f"{num_queries} queries (< {SMALL_SLICE_THRESHOLD}); do not over-read."
        )

    rows: list[dict] = []
    for retriever_name in retrievers:
        qmap = scores_by_retriever[retriever_name]
        missing = [qid for qid in query_ids if qid not in qmap]
        if missing:
            raise ValueError(
                f"{dataset_name}:{retriever_name} missing {len(missing)} queries in slice table."
            )
        rows.append(
            {
                "dataset_name": dataset_name,
                "slice_group": slice_group,
                "slice_label": slice_label,
                "slice_detail": slice_detail,
                "num_queries": num_queries,
                "small_slice": small_slice,
                "retriever_name": retriever_name,
                "ndcg_at_10": sum(qmap[qid] for qid in query_ids) / num_queries,
            }
        )
    return rows


def compute_slice_table(
    dataset_name: str,
    per_query_df: pd.DataFrame,
    slices: list[tuple[str, str, str, list[str]]],
) -> pd.DataFrame:
    retrievers = sorted(per_query_df["retriever_name"].unique(), key=sort_key_for_retriever)
    scores_by_retriever = {
        name: {str(qid): float(score) for qid, score in zip(sub["query_id"], sub["ndcg_at_10"])}
        for name, sub in per_query_df.groupby("retriever_name")
    }
    rows: list[dict] = []
    for slice_info in slices:
        rows.extend(build_slice_rows(dataset_name, slice_info, retrievers, scores_by_retriever))
    return pd.DataFrame(rows)


def analyze_dataset_slices(
    dataset_name: str,
    tables_dir: Path,
    data_dir: Path = Path("data"),
) -> Path:
    per_query_path = tables_dir / f"{dataset_name}_per_query.csv"
    if not per_query_path.exists():
        raise FileNotFoundError(f"Missing per-query table: {per_query_path}")

    per_query_df = pd.read_csv(per_query_path, dtype={"query_id": str})
    corpus, queries, qrels = load_beir_dataset(dataset_name, split="test", data_dir=data_dir)
    qtypes_path = data_dir / dataset_name / "question_types.json"
    question_types = (
        json.loads(qtypes_path.read_text(encoding="utf-8")) if qtypes_path.exists() else None
    )

    slices = build_dataset_slices(corpus, queries, qrels, question_types=question_types)
    slice_df = compute_slice_table(dataset_name, per_query_df, slices)
    out_path = tables_dir / f"{dataset_name}_slices.csv"
    slice_df.to_csv(out_path, index=False)
    print(f"\nSlices for {dataset_name} -> {out_path} ({len(slice_df)} rows)")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute per-slice nDCG@10 breakdown.")
    parser.add_argument("--dataset_name", nargs="*", default=None)
    parser.add_argument("--config_path", default="configs/default.yaml")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config_path).read_text(encoding="utf-8"))
    tables_dir = Path(config.get("results_dir", "results")) / "tables"
    data_dir = Path("data")

    if args.dataset_name:
        dataset_names = args.dataset_name
    else:
        found = {
            path.name.removesuffix("_per_query.csv") for path in tables_dir.glob("*_per_query.csv")
        }
        configured = [name for name in config.get("dataset_names", []) if name in found]
        dataset_names = configured + sorted(found - set(configured))

    for dataset_name in dataset_names:
        analyze_dataset_slices(dataset_name, tables_dir, data_dir=data_dir)


if __name__ == "__main__":
    main()
