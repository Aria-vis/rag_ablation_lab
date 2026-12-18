import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retriever_registry import RETRIEVER_BUILDERS
from src.significance import paired_bootstrap_ci


def sort_key_for_retriever(retriever_name: str) -> tuple[int, str]:
    order = list(RETRIEVER_BUILDERS.keys())
    if retriever_name in order:
        return (order.index(retriever_name), retriever_name)
    return (len(order), retriever_name)


def extract_scores_by_query(
    df: pd.DataFrame, retriever_name: str, metric_name: str
) -> dict[str, float]:
    subset = df[df["retriever_name"] == retriever_name]
    if subset.empty:
        raise ValueError(f"Retriever '{retriever_name}' not found in per-query table.")
    return {str(qid): float(score) for qid, score in zip(subset["query_id"], subset[metric_name])}


def build_comparison_row(
    retriever_name: str,
    baseline_name: str,
    metric_name: str,
    cand_by_query: dict[str, float],
    baseline_by_query: dict[str, float],
    sorted_query_ids: list[str],
    bootstrap_samples: int,
    random_seed: int,
    confidence_level: float = 0.95,
) -> dict:
    if set(cand_by_query.keys()) != set(baseline_by_query.keys()):
        raise ValueError(f"Query IDs for '{retriever_name}' do not match '{baseline_name}'.")

    cand_scores = [cand_by_query[qid] for qid in sorted_query_ids]
    baseline_scores = [baseline_by_query[qid] for qid in sorted_query_ids]
    stats = paired_bootstrap_ci(
        cand_scores,
        baseline_scores,
        bootstrap_samples=bootstrap_samples,
        random_seed=random_seed,
        confidence_level=confidence_level,
    )
    return {
        "retriever_name": retriever_name,
        "baseline_name": baseline_name,
        "metric_name": metric_name,
        "confidence_level": confidence_level,
        "num_queries": len(sorted_query_ids),
        "baseline_mean": stats["baseline_mean"],
        "retriever_mean": stats["candidate_mean"],
        "mean_diff": stats["mean_diff"],
        "ci_low": stats["ci_low"],
        "ci_high": stats["ci_high"],
        "interval_excludes_zero": stats["interval_excludes_zero"],
    }


def resolve_comparison_output_path(
    tables_dir: Path,
    dataset_name: str,
    baseline_name: str,
    confidence_level: float,
    output_suffix: str,
) -> Path:
    if output_suffix:
        return tables_dir / f"{dataset_name}_vs_{baseline_name}{output_suffix}.csv"
    if abs(confidence_level - 0.95) > 1e-9:
        ci_tag = f"_ci{round(confidence_level * 1000)}"
        return tables_dir / f"{dataset_name}_vs_{baseline_name}{ci_tag}.csv"
    return tables_dir / f"{dataset_name}_vs_{baseline_name}.csv"


def compare_dataset_to_baseline(
    dataset_name: str,
    tables_dir: Path,
    baseline_name: str,
    metric_name: str,
    bootstrap_samples: int,
    random_seed: int,
    confidence_level: float = 0.95,
    output_suffix: str = "",
) -> Path:
    per_query_path = tables_dir / f"{dataset_name}_per_query.csv"
    if not per_query_path.exists():
        raise FileNotFoundError(f"Missing per-query table: {per_query_path}")

    df = pd.read_csv(per_query_path, dtype={"query_id": str})
    baseline_by_query = extract_scores_by_query(df, baseline_name, metric_name)
    sorted_query_ids = sorted(baseline_by_query.keys())
    retriever_names = sorted(
        (name for name in df["retriever_name"].unique() if name != baseline_name),
        key=sort_key_for_retriever,
    )

    rows = [
        build_comparison_row(
            retriever_name=name,
            baseline_name=baseline_name,
            metric_name=metric_name,
            cand_by_query=extract_scores_by_query(df, name, metric_name),
            baseline_by_query=baseline_by_query,
            sorted_query_ids=sorted_query_ids,
            bootstrap_samples=bootstrap_samples,
            random_seed=random_seed,
            confidence_level=confidence_level,
        )
        for name in retriever_names
    ]
    out_df = pd.DataFrame(rows)
    out_path = resolve_comparison_output_path(
        tables_dir, dataset_name, baseline_name, confidence_level, output_suffix
    )
    out_df.to_csv(out_path, index=False)
    print(f"\nPaired bootstrap vs {baseline_name} ({metric_name}) for {dataset_name} -> {out_path}")
    print(out_df.to_string(index=False))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare retrievers against baseline via bootstrap."
    )
    parser.add_argument("--dataset_name", nargs="*", default=None)
    parser.add_argument("--baseline_name", default="dense")
    parser.add_argument("--metric_name", default="ndcg_at_10")
    parser.add_argument("--confidence_level", type=float, default=0.95)
    parser.add_argument("--output_suffix", default="")
    parser.add_argument("--config_path", default="configs/default.yaml")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config_path).read_text(encoding="utf-8"))
    tables_dir = Path(config.get("results_dir", "results")) / "tables"
    bootstrap_samples = int(config.get("bootstrap_samples", 1000))
    random_seed = int(config.get("random_seed", 42))

    if args.dataset_name:
        dataset_names = args.dataset_name
    else:
        found = {
            path.name.removesuffix("_per_query.csv") for path in tables_dir.glob("*_per_query.csv")
        }
        configured = [name for name in config.get("dataset_names", []) if name in found]
        dataset_names = configured + sorted(found - set(configured))

    for dataset_name in dataset_names:
        compare_dataset_to_baseline(
            dataset_name=dataset_name,
            tables_dir=tables_dir,
            baseline_name=args.baseline_name,
            metric_name=args.metric_name,
            bootstrap_samples=bootstrap_samples,
            random_seed=random_seed,
            confidence_level=args.confidence_level,
            output_suffix=args.output_suffix,
        )


if __name__ == "__main__":
    main()
