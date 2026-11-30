import argparse
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_beir_dataset
from src.retriever_registry import RETRIEVER_BUILDERS, get_retriever_builder
from src.runner import run_retriever_on_queries, write_raw_run


def load_config(config_path: Path) -> dict:
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one retriever on one dataset.")
    parser.add_argument("--dataset_name", required=True)
    parser.add_argument("--retriever_name", required=True, choices=list(RETRIEVER_BUILDERS.keys()))
    parser.add_argument("--config_path", default="configs/default.yaml")
    parser.add_argument("--top_k", type=int, default=None)
    args = parser.parse_args()

    config = load_config(Path(args.config_path))
    top_k = args.top_k if args.top_k is not None else int(config.get("top_k", 100))
    run_config = {**config, "dataset_name": args.dataset_name, "top_k": top_k}

    corpus, queries, qrels = load_beir_dataset(args.dataset_name, split="test")
    builder = get_retriever_builder(args.retriever_name)
    retrieve = builder(corpus, run_config)

    query_runs = run_retriever_on_queries(
        retrieve,
        queries,
        top_k,
        progress_label=f"{args.dataset_name}:{args.retriever_name}",
    )
    output_path = write_raw_run(args.dataset_name, args.retriever_name, run_config, query_runs)
    print(f"Saved {len(query_runs)} queries (judged={len(qrels)}) to {output_path}")


if __name__ == "__main__":
    main()
