import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_beir_dataset
from src.llm_client import generate_text, get_call_stats, reset_call_stats

SAMPLE_PROMPTS = [
    "Rewrite this question in 4 different ways: Do statins reduce heart disease risk?",
    "Rewrite this question in 4 different ways: Can vitamin D prevent respiratory infections?",
    "Rewrite this question in 4 different ways: Does metformin lower cancer mortality?",
    "Rewrite this question in 4 different ways: Are beta blockers effective for hypertension?",
    "Rewrite this question in 4 different ways: Does aspirin prevent colorectal cancer?",
    "Write a short passage (about 80 words) answering: How do vaccines trigger immunity?",
    "Write a short passage (about 80 words) answering: Why does fiber lower cholesterol?",
    "Write a short passage (about 80 words) answering: How does insulin regulate glucose?",
    "Write a short passage (about 80 words) answering: What causes antibiotic resistance?",
    "Write a short passage (about 80 words) answering: How do mitochondria produce ATP?",
    "Write one more general question for: Does turmeric reduce knee arthritis pain?",
    "Write one more general question for: Can melatonin improve sleep onset latency?",
    "Write one more general question for: Do probiotics prevent antibiotic diarrhea?",
    "Write one more general question for: Does zinc shorten common cold duration?",
    "Write one more general question for: Does aerobic exercise improve memory in seniors?",
    "Break into 2 to 4 sub-questions: How does CRISPR-Cas9 edit human genes safely?",
    "Break into 2 to 4 sub-questions: Why do mRNA vaccines need cold chain storage?",
    "Break into 2 to 4 sub-questions: How do ACE inhibitors lower blood pressure?",
    "Break into 2 to 4 sub-questions: What links gut microbiome diversity to inflammation?",
    "Break into 2 to 4 sub-questions: How does caffeine block adenosine receptors?",
]


def estimate_raptor_calls(doc_count: int, cluster_size: int) -> int:
    if cluster_size <= 1 or doc_count <= 1:
        return 0
    return round(doc_count / (cluster_size - 1))


def build_cost_table(
    avg_seconds: float,
    dataset_sizes: list[tuple[str, int, int, bool]],
    cluster_size: int,
) -> pd.DataFrame:
    rows: list[dict] = []
    for dataset_name, query_count, doc_count, include_indexing in dataset_sizes:
        techniques = [
            ("multi_query", query_count),
            ("rag_fusion", 0),
            ("hyde", query_count),
            ("step_back", query_count),
            ("decomposition", query_count),
        ]
        if include_indexing:
            raptor_calls = estimate_raptor_calls(doc_count, cluster_size)
            techniques.append(("raptor", raptor_calls))
        for technique, calls in techniques:
            rows.append(
                {
                    "dataset_name": dataset_name,
                    "retriever_name": technique,
                    "estimated_llm_calls": calls,
                    "estimated_hours": round((calls * avg_seconds) / 3600.0, 3),
                }
            )
    return pd.DataFrame(rows)


def run_speed_probes(prompts: list[str], config: dict) -> tuple[int, int, float]:
    success_count = 0
    fallback_count = 0
    total_wall_seconds = 0.0
    for index, prompt in enumerate(prompts, start=1):
        reset_call_stats()
        start_time = time.perf_counter()
        response = generate_text(prompt, config, use_cache=False)
        wall_seconds = time.perf_counter() - start_time
        stats = get_call_stats()
        total_wall_seconds += wall_seconds
        if response is not None:
            success_count += 1
            api_seconds = float(stats["original_llm_seconds"])
            print(
                f"[{index}/{len(prompts)}] ok | api={api_seconds:.2f}s | wall={wall_seconds:.2f}s"
            )
        else:
            fallback_count += 1
            print(f"[{index}/{len(prompts)}] failed | wall={wall_seconds:.2f}s")
    return success_count, fallback_count, total_wall_seconds


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark uncached LLM prompt latency.")
    parser.add_argument("--config_path", default="configs/default.yaml")
    parser.add_argument("--num_prompts", type=int, default=20)
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config_path).read_text(encoding="utf-8"))
    prompts = SAMPLE_PROMPTS[: args.num_prompts]
    success_count, fallback_count, total_wall_seconds = run_speed_probes(prompts, config)
    if success_count == 0:
        print("All speed-check prompts failed. Check .env key, model name, and rate limits.")
        sys.exit(1)

    avg_wall_seconds = total_wall_seconds / len(prompts)
    print(
        f"\nCompleted {success_count}/{len(prompts)} prompts (fallbacks={fallback_count}). "
        f"avg_wall_seconds={avg_wall_seconds:.3f}s"
    )

    dataset_sizes: list[tuple[str, int, int, bool]] = []
    for dataset_name in ("scifact", "nfcorpus"):
        corpus, queries, qrels = load_beir_dataset(dataset_name, split="test")
        dataset_sizes.append((dataset_name, len(queries) or len(qrels), len(corpus), True))
    hotpot_queries = int(config.get("hotpot_sample_size", 300))
    dataset_sizes.append(("hotpot_subset", hotpot_queries, 0, False))

    cluster_size = int(config.get("cluster_size", 10))
    table = build_cost_table(avg_wall_seconds, dataset_sizes, cluster_size)
    print("\nEstimated LLM calls and hours (using avg_wall_seconds):")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
