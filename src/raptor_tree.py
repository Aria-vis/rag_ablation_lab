import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import yaml
from sklearn.cluster import KMeans
from tqdm import tqdm

from src.data_loader import load_beir_dataset
from src.embedder import encode_texts, get_or_build_embeddings, sanitize_name
from src.llm_client import generate_text, record_llm_fallback
from src.prompts import RAPTOR_CLUSTER_SUMMARY_PROMPT


def estimate_raptor_plan(
    num_leaves: int,
    cluster_size: int = 10,
    max_levels: int = 3,
    min_nodes: int = 4,
) -> list[dict[str, int]]:
    """Estimate cluster counts and LLM summary calls per RAPTOR tree level."""
    plan: list[dict[str, int]] = []
    node_count = num_leaves
    for level in range(1, max_levels + 1):
        if node_count <= min_nodes or node_count <= 2:
            break
        n_clusters = min(node_count - 1, max(2, node_count // max(2, cluster_size)))
        plan.append({"level": level, "input_nodes": node_count, "n_clusters": n_clusters})
        node_count = n_clusters
    return plan


def truncate_cluster_texts(texts: list[str], max_chars: int = 8000) -> str:
    """Truncate each cluster text fairly so joined prompts fit model context limits."""
    non_empty = [text.strip() for text in texts if text and text.strip()]
    if not non_empty:
        return ""
    per_item = max(200, max_chars // len(non_empty))
    snippets = [text[:per_item].strip() for text in non_empty]
    return "\n\n---\n\n".join(snippets)[:max_chars]


def cluster_embeddings(vectors: np.ndarray, cluster_size: int, random_seed: int) -> list[list[int]]:
    """Group embedding row indices into sorted non-empty clusters using KMeans."""
    node_count = int(vectors.shape[0])
    n_clusters = min(node_count - 1, max(2, node_count // max(2, cluster_size)))
    model = KMeans(n_clusters=n_clusters, random_state=random_seed, n_init=1)
    labels = model.fit_predict(np.asarray(vectors, dtype="float64"))

    groups: dict[int, list[int]] = {}
    for index, label in enumerate(labels):
        groups.setdefault(int(label), []).append(index)

    ordered = [sorted(indices) for indices in groups.values() if indices]
    ordered.sort(key=lambda group: group[0])
    return ordered


def clean_summary_text(raw_text: str) -> str:
    lines = [
        line.strip()
        for line in raw_text.splitlines()
        if line.strip() and not line.strip().startswith("```")
    ]
    cleaned = " ".join(lines).strip()
    return re.sub(r"^summary\s*:\s*", "", cleaned, flags=re.IGNORECASE).strip()


def compute_raptor_prompt_hash() -> str:
    return hashlib.sha256(RAPTOR_CLUSTER_SUMMARY_PROMPT.encode("utf-8")).hexdigest()[:12]


def build_raptor_config_meta(config: dict) -> dict:
    return {
        "llm_model_name": str(config.get("llm_model_name", "")),
        "raptor_prompt_hash": compute_raptor_prompt_hash(),
        "raptor_min_nodes": int(config.get("raptor_min_nodes", 4)),
        "raptor_max_cluster_chars": int(config.get("raptor_max_cluster_chars", 8000)),
    }


def raptor_cache_matches_config(cached: dict, doc_ids: list[str], meta: dict) -> bool:
    if cached.get("leaf_ids") != doc_ids or not isinstance(cached.get("nodes"), dict):
        return False
    for key, expected in meta.items():
        if key in cached and cached[key] != expected:
            return False
    return True


def summarize_cluster_with_status(texts: list[str], config: dict) -> tuple[str, bool]:
    """Summarize one cluster with the RAPTOR prompt and return (text, is_fallback)."""
    max_chars = int(config.get("raptor_max_cluster_chars", 8000))
    joined_texts = truncate_cluster_texts(texts, max_chars=max_chars)
    prompt = RAPTOR_CLUSTER_SUMMARY_PROMPT.format(joined_texts=joined_texts)
    raw_text = generate_text(prompt, config)
    if raw_text is None:
        return truncate_cluster_texts(texts, max_chars=800), True

    cleaned = clean_summary_text(raw_text)
    if not cleaned:
        record_llm_fallback()
        return truncate_cluster_texts(texts, max_chars=800), True
    return cleaned, False


def summarize_cluster(texts: list[str], config: dict) -> str:
    """Summarize one cluster with the RAPTOR prompt or return a truncated fallback."""
    summary_text, unused_flag = summarize_cluster_with_status(texts, config)
    return summary_text


def build_raptor_cache_path(config: dict, dataset_name: str, leaf_count: int) -> Path:
    """Build deterministic cache path for a saved RAPTOR tree JSON."""
    cache_dir = Path(config.get("cache_dir", "cache")) / "raptor"
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_model = sanitize_name(str(config["embedding_model_name"]))
    safe_dataset = sanitize_name(dataset_name)
    cluster_size = int(config.get("cluster_size", 10))
    max_levels = int(config.get("max_raptor_levels", 3))
    seed = int(config.get("random_seed", 42))
    filename = (
        f"{safe_model}__{safe_dataset}__n{leaf_count}"
        f"__cs{cluster_size}__lvl{max_levels}__seed{seed}.json"
    )
    return cache_dir / filename


def build_raptor_level(
    current_ids: list[str],
    current_vectors: np.ndarray,
    nodes: dict[str, dict],
    level: int,
    config: dict,
    dataset_name: str,
) -> tuple[list[str], np.ndarray]:
    """Cluster one level, summarize each cluster, and embed the summary nodes."""
    cluster_size = int(config.get("cluster_size", 10))
    random_seed = int(config.get("random_seed", 42))
    model_name = str(config["embedding_model_name"])
    groups = cluster_embeddings(current_vectors, cluster_size, random_seed)

    next_ids: list[str] = []
    summary_texts: list[str] = []
    label = f"{dataset_name}:raptor_L{level}"
    for cluster_idx, member_indices in enumerate(tqdm(groups, desc=label, leave=False)):
        child_ids = [current_ids[idx] for idx in member_indices]
        child_texts = [nodes[node_id]["text"] for node_id in child_ids]
        summary_text, is_fallback = summarize_cluster_with_status(child_texts, config)
        node_id = f"raptor_l{level}_c{cluster_idx}"
        nodes[node_id] = {
            "node_id": node_id,
            "level": level,
            "text": summary_text,
            "child_ids": child_ids,
            "is_fallback": is_fallback,
        }
        next_ids.append(node_id)
        summary_texts.append(summary_text)

    next_vectors = encode_texts(summary_texts, model_name, batch_size=32, show_progress=False)
    return next_ids, next_vectors


def get_or_build_raptor_tree(
    corpus: dict[str, str], config: dict, build_missing: bool = True
) -> dict:
    """Load a cached RAPTOR tree or construct and cache one from corpus documents."""
    dataset_name = str(config.get("dataset_name", "unknown"))
    doc_ids = list(corpus.keys())
    cache_path = build_raptor_cache_path(config, dataset_name, len(doc_ids))
    meta = build_raptor_config_meta(config)

    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if raptor_cache_matches_config(cached, doc_ids, meta):
            return cached

    if not build_missing:
        raise FileNotFoundError(f"RAPTOR tree cache not found: {cache_path}")

    texts = [corpus[doc_id] for doc_id in doc_ids]
    current_vectors = get_or_build_embeddings(doc_ids, texts, config)
    nodes: dict[str, dict] = {
        doc_id: {"node_id": doc_id, "level": 0, "text": corpus[doc_id], "child_ids": []}
        for doc_id in doc_ids
    }

    cluster_size = int(config.get("cluster_size", 10))
    max_levels = int(config.get("max_raptor_levels", 3))
    min_nodes = int(config.get("raptor_min_nodes", 4))
    current_ids = list(doc_ids)

    for level in range(1, max_levels + 1):
        if len(current_ids) <= min_nodes or len(current_ids) <= 2:
            break
        current_ids, current_vectors = build_raptor_level(
            current_ids, current_vectors, nodes, level, config, dataset_name
        )

    fallback_node_ids = sorted(
        node_id for node_id, node in nodes.items() if node.get("is_fallback")
    )
    payload = {
        "dataset_name": dataset_name,
        "embedding_model_name": str(config["embedding_model_name"]),
        **meta,
        "clustering_method": "kmeans",
        "cluster_size": cluster_size,
        "max_raptor_levels": max_levels,
        "random_seed": int(config.get("random_seed", 42)),
        "fallback_count": len(fallback_node_ids),
        "fallback_node_ids": fallback_node_ids,
        "leaf_ids": doc_ids,
        "nodes": nodes,
    }
    cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def print_estimate(dataset_names: list[str], config: dict) -> None:
    cluster_size = int(config.get("cluster_size", 10))
    max_levels = int(config.get("max_raptor_levels", 3))
    min_nodes = int(config.get("raptor_min_nodes", 4))
    total_calls = 0

    for dataset_name in dataset_names:
        corpus = load_beir_dataset(dataset_name, split="test")[0]
        plan = estimate_raptor_plan(len(corpus), cluster_size, max_levels, min_nodes)
        ds_calls = sum(step["n_clusters"] for step in plan)
        total_calls += ds_calls
        breakdown = ", ".join(f"L{s['level']}={s['n_clusters']}" for s in plan)
        print(f"{dataset_name} (docs={len(corpus)}): {ds_calls} LLM calls [{breakdown}]")
    print(f"Total estimated RAPTOR LLM calls: {total_calls}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate or build cached RAPTOR trees.")
    parser.add_argument("--dataset_name", nargs="+", default=["scifact", "nfcorpus"])
    parser.add_argument("--config_path", default="configs/default.yaml")
    parser.add_argument("--estimate_only", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config_path).read_text(encoding="utf-8"))
    if args.estimate_only:
        print_estimate(args.dataset_name, config)
        return

    for dataset_name in args.dataset_name:
        corpus = load_beir_dataset(dataset_name, split="test")[0]
        run_config = {**config, "dataset_name": dataset_name}
        tree = get_or_build_raptor_tree(corpus, run_config)
        print(f"Built/loaded {dataset_name} RAPTOR tree with {len(tree['nodes'])} total nodes.")


if __name__ == "__main__":
    main()
