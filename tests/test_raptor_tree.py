from pathlib import Path

import numpy as np
import pytest

from src import raptor_tree


def test_estimate_raptor_plan_matches_expected_dataset_totals() -> None:
    scifact_plan = raptor_tree.estimate_raptor_plan(5183, cluster_size=10, max_levels=3)
    nfcorpus_plan = raptor_tree.estimate_raptor_plan(3633, cluster_size=10, max_levels=3)

    assert [step["n_clusters"] for step in scifact_plan] == [518, 51, 5]
    assert sum(step["n_clusters"] for step in scifact_plan) == 574
    assert [step["n_clusters"] for step in nfcorpus_plan] == [363, 36, 3]
    assert sum(step["n_clusters"] for step in nfcorpus_plan) == 402
    assert raptor_tree.estimate_raptor_plan(2, cluster_size=10, max_levels=3) == []


def test_truncate_cluster_texts_preserves_every_doc_within_budget() -> None:
    texts = ["Alpha " * 100, "Beta " * 100, "Gamma " * 100]
    joined = raptor_tree.truncate_cluster_texts(texts, max_chars=900)

    assert len(joined) <= 900
    assert "Alpha" in joined
    assert "Beta" in joined
    assert "Gamma" in joined


def test_cluster_embeddings_is_deterministic_and_covers_all_indices() -> None:
    rng = np.random.default_rng(42)
    vectors = rng.standard_normal((15, 8)).astype("float32")

    groups_one = raptor_tree.cluster_embeddings(vectors, cluster_size=5, random_seed=42)
    groups_two = raptor_tree.cluster_embeddings(vectors, cluster_size=5, random_seed=42)

    assert groups_one == groups_two
    assert len(groups_one) == 3
    flattened = sorted(idx for group in groups_one for idx in group)
    assert flattened == list(range(15))


def test_get_or_build_raptor_tree_caches_and_preserves_hierarchy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = {f"d{idx}": f"Document {idx} text content" for idx in range(12)}
    config = {
        "dataset_name": "mini",
        "embedding_model_name": "fake-embedder",
        "cache_dir": str(tmp_path),
        "cluster_size": 4,
        "max_raptor_levels": 3,
        "raptor_min_nodes": 4,
        "random_seed": 42,
    }

    def fake_vectors(texts: list[str]) -> np.ndarray:
        rng = np.random.default_rng(len(texts))
        return rng.standard_normal((len(texts), 6)).astype("float32")

    llm_calls = 0

    def fake_generate(prompt: str, cfg: dict) -> str:
        nonlocal llm_calls
        llm_calls += 1
        return f"Summary {llm_calls}"

    monkeypatch.setattr(
        raptor_tree, "get_or_build_embeddings", lambda ids, texts, cfg: fake_vectors(texts)
    )
    monkeypatch.setattr(
        raptor_tree,
        "encode_texts",
        lambda texts, model_name, batch_size=32, show_progress=False: fake_vectors(texts),
    )
    monkeypatch.setattr(raptor_tree, "generate_text", fake_generate)

    tree = raptor_tree.get_or_build_raptor_tree(corpus, config)
    assert llm_calls == 3
    nodes = tree["nodes"]
    level_zero = [n for n in nodes.values() if n["level"] == 0]
    level_one = [n for n in nodes.values() if n["level"] == 1]
    assert len(level_zero) == 12
    assert len(level_one) == 3
    assert sorted(cid for node in level_one for cid in node["child_ids"]) == sorted(corpus.keys())

    cached_tree = raptor_tree.get_or_build_raptor_tree(corpus, config)
    assert cached_tree == tree
    assert llm_calls == 3


def test_get_or_build_raptor_tree_does_not_write_partial_cache_on_quota_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = {f"d{idx}": f"Doc {idx}" for idx in range(10)}
    config = {
        "dataset_name": "quota_test",
        "embedding_model_name": "fake-embedder",
        "cache_dir": str(tmp_path),
        "cluster_size": 5,
        "max_raptor_levels": 2,
        "random_seed": 42,
    }
    monkeypatch.setattr(
        raptor_tree,
        "get_or_build_embeddings",
        lambda ids, texts, cfg: np.eye(len(ids), dtype="float32"),
    )

    def raise_quota(prompt: str, cfg: dict) -> str:
        raise RuntimeError("Daily LLM quota exhausted")

    monkeypatch.setattr(raptor_tree, "generate_text", raise_quota)

    with pytest.raises(RuntimeError, match="Daily LLM quota exhausted"):
        raptor_tree.get_or_build_raptor_tree(corpus, config)

    assert list((tmp_path / "raptor").glob("*.json")) == []


def test_raptor_tree_records_fallbacks_and_invalidates_on_llm_model_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = {f"d{idx}": f"Body {idx}" for idx in range(6)}
    config = {
        "dataset_name": "meta_test",
        "embedding_model_name": "fake-embedder",
        "llm_model_name": "model-a",
        "cache_dir": str(tmp_path),
        "cluster_size": 3,
        "max_raptor_levels": 1,
        "raptor_min_nodes": 2,
        "random_seed": 42,
    }
    monkeypatch.setattr(
        raptor_tree,
        "get_or_build_embeddings",
        lambda ids, texts, cfg: np.eye(len(ids), dtype="float32"),
    )
    monkeypatch.setattr(
        raptor_tree,
        "encode_texts",
        lambda texts, model_name, batch_size=32, show_progress=False: np.eye(
            len(texts), dtype="float32"
        ),
    )

    calls = 0

    def fake_generate(prompt: str, cfg: dict) -> str | None:
        nonlocal calls
        calls += 1
        return None if calls == 1 else f"Summary from {cfg['llm_model_name']}"

    monkeypatch.setattr(raptor_tree, "generate_text", fake_generate)

    tree = raptor_tree.get_or_build_raptor_tree(corpus, config)
    assert tree["fallback_count"] == 1
    assert tree["fallback_node_ids"] == ["raptor_l1_c0"]
    assert tree["nodes"]["raptor_l1_c0"]["is_fallback"] is True
    assert tree["nodes"]["raptor_l1_c1"]["is_fallback"] is False

    rebuilt = raptor_tree.get_or_build_raptor_tree(corpus, {**config, "llm_model_name": "model-b"})
    assert rebuilt["llm_model_name"] == "model-b"
    assert rebuilt["fallback_count"] == 0
