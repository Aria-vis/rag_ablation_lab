import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.build_hotpot_subset import build_hotpot_subset, hash_paragraph_text
from scripts.score_runs import score_dataset
from src.data_loader import load_beir_dataset


def make_hf_row(query_id: str, question: str, qtype: str, shared_para: tuple[str, list[str]]):
    unique_title = f"Title {query_id}"
    unique_sents = [f"Unique fact for {query_id}."]
    return {
        "id": query_id,
        "question": question,
        "type": qtype,
        "context": {
            "title": [shared_para[0], unique_title, f"Distractor {query_id}"],
            "sentences": [shared_para[1], unique_sents, ["Unrelated distractor text."]],
        },
        "supporting_facts": {
            "title": [shared_para[0], unique_title],
            "sent_id": [0, 0],
        },
    }


def test_build_hotpot_subset_deduplicates_hashes_and_loads_as_beir(tmp_path: Path) -> None:
    shared = ("Shared Entity", ["Shared sentence one.", "Shared sentence two."])
    hf_row_one = make_hf_row("q1", "Bridge question?", "bridge", shared)
    hf_row_two = make_hf_row("q2", "Compare question?", "comparison", shared)
    official_row_three = {
        "_id": "q3",
        "question": "Official JSON format question?",
        "type": "bridge",
        "context": [
            [shared[0], shared[1]],
            ["Unique q3", ["Fact three."]],
        ],
        "supporting_facts": [[shared[0], 0], ["Unique q3", 0]],
    }

    output_dir = tmp_path / "hotpot_subset"
    stats = build_hotpot_subset(
        [hf_row_one, hf_row_two, official_row_three],
        output_dir=output_dir,
        sample_size=2,
        random_seed=42,
    )

    assert stats["queries"] == 2
    corpus, queries, qrels = load_beir_dataset("hotpot_subset", split="test", data_dir=tmp_path)
    assert len(queries) == 2
    assert len(qrels) == 2

    shared_id = hash_paragraph_text("Shared Entity Shared sentence one. Shared sentence two.")
    assert shared_id in corpus
    for qid in queries:
        assert shared_id in qrels[qid]
        assert len(qrels[qid]) == 2

    qtypes = json.loads((output_dir / "question_types.json").read_text(encoding="utf-8"))
    assert set(qtypes.keys()) == set(queries.keys())


def test_score_dataset_adds_all_gold_recall_and_question_type_for_hotpot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    subset_dir = data_dir / "hotpot_subset"
    shared = ("Shared", ["Fact A."])
    build_hotpot_subset(
        [make_hf_row("q1", "Bridge Q?", "bridge", shared)],
        output_dir=subset_dir,
        sample_size=1,
        random_seed=42,
    )
    corpus, queries, qrels = load_beir_dataset("hotpot_subset", split="test", data_dir=data_dir)
    assert set(queries.keys()) == {"q1"}
    gold_ids = list(qrels["q1"].keys())
    distractor_ids = [doc_id for doc_id in corpus if doc_id not in gold_ids]

    raw_dir = tmp_path / "results" / "raw"
    raw_dir.mkdir(parents=True)
    raw_payload = {
        "dataset_name": "hotpot_subset",
        "retriever_name": "dense",
        "queries": {
            "q1": {
                "ranked_doc_ids": [gold_ids[0], distractor_ids[0], gold_ids[1]],
                "scores": [0.9, 0.8, 0.7],
                "wall_ms": 10.0,
                "llm_calls": 0,
                "actual_llm_seconds": 0.0,
                "original_llm_seconds": 0.0,
                "llm_fallbacks": 0,
            }
        },
    }
    (raw_dir / "hotpot_subset__dense.json").write_text(json.dumps(raw_payload), encoding="utf-8")

    monkeypatch.setattr(
        "scripts.score_runs.load_beir_dataset",
        lambda name, split="test": load_beir_dataset(name, split=split, data_dir=data_dir),
    )
    score_dataset("hotpot_subset", tmp_path / "results", data_dir=data_dir)

    scores_csv = (tmp_path / "results" / "tables" / "hotpot_subset_scores.csv").read_text()
    per_query_csv = (tmp_path / "results" / "tables" / "hotpot_subset_per_query.csv").read_text()
    assert "all_gold_recall_at_10" in scores_csv
    assert "all_gold_recall_at_100" in scores_csv
    assert "question_type" in per_query_csv
    assert "bridge" in per_query_csv
