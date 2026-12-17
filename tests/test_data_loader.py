import json
from pathlib import Path

import pytest

from src.data_loader import load_beir_dataset


def write_jsonl(path: Path, records: list[dict]) -> None:
    lines = [json.dumps(record) for record in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_load_beir_dataset_joins_title_and_filters_qrels(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "toy"
    (dataset_dir / "qrels").mkdir(parents=True)
    write_jsonl(
        dataset_dir / "corpus.jsonl",
        [
            {"_id": "d1", "title": "Cell Growth", "text": "Divides rapidly."},
            {"_id": "d2", "title": "", "text": "Abstract only."},
            {"_id": "d3", "title": "Title Only", "text": ""},
        ],
    )
    write_jsonl(
        dataset_dir / "queries.jsonl",
        [
            {"_id": "q1", "text": "  cell division  "},
            {"_id": "q2", "text": "only zero score"},
            {"_id": "q3", "text": "unjudged query"},
        ],
    )
    (dataset_dir / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t2\nq1\td2\t0\nq1\tmissing_doc\t1\nq2\td3\t0\n",
        encoding="utf-8",
    )

    corpus, queries, qrels = load_beir_dataset("toy", split="test", data_dir=tmp_path)
    assert corpus == {
        "d1": "Cell Growth Divides rapidly.",
        "d2": "Abstract only.",
        "d3": "Title Only",
    }
    assert queries == {"q1": "cell division"}
    assert qrels == {"q1": {"d1": 2}}


def test_load_beir_dataset_raises_on_missing_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_beir_dataset("missing_set", split="test", data_dir=tmp_path)
