import csv
import json
from pathlib import Path


def iter_jsonl(file_path: Path):
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                yield json.loads(stripped)


def load_corpus(corpus_path: Path) -> dict[str, str]:
    corpus: dict[str, str] = {}
    for record in iter_jsonl(corpus_path):
        doc_id = str(record["_id"])
        title = str(record.get("title", "")).strip()
        body = str(record.get("text", "")).strip()
        corpus[doc_id] = f"{title} {body}".strip()
    return corpus


def load_queries(queries_path: Path) -> dict[str, str]:
    queries: dict[str, str] = {}
    for record in iter_jsonl(queries_path):
        query_id = str(record["_id"])
        queries[query_id] = str(record.get("text", "")).strip()
    return queries


def load_qrels(
    qrels_path: Path, valid_query_ids: set[str], valid_doc_ids: set[str]
) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with qrels_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            query_id = str(row["query-id"])
            doc_id = str(row["corpus-id"])
            relevance = int(float(row["score"]))

            if relevance <= 0:
                continue
            if query_id not in valid_query_ids or doc_id not in valid_doc_ids:
                continue

            if query_id not in qrels:
                qrels[query_id] = {}
            qrels[query_id][doc_id] = relevance
    return qrels


def load_beir_dataset(
    dataset_name: str, split: str = "test", data_dir: str | Path = "data"
) -> tuple[dict[str, str], dict[str, str], dict[str, dict[str, int]]]:
    """Load corpus, judged queries, and positive qrels for a BEIR dataset split."""
    dataset_dir = Path(data_dir) / dataset_name
    corpus_path = dataset_dir / "corpus.jsonl"
    queries_path = dataset_dir / "queries.jsonl"
    qrels_path = dataset_dir / "qrels" / f"{split}.tsv"

    for required_path in (corpus_path, queries_path, qrels_path):
        if not required_path.exists():
            raise FileNotFoundError(
                f"Missing dataset file: {required_path}. Run scripts/download_data.py first."
            )

    corpus = load_corpus(corpus_path)
    raw_queries = load_queries(queries_path)
    qrels = load_qrels(qrels_path, set(raw_queries.keys()), set(corpus.keys()))
    queries = {query_id: raw_queries[query_id] for query_id in qrels}
    return corpus, queries, qrels
