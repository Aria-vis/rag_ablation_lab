import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import requests
import yaml
from datasets import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_beir_dataset


def hash_paragraph_text(full_text: str) -> str:
    return hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16]


def extract_context_pairs(raw_context: object) -> list[tuple[str, list[str]]]:
    if isinstance(raw_context, dict):
        titles = raw_context.get("title", [])
        sentence_lists = raw_context.get("sentences", [])
        return [(str(t), list(sents)) for t, sents in zip(titles, sentence_lists)]
    if isinstance(raw_context, list):
        return [(str(item[0]), list(item[1])) for item in raw_context if len(item) >= 2]
    raise ValueError("Unsupported HotpotQA context format.")


def extract_supporting_titles(raw_supporting: object) -> set[str]:
    if isinstance(raw_supporting, dict):
        return {
            str(title).strip() for title in raw_supporting.get("title", []) if str(title).strip()
        }
    if isinstance(raw_supporting, list):
        return {str(item[0]).strip() for item in raw_supporting if item and str(item[0]).strip()}
    raise ValueError("Unsupported HotpotQA supporting_facts format.")


def normalize_hotpot_row(raw_row: dict) -> dict | None:
    query_id = str(raw_row.get("id") or raw_row.get("_id") or "").strip()
    question_text = str(raw_row.get("question", "")).strip()
    question_type = str(raw_row.get("type", "unknown")).strip().lower()
    if not query_id or not question_text:
        return None

    context_pairs = extract_context_pairs(raw_row["context"])
    gold_titles = extract_supporting_titles(raw_row["supporting_facts"])
    paragraphs: list[tuple[str, str, str]] = []
    gold_doc_ids: set[str] = set()

    for raw_title, sentences in context_pairs:
        title = raw_title.strip()
        body = " ".join(str(sent).strip() for sent in sentences if str(sent).strip()).strip()
        full_text = f"{title} {body}".strip()
        if not full_text:
            continue
        doc_id = hash_paragraph_text(full_text)
        paragraphs.append((doc_id, title, body))
        if title in gold_titles:
            gold_doc_ids.add(doc_id)

    if not gold_doc_ids:
        return None

    return {
        "query_id": query_id,
        "question_text": question_text,
        "question_type": question_type,
        "paragraphs": paragraphs,
        "gold_doc_ids": sorted(gold_doc_ids),
    }


def load_hotpot_rows(input_json: Path | None) -> list[dict]:
    if input_json is not None:
        if not input_json.exists():
            raise FileNotFoundError(f"HotpotQA JSON file not found: {input_json}")
        return json.loads(input_json.read_text(encoding="utf-8"))

    last_error: Exception | None = None
    for dataset_id in ("hotpotqa/hotpot_qa", "hotpot_qa"):
        try:
            dataset = load_dataset(dataset_id, "distractor", split="validation")
            return [dict(row) for row in dataset]
        except (OSError, ValueError, RuntimeError, requests.RequestException) as exc:
            last_error = exc

    raise RuntimeError(
        "Failed to load HotpotQA validation set from Hugging Face "
        f"({last_error}). Download the official dev distractor JSON and pass "
        "--input_json path/to/hotpot_dev_distractor_v1.json."
    )


def write_hotpot_beir_files(
    output_dir: Path,
    corpus_records: dict[str, dict],
    queries_records: list[dict],
    qrel_lines: list[str],
    question_types: dict[str, str],
) -> None:
    qrels_dir = output_dir / "qrels"
    qrels_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "corpus.jsonl").open("w", encoding="utf-8") as handle:
        for record in corpus_records.values():
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (output_dir / "queries.jsonl").open("w", encoding="utf-8") as handle:
        for record in queries_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    (qrels_dir / "test.tsv").write_text("\n".join(qrel_lines) + "\n", encoding="utf-8")
    (output_dir / "question_types.json").write_text(
        json.dumps(question_types, indent=2, sort_keys=True), encoding="utf-8"
    )


def build_hotpot_subset(
    raw_rows: list[dict],
    output_dir: Path,
    sample_size: int,
    random_seed: int,
) -> dict[str, int]:
    normalized = [row for row in (normalize_hotpot_row(r) for r in raw_rows) if row is not None]
    normalized.sort(key=lambda row: row["query_id"])
    if sample_size > len(normalized):
        raise ValueError(f"Requested {sample_size} queries, only {len(normalized)} valid found.")

    sampled = random.Random(random_seed).sample(normalized, sample_size)
    sampled.sort(key=lambda row: row["query_id"])

    corpus_records: dict[str, dict] = {}
    queries_records: list[dict] = []
    qrel_lines = ["query-id\tcorpus-id\tscore"]
    question_types: dict[str, str] = {}
    type_counts: dict[str, int] = {}

    for row in sampled:
        query_id = row["query_id"]
        qtype = row["question_type"]
        question_types[query_id] = qtype
        type_counts[qtype] = type_counts.get(qtype, 0) + 1
        queries_records.append(
            {"_id": query_id, "text": row["question_text"], "question_type": qtype}
        )
        for doc_id, title, body in row["paragraphs"]:
            if doc_id not in corpus_records:
                corpus_records[doc_id] = {"_id": doc_id, "title": title, "text": body}
        for doc_id in row["gold_doc_ids"]:
            qrel_lines.append(f"{query_id}\t{doc_id}\t1")

    write_hotpot_beir_files(output_dir, corpus_records, queries_records, qrel_lines, question_types)
    return {
        "queries": len(sampled),
        "corpus": len(corpus_records),
        "qrels": len(qrel_lines) - 1,
        **{f"type_{k}": v for k, v in sorted(type_counts.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deduplicated HotpotQA retrieval subset.")
    parser.add_argument("--config_path", default="configs/default.yaml")
    parser.add_argument("--sample_size", type=int, default=None)
    parser.add_argument("--input_json", default=None)
    parser.add_argument("--output_dir", default="data/hotpot_subset")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config_path).read_text(encoding="utf-8"))
    sample_size = (
        args.sample_size
        if args.sample_size is not None
        else int(config.get("hotpot_sample_size", 300))
    )
    random_seed = int(config.get("random_seed", 42))
    input_path = Path(args.input_json) if args.input_json else None

    raw_rows = load_hotpot_rows(input_path)
    stats = build_hotpot_subset(
        raw_rows, Path(args.output_dir), sample_size=sample_size, random_seed=random_seed
    )
    corpus, queries, qrels = load_beir_dataset(
        Path(args.output_dir).name, split="test", data_dir=Path(args.output_dir).parent
    )
    print(f"Built {args.output_dir}: {stats}")
    print(f"Verified BEIR load: corpus={len(corpus)}, queries={len(queries)}, qrels={len(qrels)}")


if __name__ == "__main__":
    main()
