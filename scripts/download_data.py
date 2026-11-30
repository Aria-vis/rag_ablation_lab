import argparse
import json
import sys
import zipfile
from pathlib import Path

import requests
from datasets import get_dataset_split_names, load_dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_beir_dataset

BEIR_BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"
DEFAULT_DATASETS = ["scifact", "nfcorpus"]


def dataset_files_exist(dataset_dir: Path, split: str = "test") -> bool:
    required = [
        dataset_dir / "corpus.jsonl",
        dataset_dir / "queries.jsonl",
        dataset_dir / "qrels" / f"{split}.tsv",
    ]
    return all(path.exists() and path.stat().st_size > 0 for path in required)


def safe_extract_zip(zip_path: Path, data_dir: Path, dataset_name: str) -> None:
    with zipfile.ZipFile(zip_path, "r") as archive:
        member_names = [
            name
            for name in archive.namelist()
            if not name.endswith("/") and not name.startswith("__MACOSX/")
        ]
        has_prefix = f"{dataset_name}/corpus.jsonl" in member_names
        extract_root = data_dir if has_prefix else data_dir / dataset_name
        extract_root.mkdir(parents=True, exist_ok=True)
        resolved_root = extract_root.resolve()

        for member_name in member_names:
            target_path = (extract_root / member_name).resolve()
            if not target_path.is_relative_to(resolved_root):
                raise ValueError(f"Unsafe zip path: {member_name}")
            archive.extract(member_name, extract_root)


def download_beir_zip(dataset_name: str, data_dir: Path) -> bool:
    url = f"{BEIR_BASE_URL}/{dataset_name}.zip"
    zip_path = data_dir / f"{dataset_name}.zip"
    data_dir.mkdir(parents=True, exist_ok=True)

    try:
        print(f"Downloading {dataset_name} from {url}")
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()
        total_bytes = int(response.headers.get("content-length", 0))

        with (
            zip_path.open("wb") as handle,
            tqdm(total=total_bytes, unit="B", unit_scale=True, desc=dataset_name) as bar,
        ):
            for chunk in response.iter_content(chunk_size=65536):
                if chunk:
                    handle.write(chunk)
                    bar.update(len(chunk))

        safe_extract_zip(zip_path, data_dir, dataset_name)
    except (requests.RequestException, zipfile.BadZipFile, OSError, ValueError) as exc:
        print(f"Official BEIR zip failed for {dataset_name}: {exc}")
        return False
    finally:
        if zip_path.exists():
            zip_path.unlink()

    return dataset_files_exist(data_dir / dataset_name)


def download_from_huggingface(dataset_name: str, data_dir: Path) -> None:
    print(f"Falling back to Hugging Face BeIR/{dataset_name}")
    dataset_dir = data_dir / dataset_name
    qrels_dir = dataset_dir / "qrels"
    qrels_dir.mkdir(parents=True, exist_ok=True)

    corpus_ds = load_dataset(f"BeIR/{dataset_name}", "corpus", split="corpus")
    with (dataset_dir / "corpus.jsonl").open("w", encoding="utf-8") as handle:
        for row in corpus_ds:
            record = {
                "_id": str(row.get("_id", row.get("id", ""))),
                "title": str(row.get("title") or ""),
                "text": str(row.get("text") or ""),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    queries_ds = load_dataset(f"BeIR/{dataset_name}", "queries", split="queries")
    with (dataset_dir / "queries.jsonl").open("w", encoding="utf-8") as handle:
        for row in queries_ds:
            record = {
                "_id": str(row.get("_id", row.get("id", ""))),
                "text": str(row.get("text") or ""),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    qrels_repo = f"BeIR/{dataset_name}-qrels"
    split_names = get_dataset_split_names(qrels_repo)
    for split_name in split_names:
        qrels_ds = load_dataset(qrels_repo, split=split_name)
        with (qrels_dir / f"{split_name}.tsv").open("w", encoding="utf-8", newline="") as handle:
            handle.write("query-id\tcorpus-id\tscore\n")
            for row in qrels_ds:
                query_id = str(row.get("query-id", row.get("query_id", "")))
                doc_id = str(row.get("corpus-id", row.get("corpus_id", "")))
                score = row.get("score", 0)
                handle.write(f"{query_id}\t{doc_id}\t{score}\n")


def download_dataset(dataset_name: str, data_dir: Path, force: bool = False) -> None:
    dataset_dir = data_dir / dataset_name
    if not force and dataset_files_exist(dataset_dir):
        print(f"Dataset {dataset_name} already present at {dataset_dir}")
        return

    if not download_beir_zip(dataset_name, data_dir):
        download_from_huggingface(dataset_name, data_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download BEIR datasets locally.")
    parser.add_argument("--dataset_names", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    for dataset_name in args.dataset_names:
        download_dataset(dataset_name, data_dir, force=args.force)
        corpus, queries, qrels = load_beir_dataset(dataset_name, split="test", data_dir=data_dir)
        print(
            f"{dataset_name}: corpus={len(corpus)}, queries={len(queries)}, "
            f"judged_queries={len(qrels)}"
        )


if __name__ == "__main__":
    main()
