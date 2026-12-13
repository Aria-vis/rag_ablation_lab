# rag_ablation_lab

A retrieval benchmark I built to compare search methods on public datasets. It measures ranking quality, query time, and LLM use, then compares each method with a dense-search baseline. The core retrievers are implemented directly, without LangChain, LlamaIndex, or Haystack.

## Repository Layout

- `configs/`: shared benchmark defaults (`default.yaml`).
- `src/`: data loading, FAISS vector indexing, SQLite LLM caching, ranking metrics, bootstrap significance tests, RAPTOR tree builder, and retriever implementations (`src/retrievers/`).
- `scripts/`: dataset downloaders, experiment runner, scoring, baseline comparison, slice analysis, and plotting scripts.
- `tests/`: unit tests covering metrics, fusion, query rewriting, caching, RAPTOR, bootstrap tests, slicing, and plotting.
- `results/`: score tables, slice tables, and figures. Raw per-query runs are kept in the gitignored `results/raw/` folder; data, caches, notes, and `.env` are also gitignored.

## Setup

Create a virtual environment and install the pinned dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On Linux or macOS, activate with `source .venv/bin/activate`.

The LLM-based methods and a new RAPTOR tree need an OpenAI-compatible API key in `.env`. Dense, BM25, hybrid, and cross-encoder methods run without that key. Copy the example file and add your key only if you plan to use those LLM features:

```powershell
copy .env.example .env
```

Download the BEIR datasets and build the HotpotQA retrieval subset:

```powershell
python scripts/download_data.py
python scripts/build_hotpot_subset.py
```

Check that the main dependencies and local retrieval components are available:

```powershell
python scripts/check_env.py
```

## Running Experiments and Rebuilding Results

Run a single retriever on a dataset (writes raw rankings under `results/raw/`):

```powershell
python scripts/run_experiment.py --dataset_name scifact --retriever_name bm25
```

To run the full set of reported experiments, run the 11 retrievers on SciFact and NFCorpus, then the 9 retrievers used on HotpotQA. LLM methods can take a long time and use API quota. The local response and tree caches help avoid repeating work when you rerun them.

```powershell
$beir_retrievers = @("dense", "bm25", "hybrid_rrf", "dense_rerank", "hybrid_rerank", "multi_query", "rag_fusion", "hyde", "step_back", "decomposition", "raptor")
foreach ($dataset_name in @("scifact", "nfcorpus")) {
    foreach ($retriever_name in $beir_retrievers) {
        python scripts/run_experiment.py --dataset_name $dataset_name --retriever_name $retriever_name
        if ($LASTEXITCODE -ne 0) { throw "Run failed: $dataset_name / $retriever_name" }
    }
}

$hotpot_retrievers = @("dense", "bm25", "hybrid_rrf", "hybrid_rerank", "multi_query", "rag_fusion", "hyde", "step_back", "decomposition")
foreach ($retriever_name in $hotpot_retrievers) {
    python scripts/run_experiment.py --dataset_name hotpot_subset --retriever_name $retriever_name
    if ($LASTEXITCODE -ne 0) { throw "Run failed: hotpot_subset / $retriever_name" }
}
```

The first time you build RAPTOR trees, estimate the number of summary calls and then build them:

```powershell
python -m src.raptor_tree --dataset_name scifact nfcorpus --estimate_only
python -m src.raptor_tree --dataset_name scifact nfcorpus
```

After the runs finish, rebuild the score tables, paired comparisons, slice tables, and figures from `results/raw/`:

```powershell
python scripts/score_runs.py
python scripts/compare_to_baseline.py
python scripts/slice_analysis.py
python scripts/make_plots.py
```

Run the test suite:

```powershell
pytest -q
```

The experiment uses `BAAI/bge-small-en-v1.5` for embeddings, `cross-encoder/ms-marco-MiniLM-L-6-v2` for reranking, and `gemini-3.5-flash-lite` for LLM methods. The remaining settings, including the random seed and bootstrap sample count, are in `configs/default.yaml`.

## Datasets

| Dataset | Corpus Docs | Test Queries | Task Description | Split & Sampling Notes |
|---|---:|---:|---|---|
| `scifact` | 5,183 | 300 | Scientific claim verification against paper abstracts | Full test split (`277` single-doc and `23` multi-doc queries) |
| `nfcorpus` | 3,633 | 323 | Medical queries against nutrition abstracts | Full test split (`median=2` tokens/query; `23` single-doc and `300` multi-doc queries) |
| `hotpot_subset` | 2,987 | 300 | Multi-hop QA (`242` `bridge`, `58` `comparison`) | Seed-42 sample from HotpotQA distractor validation set; deduplicated paragraphs (`600` qrels, `2` gold docs per query). Reduced from the planned 1,000 questions to fit the free-tier request budget. |

## Methods

Query-rewriting methods use the same dense encoder and document index. They differ in how they change or expand the query and combine the resulting rankings.

| Method | Category | Design |
|---|---|---|
| `dense` | Baseline | Embeds documents and queries with `BAAI/bge-small-en-v1.5` and searches with FAISS inner product (`IndexFlatIP`). |
| `bm25` | Baseline | Keyword scoring via `BM25Okapi` over lowercase regex word tokens (`src/tokenizer.py`). |
| `hybrid_rrf` | Fusion | Merges `dense` and `bm25` top-100 lists using reciprocal rank fusion (`rrf_k=60`). |
| `dense_rerank` | Rerank | Reorders top-50 `dense` candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2` (evaluated on BEIR sets). |
| `hybrid_rerank` | Rerank | Reorders top-50 `hybrid_rrf` candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2`. |
| `multi_query` | LLM Rewrite | Generates `4` paraphrases, runs `dense` search on each plus the original query, and merges by max similarity score. |
| `rag_fusion` | LLM Rewrite | Reuses the cached `multi_query` variants and merges ranked lists with reciprocal rank fusion (`rrf_k=60`). |
| `hyde` | LLM Rewrite | Generates an ~80-word hypothetical answer passage and runs `dense` search with its embedding. |
| `step_back` | LLM Rewrite | Generates one broader background question and merges `dense` results for original + step-back via RRF. |
| `decomposition` | LLM Rewrite | Splits the query into 2 to 4 sub-questions, searches each plus the original query in parallel, and merges the rankings with RRF. It does not use answers from earlier sub-questions. |
| `raptor` | Tree Index | Groups documents with KMeans, summarizes each group, and indexes the summaries alongside the original documents. A summary hit expands to its documents, ordered by dense similarity to the query. Uses `cluster_size=10`, at most 3 levels, and seed 42. Evaluated on the BEIR datasets. |

## Results

The tables below come from `results/tables/`. They report ranking scores, average LLM calls, and estimated seconds per query. The confidence interval is for the change in nDCG@10 compared with `dense`; `excl. 0` means the interval does not include zero. Every scored run had a query-time fallback rate of `0.0`. While building the NFCorpus RAPTOR tree, one of 402 summary calls received a temporary HTTP 503 and used a fallback summary.

### SciFact (`results/tables/scifact_scores.csv`, `results/tables/scifact_vs_dense.csv`)

| retriever_name | recall@10 | recall@100 | mrr@10 | ndcg@10 | llm_calls | est_s/q | diff vs `dense` [95% CI] | excl. 0 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `dense` | 0.836222 | 0.941667 | 0.682193 | 0.712707 | 0.0 | 0.0333 | baseline | — |
| `bm25` | 0.774000 | 0.873056 | 0.618615 | 0.651893 | 0.0 | 0.0280 | -0.060814 [-0.095793, -0.025366] | True |
| `hybrid_rrf` | 0.814889 | 0.965000 | 0.675636 | 0.704301 | 0.0 | 0.0951 | -0.008406 [-0.035016, +0.018305] | False |
| `dense_rerank` | 0.822889 | 0.941667 | 0.664284 | 0.695865 | 0.0 | 6.3773 | -0.016842 [-0.043165, +0.011510] | False |
| `hybrid_rerank` | 0.828889 | 0.965000 | 0.664159 | 0.696522 | 0.0 | 5.7056 | -0.016185 [-0.043927, +0.012874] | False |
| `multi_query` | 0.849222 | 0.946667 | 0.685483 | 0.720361 | 1.0 | 1.3942 | +0.007654 [-0.007271, +0.023751] | False |
| `rag_fusion` | 0.846889 | 0.950000 | 0.677143 | 0.712795 | 1.0 | 1.4029 | +0.000088 [-0.018250, +0.016661] | False |
| `hyde` | 0.888778 | 0.966667 | 0.699770 | 0.745328 | 1.0 | 2.0002 | +0.032621 [+0.003619, +0.060246] | True |
| `step_back` | 0.792333 | 0.945000 | 0.622079 | 0.659033 | 1.0 | 3.7017 | -0.053674 [-0.080265, -0.028414] | True |
| `decomposition` | 0.823556 | 0.946667 | 0.648437 | 0.685230 | 1.0 | 3.4247 | -0.027477 [-0.048166, -0.007902] | True |
| `raptor` | 0.823000 | 0.923333 | 0.680332 | 0.708751 | 0.0 | 0.0685 | -0.003956 [-0.011175, +0.003556] | False |

### NFCorpus (`results/tables/nfcorpus_scores.csv`, `results/tables/nfcorpus_vs_dense.csv`)

| retriever_name | recall@10 | recall@100 | mrr@10 | ndcg@10 | llm_calls | est_s/q | diff vs `dense` [95% CI] | excl. 0 |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `dense` | 0.161950 | 0.311126 | 0.526855 | 0.343012 | 0.0 | 0.0292 | baseline | — |
| `bm25` | 0.152211 | 0.236772 | 0.509745 | 0.306654 | 0.0 | 0.0047 | -0.036358 [-0.057763, -0.015185] | True |
| `hybrid_rrf` | 0.162935 | 0.305485 | 0.551210 | 0.343387 | 0.0 | 0.0466 | +0.000375 [-0.014215, +0.014501] | False |
| `dense_rerank` | 0.163565 | 0.311126 | 0.567065 | 0.348626 | 0.0 | 5.0312 | +0.005614 [-0.009695, +0.019783] | False |
| `hybrid_rerank` | 0.166270 | 0.305485 | 0.576425 | 0.355865 | 0.0 | 4.9161 | +0.012853 [-0.004424, +0.029279] | False |
| `multi_query` | 0.168950 | 0.323126 | 0.535657 | 0.346830 | 1.0 | 2.7507 | +0.003818 [-0.008877, +0.017203] | False |
| `rag_fusion` | 0.161850 | 0.328636 | 0.525944 | 0.334044 | 1.0 | 2.7415 | -0.008968 [-0.020981, +0.002229] | False |
| `hyde` | 0.175422 | 0.340656 | 0.565624 | 0.354352 | 1.0 | 1.3668 | +0.011340 [-0.007061, +0.029024] | False |
| `step_back` | 0.165322 | 0.317137 | 0.512485 | 0.339192 | 1.0 | 3.7243 | -0.003820 [-0.010613, +0.002737] | False |
| `decomposition` | 0.172083 | 0.321601 | 0.522045 | 0.350809 | 1.0 | 3.3059 | +0.007798 [-0.001253, +0.017189] | False |
| `raptor` | 0.163631 | 0.319662 | 0.513357 | 0.346478 | 0.0 | 0.0518 | +0.003466 [-0.006886, +0.013560] | False |

### HotpotQA Subset (`results/tables/hotpot_subset_scores.csv`, `results/tables/hotpot_subset_vs_dense.csv`)

| retriever_name | recall@10 | recall@100 | all_gold@10 | all_gold@100 | mrr@10 | ndcg@10 | llm_calls | est_s/q | diff vs `dense` [95% CI] | excl. 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `dense` | 0.931667 | 0.993333 | 0.873333 | 0.986667 | 0.948861 | 0.883295 | 0.0 | 0.0356 | baseline | — |
| `bm25` | 0.861667 | 0.970000 | 0.736667 | 0.940000 | 0.851862 | 0.749999 | 0.0 | 0.0109 | -0.133297 [-0.158693, -0.109461] | True |
| `hybrid_rrf` | 0.943333 | 0.993333 | 0.890000 | 0.986667 | 0.933250 | 0.862152 | 0.0 | 0.0454 | -0.021143 [-0.035334, -0.006596] | True |
| `hybrid_rerank` | 0.943333 | 0.993333 | 0.890000 | 0.986667 | 0.957537 | 0.883251 | 0.0 | 3.2462 | -0.000044 [-0.015742, +0.015600] | False |
| `multi_query` | 0.933333 | 0.991667 | 0.876667 | 0.983333 | 0.942365 | 0.883874 | 1.0 | 2.5941 | +0.000579 [-0.008499, +0.009214] | False |
| `rag_fusion` | 0.926667 | 0.993333 | 0.863333 | 0.986667 | 0.950556 | 0.882414 | 1.0 | 2.4722 | -0.000882 [-0.007628, +0.005969] | False |
| `hyde` | 0.930000 | 0.986667 | 0.883333 | 0.976667 | 0.932948 | 0.876291 | 1.0 | 1.9614 | -0.007004 [-0.032756, +0.017370] | False |
| `step_back` | 0.860000 | 0.995000 | 0.726667 | 0.990000 | 0.927254 | 0.811121 | 1.0 | 0.9510 | -0.072174 [-0.089845, -0.055086] | True |
| `decomposition` | 0.796667 | 0.995000 | 0.636667 | 0.990000 | 0.764011 | 0.686229 | 1.0 | 1.4089 | -0.197066 [-0.229671, -0.168330] | True |

## Figures

![nDCG@10 per retriever with paired bootstrap confidence intervals](results/figures/ndcg_by_retriever.png)

![Retrieval quality vs estimated uncached latency](results/figures/quality_vs_cost.png)

![nDCG@10 across query-document lexical overlap terciles](results/figures/ndcg_by_lexical_overlap.png)

## Findings

- **Dense search is a strong baseline.** BM25 scores lower than dense on all three datasets, with paired intervals below zero. Of the tested extensions, only HyDE on SciFact has a higher nDCG@10 with an interval entirely above zero: `0.745328` vs `0.712707` for dense (difference `+0.032621`, 95% CI `[+0.003619, +0.060246]`). Other methods with higher point scores have intervals that include zero.
- **Lexical overlap changes which method does well.** On low-overlap SciFact queries, BM25 scores `0.269986` nDCG@10 compared with `0.453158` for dense. On high-overlap queries, BM25 scores `0.927320`, slightly above dense at `0.913450`. NFCorpus shows the same pattern. This is a pattern in these slices; it does not prove that a query router would improve results.
- **Finding more relevant documents does not guarantee good top-10 ordering.** On HotpotQA, hybrid RRF retrieves both gold documents for `0.890000` of queries at 10, compared with `0.873333` for dense. Its nDCG@10 is lower, though, and its paired interval is below zero (`-0.021143`, 95% CI `[-0.035334, -0.006596]`). Decomposition retrieves at least one relevant document for `0.995000` of queries by rank 100 and both gold documents for `0.990000`, but its nDCG@10 is `0.686229`, compared with `0.883295` for dense. In a checked failure case, different sub-questions found different entities; generic paragraphs repeated across more result lists gained more RRF weight and pushed some gold documents down.
- **More expensive methods did not reliably improve ranking.** Cross-encoder reranking took about `5` to `6.4` seconds per query on SciFact and NFCorpus, compared with about `0.03` seconds for dense, without a significant nDCG@10 gain. Query-rewriting methods took about `0.95` to `3.72` seconds per query. RAPTOR required `976` cluster summaries across the two BEIR datasets and did not show a significant nDCG@10 improvement over dense on either one.
- **Step-back and decomposition hurt on some datasets.** Their nDCG@10 intervals are below zero on SciFact. On HotpotQA, step-back is `0.811121` and decomposition is `0.686229`, both below dense at `0.883295`; both paired intervals exclude zero.

### What I Would Try Next
- Replace flat unweighted `rrf_k=60` in parallel `decomposition` with rank-1-preserving interleaving or original-query upweighting, and compare against true iterative two-hop retrieval with an answer reader.
- Evaluate `raptor` and document-level summary indexing on multi-page chunked documents where high-level summaries can bridge distant sections.
- Test a lightweight lexical-overlap router (`bm25` or `hybrid_rrf` on high-overlap queries; `dense` or `hyde` on low-overlap queries) against static pipelines.

## Limitations

- **The documents are short.** SciFact and NFCorpus contain paper abstracts. HotpotQA contains single Wikipedia paragraphs, not full articles. Summary indexing was left out because it would take 8,816 LLM calls to summarize these already-short texts. RAPTOR uses KMeans, as allowed in the plan, instead of UMAP plus GMM; on these datasets it mostly measures the cost of building and searching a tree.
- **ColBERT was not run.** The available wrappers conflicted with the Windows CPU environment or would add LangChain and LlamaIndex dependencies. The benchmark therefore has no late-interaction reranking result.
- **HotpotQA is a sample.** The subset uses 300 questions and 2,987 deduplicated paragraphs, rather than the planned 1,000 questions or full Wikipedia. The sample was reduced to fit the free-tier request budget. Dense reranking and RAPTOR were not run on this dataset; hybrid reranking was.
- **This evaluates retrieval, not answers.** The metrics measure whether relevant documents are retrieved and how highly they rank. They do not measure answer correctness or faithfulness. Decomposition searches sub-questions in parallel; it does not use an answer from one hop to guide the next.
- **LLM runs used a free tier.** The experiments used `gemini-3.5-flash-lite`, with a 500-request daily cap and 4-second spacing at the time of the runs. One of 402 NFCorpus RAPTOR summary calls received a temporary HTTP 503 and used a fallback summary. LLM limits can affect how quickly a new user can reproduce the runs; the local cache reuses responses on later runs.
- **Some slices are small.** The SciFact slice with more than one relevant document and the NFCorpus slice with one relevant document each contain 23 queries. They are flagged with `small_slice=True` and should be treated as descriptive, not conclusive.
- **Bootstrap intervals are unadjusted.** Each interval is a nominal 95% paired bootstrap interval for one retriever-to-dense comparison. No correction was applied for testing many retrievers across multiple datasets, so treat isolated wins as exploratory findings.
