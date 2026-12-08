<div align="center">

[![Completed](https://img.shields.io/badge/Completed-6.12.2026-4CAF50?style=for-the-badge)](#)
[![Grade](https://img.shields.io/badge/Grade-125%25%2F100%25-FF9800?style=for-the-badge)](#)
[![Linux](https://img.shields.io/badge/Linux-FCC624?style=for-the-badge&logo=linux&logoColor=black)](#)

[![uv](https://img.shields.io/badge/uv-DE5FE9?style=for-the-badge)](#)
[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](#)
[![Fire CLI](https://img.shields.io/badge/Fire-CLI-E53935?style=for-the-badge)](#)

[![Regex](https://img.shields.io/badge/Regex-6C3FC0?style=for-the-badge)](#)
[![FastAPI](https://img.shields.io/badge/FastAPI-Uvicorn-009688?style=for-the-badge&logo=fastapi&logoColor=white)](#)
[![AI](https://img.shields.io/badge/Qwen3%20%2F%20Google--genai-4285F4?style=for-the-badge&logo=google&logoColor=white)](#)
[![Pydantic](https://img.shields.io/badge/Pydantic-E92063?style=for-the-badge&logo=pydantic&logoColor=white)](#)

</div>

*This project has been created as part of the 42 curriculum by dporhomo.*

# RAG-against-the-machine

## Table of Contents

- [Description](#description)
  - [Objective](#objective)
  - [Overview](#overview)
  - [Technical Stack](#technical-stack)
- [Instructions](#instructions)
- [Execution & Expected Output](#execution--expected-output)
- [Resources](#resources)
  - [AI Usage](#ai-usage)
- [Implementation](#implementation)
  - [System Architecture](#system-architecture)
  - [Traversal Strategy](#traversal-strategy)
  - [Chunking Strategy](#chunking-strategy)
  - [Retrieval Method](#retrieval-method)
  - [Performance Analysis](#performance-analysis)
  - [Answer Generation Methods](#answer-generation-methods)
  - [Web UI Features, Responsiveness & UX Enhancements](#web-ui-features-responsiveness--ux-enhancements)
  - [Design Decisions](#design-decisions)
  - [Challenges Faced](#challenges-faced)
  - [Example Usage](#example-usage)
  - [What Could Be Improved](#what-could-be-improved)

---

## Description

Local Retrieval-Augmented Generation (RAG) system over a software repository and documentation corpus, combining lexical retrieval, context assembly, local LLM answer generation, and `Recall@k` evaluation.

### Objective

* Ingest and chunk repository source code and documentation files into a persistent search index.
* Retrieve top-$k$ relevant context spans for single queries and batch datasets.
* Ground answers in retrieved spans using a local LLM while handling edge cases and invalid inputs without unhandled tracebacks.
* Evaluate retrieval quality against ground-truth spans using `Recall@k`.

#### Minimal Performance Requirements

* Indexing time: at most 5 minutes for the whole corpus.
* Retrieval throughput: at most 90 seconds for 200 questions.
* Recall@5: at least 80% on docs questions and 50% on code questions.

### Overview

#### Implemented Mandatory Features

* **Corpus Ingestion & Indexing:** Traverses allowed file extensions, chunks text with syntax-aware splitting (`src/indexing/chunking.py`) and tokenization (`src/indexing/tokenizer.py`), builds a BM25/IDF index (`src/indexing/idf.py`, `src/indexing/indexer.py`), and persists index state (`config.json` defaults).
* **Single-Query & Batch Retrieval:** Supports single-query search (`search`) and batch dataset retrieval (`search_dataset`, `src/dataset_runner.py`), outputting `StudentSearchResults` JSON payloads.
* **Grounded Answer Generation:** Builds character-bounded context strings (`src/generation/prompts.py`) from retrieved spans and generates answers via a local LLM (`src/generation/generator.py`) for single queries (`answer`) and batch datasets (`answer_dataset`, outputting `StudentSearchResultsAndAnswer`).
* **Resilient CLI & Error Handling:** Exposes `index`, `search`, `search_dataset`, `answer`, `answer_dataset`, `evaluate`, and `serve` via Python Fire with input validation (`k <= 0` early abort), path sanitization, and graceful error reporting without Python tracebacks.
* **Retrieval Evaluation (`Recall@k`):** Built-in `evaluate` command (`src/evaluator.py`) and full compatibility with `moulinette-ubuntu` span-overlap evaluation across documentation and code datasets.

#### Mandatory Retrieval Performance (`moulinette-ubuntu`, `--k=10 --max_context_length=2000`)

After the implementation of the mandatory features, the program demonstrated the following performance:

* **Corpus Traversal & Chunking:** `< 2s` for `2,621` files.
* **Indexing without Semantic Embeddings:** `< 1m 9s` for `2,621` files (`--semantic=False`).
* **Batch Search Latency:** `< 2s` for `100` questions (`--hybrid=False`).
* **Batch Search:**
  - `02:09` minutes for `100` questions on docs
  - `01:28` minutes for `99` questions on code
* **Recall:**
  - **Docs (`100` questions):** `Recall@1`: **59.0%** | `Recall@3`: **76.0%** | `Recall@5`: **80.0%** | `Recall@10`: **85.0%**
  - **Code (`99` questions):** `Recall@1`: **35.4%** | `Recall@3`: **52.5%** | `Recall@5`: **61.6%** | `Recall@10`: **71.7%**

#### Bonus Features

* **Semantic Embeddings (`src/indexing/vector_index.py`):** Builds a dense vector index using `sentence-transformers/all-MiniLM-L6-v2` (384-dim bi-encoder) alongside the lexical index when `--semantic=True` is passed to `index`.
* **Hybrid Retrieval (`src/retrieval/hybrid.py`):** Combines BM25 lexical candidates with normalized `all-MiniLM-L6-v2` cosine similarities (`--hybrid=True`), plus optional query expansion (`QueryExpander`) and cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2` via `--rerank=True`, disabled by default).
* **Incremental Indexing (`src/indexing/indexer.py`, `src/indexing/traversal.py`):** Tracks file state and chunk configuration (`index_state.json`) to re-index only modified or deleted files instead of rebuilding the full corpus index.
* **Index & Query Caching (`src/retrieval/cache.py`):** Caches loaded BM25 indexes (`IndexCache` with pre-warmed `bm25_index.pkl`) and query results (`QueryCache`) to speed up cold starts and repeated lookups.
* **Local HTTP API (`src/api/server.py`, `serve` command):** Exposes retrieval and answer endpoints over a local FastAPI/Uvicorn HTTP server with a responsive Web UI (`src/api/static/index.html`).

### Optional & Engineering Features

* **Multilingual & Unicode Tokenization (`src/indexing/tokenizer.py`):** Applies `NFKD` diacritic folding and case-insensitive normalization alongside code-aware identifier splitting (`snake_case`, `camelCase`, acronyms).
* **Externalized Configuration (`config.json`, `src/config.py`):** Centralizes chunking, retrieval (`bm25_k1`, `bm25_b`, `default_top_k`), embedding, and model defaults with fallback validation.
* **Multi-Tier Gemini Fallback (`src/generation/registry.py`):** Cascades across `gemini-3.8-flash` $\rightarrow$ `gemini-3.6-flash` $\rightarrow$ `gemini-3.5-flash-lite` using `GEMINI_API_KEY`, falling back to offline `local` (`Qwen/Qwen3-0.6B`) when remote tiers are unavailable or when `--model=local` is specified; supports `--verbose` inspection.
* **Failure-Mode Auditing (`data/output/scripts/analyze_misses.py`):** Joins predicted spans with ground-truth spans by `question_id` at $k=5$ to surface intra-file ranking, filename-stem, and tokenizer/hybrid misses.

#### Bonus Retrieval & Runtime Performance (`moulinette-ubuntu`, `--k=10 --max_context_length=2000`, `--hybrid=True`)

* **Corpus Traversal & Chunking:** `< 2s` for `2,621` files.
* **Indexing with Semantic Embeddings:**
  - Tokenizing: `< 1m 05s` for `2,621` files and `16,817` chunks (`--semantic=True`).
  - Embedding: `17m 22s` for `526` batches (`batch_size=32`).
* **Batch Search Latency:** `< 2s` for `100` questions (`--hybrid=True` warm).
* **Batch Search (including model load):**
  - `02:14` minutes for `100` questions on docs
  - `01:19` minutes for `99` questions on code
* **Recall (Public Dataset):**
  - **Docs (`100` questions):** `Recall@1`: **63.0%** | `Recall@3`: **83.0%** | `Recall@5`: **89.0%** | `Recall@10`: **94.0%**
  - **Code (`99` questions):** `Recall@1`: **58.6%** | `Recall@3`: **81.8%** | `Recall@5`: **84.8%** | `Recall@10`: **91.9%**

#### Enhanced Mandatory Performance (`moulinette-ubuntu`, `--k=10 --max_context_length=2000`, `--hybrid=False`)

* **Corpus Traversal & Chunking:** `< 2s` for `2,621` files.
* **Indexing without Semantic Embeddings:**
* **Batch Search:**
  - `00:14` seconds for `100` questions on docs
  - `00:10` seconds for `99` questions on code

* **Recall (Private Dataset — Round 2 Evaluation):**
  - **Docs (`100` questions):** `Recall@1`: **60.0%** | `Recall@3`: **77.0%** | `Recall@5`: **83.0%** ($\ge 0.80$ PASS) | `Recall@10`: **89.0%**
  - **Code (`100` questions):** `Recall@1`: **51.0%** | `Recall@3`: **69.0%** | `Recall@5`: **75.0%** ($\ge 0.50$ PASS) | `Recall@10`: **77.0%**

* **Recall (Public Dataset — Round 2 Tuned):**
  - **Docs (`100` questions):** `Recall@1`: **68.0%** | `Recall@3`: **84.0%** | `Recall@5`: **85.0%** | `Recall@10`: **90.0%**
  - **Code (`99` questions):** `Recall@1`: **55.6%** | `Recall@3`: **69.7%** | `Recall@5`: **79.8%** | `Recall@10`: **84.8%**

#### Final Implementation

With the bonus, optional, and Round 2 optimizations integrated, the system is a hybrid, incremental, and multi-interface RAG engine:

* **Entry Points & Config:** `src/__main__.py`, `src/rag/__init__.py`, `src/main.py` (`Fire_CLI`), `src/config.py` (`ConfigManager` + `config.json`), and `src/models.py` (Pydantic v2 contracts).
* **Indexing (`src/indexing/`):** `traversal.py` (MD5 delta tracking), `chunking.py` (fence-safe Markdown/RST and Python `class`/`def` splitting), `tokenizer.py` (`NFKD` normalization, identifier splitting, `_light_stem`), `idf.py` (`BM25Index` with `path_token_cache`), `indexer.py` (orchestration + `bm25_index.pkl` pre-warming), and `vector_index.py` (`SemanticEmbedder` + `VectorIndex`).
* **Retrieval (`src/retrieval/`):** `search.py` (BM25 + coverage, path/stem/dir boosts, NL/code intent weighting), `hybrid.py` (rerank-first normalized blending and RRF), `reranker.py` (optional `CrossEncoderReranker`), `query_expansion.py` (`QueryExpander`), and `cache.py` (`IndexCache` + `QueryCache`).
* **Generation (`src/generation/`):** `prompts.py` (bounded context assembly with ghost-edit/binary guards), `registry.py` (`LLMRegistry` cascade), `generator.py` (`LocalGenerator` for `Qwen/Qwen3-0.6B` with `<think>` handling), and `gemini_generator.py` (`GeminiGenerator` via `google-genai`).
* **Batch, Evaluation & Web (`src/dataset_runner.py`, `src/evaluator.py`, `src/api/`):** Batch dataset runner (`run_search_dataset`, `run_answer_dataset`), local `Recall@k` evaluator (`evaluate_search_results`, `compute_span_iou`), and FastAPI/Uvicorn server (`src/api/server.py`) with interactive Web UI (`src/api/static/index.html`).

### Technical Stack

* **Environment & OS:**
  - Linux (tested on Debian and Ubuntu)
  - Python 3.13+
  - `uv` virtual environments, `make` (`lint`, `lint-strict`, `install`), and `moulinette-ubuntu` evaluation harness.
* **Models & Inference:**
  - Dense Bi-Encoder: `sentence-transformers/all-MiniLM-L6-v2` (384-dim cosine similarity).
  - Cross-Encoder Reranker (optional): `cross-encoder/ms-marco-MiniLM-L-6-v2`.
  - Remote LLM Cascade: `gemini-3.8-flash` $\rightarrow$ `gemini-3.6-flash` $\rightarrow$ `gemini-3.5-flash-lite` (via `GEMINI_API_KEY`).
  - Local Offline Fallback LLM: `Qwen/Qwen3-0.6B` via Hugging Face `transformers` pipelines.
* **HTTP API & Web UI:** `FastAPI` + `Uvicorn` local server (`127.0.0.1:8000`, interactive Web UI and `/docs`).
* **Key Python Libraries & Standard Modules by Purpose:**
  - **CLI, Schemas & Config:** `fire`, `pydantic`, `json`, `os`, `sys`, `copy`.
  - **Filesystem, Hashing & Caching:** `pathlib`, `hashlib`, `pickle`, `numpy`.
  - **Text, Regex & Unicode:** `re`, `regex`, `unicodedata`, `math`.
  - **ML, Embeddings & Progress:** `torch`, `transformers`, `tqdm`, `google-genai`.

---

## Instructions

* **Configure Cache Paths (42 School / Quota-Limited Machines):**
  - Redirect Hugging Face (`HF_HOME`) and `uv` (`UV_CACHE_DIR`) caches to a large local partition (e.g., `/goinfre` or `/sgoinfre`) before installing PyTorch, Sentence-Transformers, and Qwen weights.
  - Add to `~/.zshrc` or `~/.bashrc`:
    ```bash
    export HF_HOME="/path/to/large/partition/hf_cache"
    export UV_CACHE_DIR="/path/to/large/partition/uv_cache"
    ```
  - Reload shell configuration:
    ```bash
    source ~/.zshrc  # or source ~/.bashrc
    ```

* **Install Dependencies & Environment:**
  - Clone the repository and run the Makefile setup target (creates the `uv` virtual environment and installs dependencies):
    ```bash
    make install
    ```

* **Configure Optional Remote Gemini Fallback:**
  - Export `GEMINI_API_KEY` to enable the remote Gemini tier cascade (`gemini-3.8-flash` $\rightarrow$ `gemini-3.6-flash` $\rightarrow$ `gemini-3.5-flash-lite`) or provide it in `.env` at the project root; if unset or offline, the system automatically falls back to local `Qwen/Qwen3-0.6B`:
    ```bash
    export GEMINI_API_KEY="your_api_key_here"
    ```

### Viewing `.npy` files

`.npy` files, such as `data/processed/vector_embeddings.npy`, are NumPy binary files storing the semantic embeddings (dense vector rows) used for cosine similarity search, where:

- **Shape**: one row per chunk ID.
- **Type**: `float32`.
- **Values**: L2-normalized vectors, 384 numbers per row for `all-MiniLM-L6-v2`.
- **Related file**: `data/processed/vector_metadata.json` maps row positions to `chunk_id` values.

VS Code does not display binary `.npy` files directly. Inspect it using Python in the terminal after activating `.venv`:

```bash
source .venv/bin/activate

python - <<'PY'
import numpy as np

path = "data/processed/vector_embeddings.npy"
vectors = np.load(path)

print("Shape:", vectors.shape)
print("Data type:", vectors.dtype)
print("First embedding:", vectors[0] if len(vectors) else "empty")
PY
```

---

## Execution & Expected Output

### 1. Index the Corpus

*Options:* `--max_chunk_size: int`, `--corpus_path: str`, `--index_dir: str`, `--semantic: bool`

```bash
uv run python -m src index --semantic=True
```

* **Expected Terminal Output:**
  ```text
  Traversing: 100%|██████████████████████████████████| 2621/2621 [00:00<00:00, 6305.71file/s]
  Chunking: 100%|████████████████████████████████████| 2621/2621 [00:00<00:00, 2639.57file/s]
  Tokenizing: 100%|████████████████████████████████| 16817/16817 [01:09<00:00, 243.71chunk/s]
  Loading weights: 100%|█████████████████████████████████| 103/103 [00:00<00:00, 4822.06it/s]
  Embedding: 100%|██████████████████████████████████████| 526/526 [17:22<00:00,  1.98s/batch]
  Ingestion complete! Indexed 16817 chunks under data/processed
  ```
  *(Subsequent runs without corpus changes exit immediately with `No files modified. Index is up to date.`)*

### 2. CLI Single-Query Search & Answer Generation

*Search Options:* `--query: str`, `--k: int`, `--index_dir: str`, `--hybrid: bool`, `--expand: bool`, `--rerank: bool`

```bash
uv run python -m src search \
  --query="How do you configure data parallel deployment in vLLM?" \
  --k=5
```

* **Expected Output:** Ranked formatted list of top-$k$ source spans (`file_path`, character offsets `first_character_index`–`last_character_index`, and relevance score).

*Answer Options:* `--query: Any`, `--k: int`, `--corpus_path: str`, `--index_dir: str`, `--hybrid: bool`, `--expand: bool`, `--rerank: bool`, `--model: str`, `--verbose: bool`

```bash
uv run python -m src answer \
  --query="How do you configure data parallel deployment in vLLM?" \
  --hybrid=True \
  --model=gemini-3.8-flash \
  --verbose=True
```

* **Expected Output:**
  ```text
  [Model Tier] gemini-3.8-flash (succeeded)
  [Retrieved Sources]
    1. data/raw/vllm-0.10.1/docs/serving/data_parallel_deployment.md (2491-3465)
    2. data/raw/vllm-0.10.1/docs/serving/data_parallel_deployment.md (0-1705)
  [Answer]
  To configure data parallel deployment in vLLM, launch `vllm serve` with `--data-parallel-size <N>`...
  ```
  *(Pass `--model=local` to bypass remote tiers and run offline on `Qwen/Qwen3-0.6B`. Passing `--k 0` or negative `k` prints a warning to `stderr` and aborts immediately without loading indexes or weights.)*

### 3. Batch Dataset Execution & Evaluation

*Batch Search Options:* `--dataset_path: str`, `--k: int`, `--save_directory: str`, `--index_dir: str`, `--hybrid: bool`, `--expand: bool`, `--rerank: bool`
*Batch Answer Options:* `--student_search_results_path: str`, `--save_directory: str`, `--corpus_path: str`, `--index_dir: str`, `--model: str`

```bash
uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k=10 \
  --save_directory=data/output/search_results/UnansweredQuestions \
  --hybrid=True

uv run python -m src answer_dataset \
  --student_search_results_path=data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory=data/output/search_results/UnansweredQuestions \
  --model=gemini-3.8-flash
```

* **Built-in Retrieval Evaluation (`src/evaluator.py`, `evaluate` command):**

  *Evaluate Options:* `--student_search_results_path: str`, `--dataset_path: str`, `--k: int | None = None`, `--iou_threshold: float = 0.05`

  ```bash
  uv run python -m src evaluate \
    --student_search_results_path=data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --dataset_path=data/datasets/AnsweredQuestions/dataset_docs_public.json

  uv run python -m src evaluate \
    --student_search_results_path=data/output/search_results/UnansweredQuestions/dataset_code_public.json \
    --dataset_path=data/datasets/AnsweredQuestions/dataset_code_public.json
  ```

* **Sample Output (`evaluate`):**

  *For documents (`100` questions):*
  ```text
  Evaluating Recall@k: 100%|███████████████| 100/100 [00:00<00:00, 142421.19it/s]
  Evaluation Results
  ========================================
  Recall@1: 0.690  Recall@3: 0.840  Recall@5: 0.850  Recall@10: 0.910
  ```

  *For code (`99` questions):*
  ```text
  Evaluating Recall@k: 100%|██████████████████| 99/99 [00:00<00:00, 59591.86it/s]
  Evaluation Results
  ========================================
  Recall@1: 0.556  Recall@3: 0.727  Recall@5: 0.818  Recall@10: 0.869
  ```

* **What the Scores Mean:**
  * Each metric **`Recall@k`** is the mean across all ground-truth questions of the fraction of a question's reference `sources` matched within the top-$k$ `retrieved_sources`.
  * A ground-truth source counts as **matched** when at least one retrieved chunk in the top-$k$ has the **exact same `file_path`** and a character-span Intersection over Union (**IoU**) $\ge 0.05$ (configurable via `--iou_threshold`).
  * For example, `Recall@5: 0.850` on docs means **85.0%** of ground-truth source spans were retrieved in the top 5 results (exceeding the mandatory `0.80` docs threshold), and `Recall@5: 0.818` on code means **81.8%** were retrieved in the top 5 (exceeding the mandatory `0.50` code threshold).
  * `Recall@1` reflects top-1 precision (how often the very first result hits the right span), while `Recall@3`, `Recall@5`, and `Recall@10` show how retrieval improves as more candidates are passed to context assembly.

  * **IoU Threshold vs. Recall@k Performance**

        Typical production span-matching thresholds are:

            * 0.05 is unusually lenient and mainly useful for exploratory debugging.
            * 0.30–0.50 is a reasonable starting range.
            * 0.50 is often the conventional default.
            * 0.80 is suitable when spans must align closely.
            * 1.00 requires identical start/end offsets and is often too strict for independently chunked systems.

    **Test results on dataset_docs_public with different iou_thresholds**
    - Test results on dataset_docs_public with iou_threshold >= 0.05:
    *Recall@1: 0.690  Recall@3: 0.840  Recall@5: 0.850  Recall@10: 0.910*

    - Test results on dataset_docs_public with iou_threshold >= 0.50:
    *Recall@1: 0.520  Recall@3: 0.640  Recall@5: 0.680  Recall@10: 0.700*

    - Test results on dataset_docs_public with iou_threshold >= 0.80:
    *Recall@1: 0.410  Recall@3: 0.510  Recall@5: 0.530  Recall@10: 0.540*

    **Test results on dataset_codes_public with different iou_thresholds**
    - Test results on dataset_code_public with iou_threshold >= 0.05:
    *Recall@1: 0.556  Recall@3: 0.727  Recall@5: 0.818  Recall@10: 0.869*

    - Test results on dataset_code_public with iou_threshold >= 0.50:
    *Recall@1: 0.212  Recall@3: 0.263  Recall@5: 0.273  Recall@10: 0.293*

    - Test results on dataset_code_public with iou_threshold >= 0.80:
    *Recall@1: 0.010  Recall@3: 0.020  Recall@5: 0.020  Recall@10: 0.030*

---

* **42 Retrieval Evaluation (`moulinette-ubuntu`):**
  ```bash
  uv run python -m src index

  uv run python -m src search_dataset \
    --dataset_path=data/datasets/UnansweredQuestions/dataset_docs_public.json \
    --k=10 \
    --save_directory=data/output/search_results/UnansweredQuestions

  uv run python -m src search_dataset \
    --dataset_path=data/datasets/UnansweredQuestions/dataset_code_public.json \
    --k=10 \
    --save_directory=data/output/search_results/UnansweredQuestions

  ./moulinette-ubuntu evaluate_student_search_results \
    data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    data/datasets/AnsweredQuestions/dataset_docs_public.json \
    --k=10 --max_context_length=2000

  ./moulinette-ubuntu evaluate_student_search_results \
    data/output/search_results/UnansweredQuestions/dataset_code_public.json \
    data/datasets/AnsweredQuestions/dataset_code_public.json \
    --k=10 --max_context_length=2000
  ```
* **Expected Output:** Schema validation (`Student data is valid: True`) and `Recall@1`, `Recall@3`, `Recall@5`, and `Recall@10` metrics.

*For documents:*

Student data is valid: True
Total number of questions: 100
Total number of questions with sources: 100
Total number of questions with student sources: 100

🎯 Evaluation Results
========================================
📊 Questions evaluated: 100
📈 Recall@1: 0.630 (63.0%)
📈 Recall@3: 0.830 (83.0%)
📈 Recall@5: 0.890 (89.0%)
📈 Recall@10: 0.940 (94.0%)
{'recall@1': 0.63, 'recall@3': 0.83, 'recall@5': 0.89, 'recall@10': 0.94}


*For code:*
Student data is valid: True
Total number of questions: 99
Total number of questions with sources: 99
Total number of questions with student sources: 99

🎯 Evaluation Results
========================================
📊 Questions evaluated: 99
📈 Recall@1: 0.586 (58.6%)
📈 Recall@3: 0.818 (81.8%)
📈 Recall@5: 0.848 (84.8%)
📈 Recall@10: 0.919 (91.9%)
{'recall@1': 0.5858585858585859, 'recall@3': 0.8181818181818182, 'recall@5': 0.8484848484848485, 'recall@10': 0.9191919191919192}


### 4. Local HTTP API & Web UI

```bash
uv run python -m src serve --host=127.0.0.1 --port=8000
```

* **Expected Terminal Output:**
  ```text
  INFO:     Started server process
  INFO:     Waiting for application startup.
  INFO:     Application startup complete.
  INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
  ```
* Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in a browser for the interactive Web UI, or [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for Swagger API docs.

---

## Resources

### Retrieval-Augmented Generation & Ranking Algorithms

* [Retrieval-Augmented Generation (Wikipedia)](https://en.wikipedia.org/wiki/Retrieval-augmented_generation) — Core concepts and architecture overview.
* [RAG Explained Simply (YouTube)](https://www.youtube.com/watch?v=T-D1OfcDW1M) — Introductory walkthrough of the retrieval-to-generation pipeline.
* [TF-IDF and BM25 for RAG: A Complete Guide](https://www.ai-bites.net/tf-idf-and-bm25-for-rag-a-complete-guide/) — Practical breakdown of lexical scoring formulas.
* [Okapi BM25 (Wikipedia)](https://en.wikipedia.org/wiki/Okapi_BM25) — Mathematical formulation, term saturation, and length normalization variants.
* [Reciprocal Rank Fusion Explained (YouTube)](https://www.youtube.com/watch?v=2uBcjEecr38) — Rank-based score normalization ($\sum \frac{1}{k + \text{rank}(d)}$).
* [Reciprocal Rank Fusion (Elastic Docs)](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion) — Reference implementation details for hybrid result fusion.

### Vector Math, Embeddings & Local LLM Inference

* [Dot Product Calculation](https://www.geeksforgeeks.org/maths/dot-product/) — Vector dot product ($\mathbf{a} \cdot \mathbf{b} = \sum a_i b_i$) and angular relationship ($\Vert{}\mathbf{a}\Vert{}\Vert{}\mathbf{b}\Vert{}\cos\theta$).
* [Cosine Similarity in Python](https://www.geeksforgeeks.org/python/how-to-calculate-cosine-similarity-in-python/) — Computing normalized vector similarity for dense retrieval.
* [Python NumPy Guide](https://www.geeksforgeeks.org/numpy/python-numpy/) — Vectorized float32 array operations, matrix dot products, and `.npy` persistence for dense embeddings.
* [Getting Started with PyTorch](https://www.geeksforgeeks.org/deep-learning/getting-started-with-pytorch/) — Tensor operations, `torch.no_grad()` inference, and L2 normalization on CPU/GPU.
* [What is Text Embedding?](https://www.geeksforgeeks.org/nlp/what-is-text-embedding/) — Conceptual overview of dense semantic vector representations for text.
* [Sentence Transformer Guide](https://www.geeksforgeeks.org/nlp/sentence-transformer/) — Bi-encoder architectures and mean-pooled sentence embeddings (`all-MiniLM-L6-v2`).
* [AutoModel and Auto Classes in Hugging Face](https://www.geeksforgeeks.org/artificial-intelligence/automodel-and-auto-classes-in-hugging-face/) — Loading tokenizers and models dynamically via `AutoTokenizer`, `AutoModel`, and `AutoModelForSequenceClassification`.
* [Hugging Face Transformers Pipelines Docs](https://huggingface.co/docs/transformers/main_classes/pipelines) — Official API reference for local inference pipelines.
* [Transformers Pipeline Guide (GeeksforGeeks)](https://www.geeksforgeeks.org/deep-learning/transformers-pipeline/) — Practical usage patterns for local model execution.

### Evaluation Metrics

* [Precision and Recall in Machine Learning](https://www.geeksforgeeks.org/machine-learning/precision-and-recall-in-machine-learning/) — Foundations of retrieval evaluation metrics.
* [Recall@K Notes](https://denim-bosworth-b13.notion.site/28_Recall-K-3d3e6e3c12ea80f18471e6a9fbd438ad) — Top-$k$ span-retrieval evaluation reference.

### Parsing, Text Processing & Python Standard Library

* [Abstract Syntax Tree vs. Parse Tree](https://www.geeksforgeeks.org/compiler-design/abstract-syntax-tree-vs-parse-tree/) — Structural code representation concepts for syntax-aware chunking.
* [Abstract Syntax Tree (AST) Overview](https://www.geeksforgeeks.org/java/abstract-syntax-tree-ast-in-java/) — Tree-based source structure fundamentals.
* [Python `re` Module Reference](https://www.w3schools.com/python/ref_module_re.asp) & [`re.finditer` Guide](https://www.geeksforgeeks.org/python/re-finditer-in-python/) — Regex splitting and offset-preserving match iteration.
* [Working with Unicode in Python](https://www.geeksforgeeks.org/python/working-with-unicode-in-python/) — Normalization and character encoding handling for multilingual tokenization.
* [Python `pathlib` Reference](https://www.w3schools.com/python/ref_module_pathlib.asp) & [`pathlib` Guide](https://www.geeksforgeeks.org/python/pathlib-module-in-python/) — Cross-platform filesystem traversal and path manipulation.
* [Python `hashlib` Reference](https://www.w3schools.com/python/ref_module_hashlib.asp) & [MD5 Hashing in Python](https://www.geeksforgeeks.org/python/md5-hash-python/) — Content fingerprinting for incremental indexing and cache keys.
* [Shallow Copy vs. Deep Copy in Python](https://www.geeksforgeeks.org/python/copy-python-deep-copy-shallow-copy/) — Safe state isolation for cached index structures.
* [Python `os.stat()` Method](https://www.geeksforgeeks.org/python/python-os-stat-method/) — Reading file size and nanosecond modification timestamps (`st_mtime_ns`) for index cache invalidation.
* [Python `pickle` Object Serialization](https://www.geeksforgeeks.org/python/pickle-python-object-serialization/) & [Understanding Python Pickling](https://www.geeksforgeeks.org/python/understanding-python-pickling-example/) — Binary serialization of `BM25Index` for fast cold-start disk caching.

### CLI & Developer Tooling

* [Python Fire Module](https://www.geeksforgeeks.org/python/python-fire-module/) — Automatic CLI generation from Python classes and functions.
* [Progress Bars in Python (`tqdm`)](https://www.geeksforgeeks.org/python/progress-bars-in-python/) — Terminal progress reporting for indexing and batch evaluation.

### Web API & HTTP Server

* [What is a RESTful API?](https://www.geeksforgeeks.org/node-js/what-is-restful-api/) — Core HTTP/REST principles behind the `/health`, `/models`, `/search`, and `/answer` endpoints.
* [Introduction to FastAPI](https://www.geeksforgeeks.org/python/introduction-to-fastapi/) & [Building RESTful APIs with FastAPI](https://www.geeksforgeeks.org/python/building-restful-apis-with-fastapi/) — Request/response schema validation with Pydantic and typed route handlers.
* [FastAPI with Uvicorn](https://www.geeksforgeeks.org/python/fastapi-uvicorn/) — Serving the local FastAPI application and static Web UI via ASGI.

### AI Usage

* **Retrieval Tuning & Failure Analysis:** Used AI as a co-pilot to diagnose top-$k$ miss patterns across public and private datasets, formulate ranking and tokenization hypotheses (IDF filename-stem/directory precision, unique query-term coverage, `tests/`/`.buildkite/`/`examples/` downweighting, NL vs. code intent detection, pool-level cosine normalization, consonant collapsing, plural-before-suffix stemming, and hyphen-number token joining), and validate trade-offs against `moulinette-ubuntu` benchmarks.
* **Architecture, Fallback & Interface Design (`src/generation/`, `src/api/server.py`, `src/main.py`):** Used AI to structure the multi-tier Gemini fallback chain (`gemini-3.8-flash` $\rightarrow$ `gemini-3.6-flash` $\rightarrow$ `gemini-3.5-flash-lite`) with offline `Qwen/Qwen3-0.6B` fallback, `<think>` token-budget diagnostics, `--verbose` diagnostics, and FastAPI/Web UI workflows.
* **Documentation & README Drafting (`README_final.md`):** Used AI to organize, edit, and verify project overview, feature breakdowns, installation/execution instructions, implementation notes, and reference sections against the codebase and verified evaluation runs.

---

## Implementation

### System Architecture

* **CLI Entrypoint & Schemas (`src/__main__.py`, `src/main.py`, `src/models.py`, `src/dataset_runner.py`):** Exposes `index`, `search`, `search_dataset`, `answer`, `answer_dataset`, and `serve` via Python Fire; lazy-imports `torch`/`transformers` only when needed; enforces strict Pydantic/JSON data contracts (`StudentSearchResults`, `StudentSearchResultsAndAnswer`) and aborts early on `k <= 0`.
* **Indexing Pipeline (`src/indexing/`):** Orchestrates directory scanning (`traversal.py`), syntax-aware chunking (`chunking.py`), code/Unicode tokenization (`tokenizer.py`), BM25/IDF index construction (`idf.py`, `indexer.py`), pre-warmed pickle caching, and optional `all-MiniLM-L6-v2` dense embeddings (`vector_index.py`).
* **Retrieval & Caching (`src/retrieval/`):** Executes BM25 scoring (`search.py`) with per-instance `path_token_cache`, rerank-first hybrid blending (`hybrid.py`), optional query expansion (`query_expansion.py`) and cross-encoder reranking (`reranker.py`), and two-tier index/query caching (`cache.py`).
* **Generation & Fallback (`src/generation/`):** Builds character-bounded context windows (`prompts.py`) and routes prompts across a multi-tier Gemini cascade (`gemini-3.8-flash` $\rightarrow$ `gemini-3.6-flash` $\rightarrow$ `gemini-3.5-flash-lite`) with offline fallback to local `Qwen/Qwen3-0.6B` (`generator.py`, `gemini_generator.py`, `registry.py`).
* **HTTP API & Web UI (`src/api/server.py`, `src/api/static/index.html`):** Serves search and grounded answer endpoints over FastAPI/Uvicorn with an interactive single-page Web UI.

### Traversal Strategy

* **Extension Filtering & State Tracking (`src/indexing/traversal.py`, `src/indexing/indexer.py`):** Scans allowed code, documentation, and config extensions while persisting MD5 file hashes and chunk configuration signatures (`max_chunk_size:overlap`) in `index_state.json`.
* **Incremental Delta Updates:** Computes changed and deleted files against `index_state.json` to re-index or purge only modified/removed files rather than rebuilding the full index from scratch (`< 2s` traversal/chunking across `2,621` files).

### Chunking Strategy

* **Syntax-Aware Splitting (`src/indexing/chunking.py`):**
  - **Markdown & RST (`.md`, `.rst`):** Splits along fence-safe `#`/`##`/`###` heading boundaries, merges tiny leading heading-only sections (`< 200` chars) into the following chunk so headings are never orphaned, and applies paragraph/line fallbacks inside oversized sections (`max_size=2000`, `overlap=200`).
  - **Python (`.py`):** Splits along top-level `class`, `def`, and `async def` boundaries while preserving `max_size` and `overlap` constraints.
  - **Fallback (`.txt`, `.c`, `.cc`, `.cu`, `.h`, config/scripts):** Splits on line boundaries with `max_size` and `overlap` enforcement.
* **Context Header Enrichment (`src/indexing/indexer.py`):** Prepends `File:` path metadata, doubled `Section:` heading breadcrumbs for `.md`/`.rst` (BM25F-style field weighting), and enclosing `Symbol:` signatures for `.py` chunks.

### Retrieval Method

* **Tokenization & Normalization (`src/indexing/tokenizer.py`):** Applies `NFKD` diacritic folding and case-folding, filters a module-level `frozenset` of English stopwords, preserves verbatim `snake_case`/`camelCase` identifiers alongside split sub-tokens and acronym splits, collapses doubled trailing consonants after `-ing`/`-ed` stripping (`embedding` $\rightarrow$ `embed`), applies plural `-s` stripping before `-ing`/`-ed` stripping (`embeddings` $\rightarrow$ `embed`), and joins hyphenated letter-number tokens (`GPT-2` $\rightarrow$ `gpt2`).
* **BM25 Lexical Scoring & Intent Weighting (`src/retrieval/search.py`):** Computes saturated TF/IDF scores (`k1=1.5`, `b=0.65`), applies a unique query-term coverage multiplier (`1.0 + 0.30 * coverage`), boosts matching filename-stem and directory-path tokens (memoized per `BM25Index` instance via `index.path_token_cache`), downweights `/tests/` by `0.65x` unless `"test"`/`"tests"` is queried, and detects natural-language docs queries via `_has_code_identifier()` (ignoring proper nouns like `vLLM`, `HuggingFace`, `Qwen2.5-Omni`) to boost `docs/`/`.md` and attenuate `.buildkite/` and `examples/`.
* **Rerank-First Hybrid Search (`src/retrieval/hybrid.py`):** Fetches a `pool_k = max(k * 5, 50)` BM25 candidate pool, min-max normalizes both BM25 scores and `all-MiniLM-L6-v2` cosine similarities across the pool, and blends them (`0.75 * norm_bm25 + 0.25 * norm_cos`); keeps `ms-marco-MiniLM-L-6-v2` cross-encoder reranking optional (`--rerank=False` by default).

### Performance Analysis

* **Throughput & Cold-Start Latency:**
  - Traverses/chunks `2,621` files in `< 2s`; builds BM25 index in `< 1m 09s` (and pre-warms `bm25_index.pkl` + compact `bm25_index.json` during `index`).
  - Lazy-importing `torch`/`transformers` and caching `index.path_token_cache` across dataset queries keeps `100`-question BM25 batch searches under `2s` (well within the 90s/200-question budget).
* **Public Dataset Recall (`moulinette-ubuntu`, `--k=10 --max_context_length=2000`):**
  - **Hybrid (`--hybrid=True`, Round 1):**
    - **Docs (`100` questions):** `Recall@1`: **63.0%** | `Recall@3`: **83.0%** | `Recall@5`: **89.0%** | `Recall@10`: **94.0%**
    - **Code (`99` questions):** `Recall@1`: **58.6%** | `Recall@3`: **81.8%** | `Recall@5`: **84.8%** | `Recall@10`: **91.9%**
  - **Lexical BM25 (Round 2 tuned):**
    - **Docs (`100` questions):** `Recall@1`: **68.0%** | `Recall@3`: **84.0%** | `Recall@5`: **85.0%** | `Recall@10`: **90.0%**
    - **Code (`99` questions):** `Recall@1`: **55.6%** | `Recall@3`: **69.7%** | `Recall@5`: **79.8%** | `Recall@10`: **84.8%**
* **Private Dataset Recall (Round 2 evaluation):**
  - **Docs (`100` questions):** `Recall@1`: **61.0%** | `Recall@3`: **77.0%** | `Recall@5`: **84.0%** ($\ge 0.80$ PASS) | `Recall@10`: **89.0%**
  - **Code (`100` questions):** `Recall@1`: **51.0%** | `Recall@3`: **69.0%** | `Recall@5`: **75.0%** ($\ge 0.50$ PASS) | `Recall@10`: **78.0%**

### Answer Generation Methods

* **Context Assembly (`src/generation/prompts.py`):** Packs top retrieved spans up to `max_context_chars` (`4000` in `config.json`), skipping missing, binary, or out-of-range ("ghost-edit") files cleanly.
* **Multi-Tier Cascade & Local Fallback (`src/generation/generator.py`, `src/generation/registry.py`):** Cascades across `gemini-3.8-flash` $\rightarrow$ `gemini-3.6-flash` $\rightarrow$ `gemini-3.5-flash-lite` when `GEMINI_API_KEY` is configured, automatically falling back to offline `Qwen/Qwen3-0.6B` on API failure or `--model=local`. Uses `max_new_tokens=1024`, strips `<think>...</think>` blocks when `verbose=False`, and emits a clear warning/message if generation hits `max_new_tokens` before closing `</think>` rather than leaking raw reasoning.

### Web UI Features, Responsiveness & UX Enhancements

* **Interactive Query & Inspection Interface (`src/api/server.py`, `src/api/static/index.html`):** Provides browser-accessible search and grounded QA alongside OpenAPI/Swagger endpoints ([http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)).
* **Responsive Feedback & Guards:** Displays active generation model tier, synthesized answer text, ranked source spans (`file_path` and character ranges), and local query history, while validating `k >= 1` on both the client and Pydantic/FastAPI server.

### Design Decisions

* **Rerank-First Hybrid Blending Over Parallel RRF:** Retained normalized score blending (`0.75` lexical / `0.25` semantic) over top-50 BM25 candidates after testing showed RRF underperformed on this corpus.
* **Cross-Encoder Disabled by Default:** Kept `--rerank=False` by default after benchmarking `ms-marco-MiniLM-L-6-v2` showed a `12.2%` drop in Code `Recall@1` (`55.6%` $\rightarrow$ `43.4%`) and ~5 minutes of CPU runtime per dataset.
* **Length Normalization (`bm25_b = 0.65`):** Raised `b` from `0.45` to `0.65` in Round 2 so short, targeted CLI/hardware doc pages (`docs/cli/serve.md`, `tpu.md`) compete effectively against 2,000-character `.py` and `README.md` chunks.
* **Lazy Imports & Pre-Warmed Pickle Cache:** Deferred `torch`/`transformers` imports and wrote `bm25_index.pkl` + compact `bm25_index.json` during `index` to eliminate cold-start stalls during `search` and `search_dataset`.
* **Early Abort on `k <= 0`:** `_validate_k` (CLI), `run_search_dataset` (batch), and `RAGService._run_retrieval` / Pydantic `ge=1` (API/Web UI) warn and abort immediately when `k <= 0` without launching retrieval or loading model weights.

### Challenges Faced

* **Semantic Score Compression:** Raw `all-MiniLM-L6-v2` cosine similarities clustered tightly across top candidates (~15x narrower spread than min-max normalized BM25), reducing vector influence until pool-level min-max normalization was added.
* **Stemming & Hyphenation Mismatches:** Suffix stripping without consonant collapsing turned `"embedding"` into `"embedd"` (missing `LLM.embed()`), single-pass stemming left `"embeddings"` unequal to `"embed"`, and hyphen splitting separated `"GPT-2"` from `"gpt2"` (`GPT2LMHeadModel`) until plural-before-suffix and joined tokens were added.
* **False Code-Identifier Detection & Directory-Path Misses:** Proper nouns like `"vLLM"`, `"HuggingFace"`, and `"Qwen2.5-Omni"` initially triggered `_has_code_identifier()`, disabling docs boosting on natural-language questions. Meanwhile, ultra-short docs (`docs/cli/bench/latency.md`, `tpu.md`) relied on directory-path tokens and `.rst` heading merging to surface in top-5.
* **Cold-Start & Per-Query Caching Bottlenecks:** Importing `torch`/`transformers` unconditionally, indenting `bm25_index.json` with `indent=4`, and creating `path_token_cache` inside `search_bm25` instead of on `BM25Index` slowed batch runs until fixed in Round 2.
* **Qwen3 `<think>` Budget Exhaustion:** `max_new_tokens=256` caused Qwen3-0.6B to exhaust its token budget inside `<think>`, leaving `</think>` unclosed and leaking raw reasoning; raising `max_new_tokens` to `1024`, `max_context_chars` to `4000`, and guarding unclosed `<think>` resolved this.
* **`k=0` Fallback Loading Weights:** `_validate_positive_int` previously fell back to `default_top_k=5` when `--k 0` was passed to `answer`, triggering retrieval and LLM weight loading; replaced with `_validate_k` to warn and abort immediately.

### Example Usage

```bash
# 1. Index corpus with semantic embeddings
uv run python -m src index --semantic=True

# 2. Single-query hybrid search & verbose answer generation
uv run python -m src search \
  --query="How do you configure data parallel deployment in vLLM?" \
  --k=5 \
  --hybrid=True

uv run python -m src answer \
  --query="How do you configure data parallel deployment in vLLM?" \
  --hybrid=True \
  --model=gemini-3.8-flash \
  --verbose=True

# 3. Local & official batch evaluation
uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k=10 \
  --save_directory=data/output/search_results/UnansweredQuestions \
  --hybrid=True

uv run python -m src evaluate \
  --student_search_results_path=data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path=data/datasets/AnsweredQuestions/dataset_docs_public.json

./moulinette-ubuntu evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k=10 --max_context_length=2000

# 4. Launch local HTTP server & Web UI
uv run python -m src serve --host=127.0.0.1 --port=8000
```

### What Could Be Improved

* **AST-Based Python Chunking (Abstract Syntax Tree):** Replace regex `class`/`def` splitting with Python `ast` parsing so nested methods, decorators, and docstrings stay cleanly grouped.
* **True Multi-Language Search & Retrieval:** Current stopwords and `_light_stem` rules are tuned for English alongside `NFKD` diacritic folding; supporting other languages would require language-specific stopword lists and stemmers/lemmatizers.
* **Automated Test Suite (`pytest`):** Add unit and regression tests for tokenizer edge cases, `k <= 0` guards, cache invalidation, and recall thresholds.
