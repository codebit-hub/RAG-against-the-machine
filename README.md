*This project has been created as part of the 42 curriculum by dporhomo.*

# RAG-against-the-machine

## Description

Local Retrieval-Augmented Generation (RAG) system over a software repository and documentation corpus, combining lexical retrieval, context assembly, local LLM answer generation, and `Recall@k` evaluation.

### Objective

* Ingest and chunk repository source code and documentation files into a persistent search index.
* Retrieve top-$k$ relevant context spans for single queries and batch datasets.
* Ground answers in retrieved spans using a local LLM while handling edge cases and invalid inputs without unhandled tracebacks.
* Evaluate retrieval quality against ground-truth spans using `Recall@k`.

### Overview

At first, the objective was to build end-to-end local search and answer-generation pipeline built around a configurable CLI (src/main.py) and JSON schema contracts (src/models.py). The program had to feature separate corpus indexing, lexical search, batch dataset execution, context window construction, and local LLM generation as modular components.

#### Mandatory Features

* **Corpus Ingestion & Indexing:** Traverses allowed file extensions, chunks text with syntax-aware splitting (`src/indexing/chunking.py`) and tokenization (`src/indexing/tokenizer.py`), builds a BM25/IDF index (`src/indexing/idf.py`, `src/indexing/indexer.py`), and persists index state (`config.json` defaults).
* **Single-Query & Batch Retrieval:** Supports single-query search (`search`) and batch dataset retrieval (`search_dataset`, `src/dataset_runner.py`), outputting `StudentSearchResults` JSON payloads.
* **Grounded Answer Generation:** Builds character-bounded context strings (`src/generation/prompts.py`) from retrieved spans and generates answers via a local LLM (`src/generation/generator.py`) for single queries (`answer`) and batch datasets (`answer_dataset`, outputting `StudentSearchResultsAndAnswer`).
* **Resilient CLI & Error Handling:** Exposes `index`, `search`, `search_dataset`, `answer`, and `answer_dataset` via Python Fire with input validation, path sanitization, and graceful error reporting without Python tracebacks.
* **Retrieval Evaluation (`Recall@k`):** Compatible with `moulinette-ubuntu` span-overlap evaluation across documentation and code datasets.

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
* **Index & Query Caching (`src/retrieval/cache.py`):** Caches loaded BM25 indexes (`IndexCache`) and query results (`QueryCache`) to speed up startup and repeated lookups.
* **Local HTTP API (`src/api/server.py`, `serve` command):** Exposes retrieval and answer endpoints over a local HTTP server so external clients and UIs can drive the pipeline beyond the CLI.

### Optional & Engineering Features

* **Multilingual & Unicode Tokenization (`src/indexing/tokenizer.py`):** Applies `NFKD` diacritic folding and case-insensitive normalization alongside code-aware identifier splitting (`snake_case`, `camelCase`, acronyms).
* **Externalized Configuration (`config.json`, `src/config.py`):** Centralizes chunking, retrieval (`bm25_k1`, `bm25_b`, `default_top_k`), embedding, and model defaults with fallback validation.
* **Multi-Tier Gemini Fallback (`src/generation/registry.py`):** Cascades across `gemini-3.8-flash` $\rightarrow$ `gemini-3.6-flash` $\rightarrow$ `gemini-3.5-flash-lite` using `GEMINI_API_KEY`, falling back to offline `local` (`Qwen/Qwen3-0.6B`) when remote tiers are unavailable or when `--model=local` is specified; supports `--verbose` inspection.
* **Failure-Mode Auditing (`data/output/scripts/analyze_misses.py`):** Joins predicted spans with ground-truth spans by `question_id` at $k=5$ to surface intra-file ranking, filename-stem, and tokenizer/hybrid misses.

#### Bonus Retrieval & Runtime Performance (`moulinette-ubuntu`, `--k=10 --max_context_length=2000`, `--hybrid=True`)

* **Corpus Traversal & Chunking:** `< 2s` for `2,621` files.
* **Indexing with Semantic Embeddings:**
- Tokenizing: `< 1m 05s` for `2,621` files and `16817` tokens (`--semantic=True`).
- Embedding: `17m 22s` for `526` tensors
* **Batch Search Latency:** `< 2s` for `100` questions (`--hybrid=True`).

* **Batch Search:**
- `02:14` minutes for `100` questions on docs
- `01:19` minutes for `99` questions on code

* **Recall:**
* **Docs (`100` questions):** `Recall@1`: **63.0%** | `Recall@3`: **83.0%** | `Recall@5`: **89.0%** | `Recall@10`: **94.0%**
* **Code (`99` questions):** `Recall@1`: **58.6%** | `Recall@3`: **81.8%** | `Recall@5`: **84.8%** | `Recall@10`: **91.9%**


#### Final Implementation
With the bonus and optional features integrated, the system has evolved into a hybrid, incremental, and multi-interface RAG engine that pairs BM25 lexical precision with all-MiniLM-L6-v2 dense embeddings (--hybrid=True), stateful delta indexing (index_state.json), and index/query caching for sub-two-second batch retrieval. Beyond the CLI, it now exposes a local FastAPI HTTP server (src/api/server.py), supports multilingual Unicode tokenization, externalizes runtime parameters via config.json, and routes answer generation through a resilient multi-tier Gemini fallback chain (gemini-3.8-flash $\rightarrow$ gemini-3.6-flash $\rightarrow$ gemini-3.5-flash-lite) with seamless offline fallback to Qwen/Qwen3-0.6B.


### Technical Stack

* **Environment & OS:**
- Linux (tested on Debian and Ubuntu),
- Python 3.13+,
- `uv` virtual environments, `make` (`lint`, `lint-strict`, `install`), and `moulinette-ubuntu` evaluation harness.

* **Models & Inference:**
- Dense Bi-Encoder: `sentence-transformers/all-MiniLM-L6-v2` (384-dim cosine similarity).
- Cross-Encoder Reranker (optional): `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- Remote LLM Cascade: `gemini-3.8-flash` $\rightarrow$ `gemini-3.6-flash` $\rightarrow$ `gemini-3.5-flash-lite` (via `GEMINI_API_KEY`).
- Local Offline Fallback LLM: `Qwen/Qwen3-0.6B` via Hugging Face `transformers` pipelines.

* **HTTP API & Web UI:** `FastAPI` + `Uvicorn` local server (`127.0.0.1:8000`, interactive Web UI and `/docs`).
* **Key Python Libraries & Standard Modules by Purpose:**
* **CLI, Schemas & Config:** `fire`, `pydantic`, `json`, `os`, `sys`, `copy`.
* **Filesystem, Hashing & Caching:** `pathlib`, `hashlib`, `numpy`.
* **Text, Regex & Unicode:** `re`, `regex`, `unicodedata`, `math`.
* **ML, Embeddings & Progress:** `torch`, `transformers`, `tqdm`.


## Instructions

* **Configure Cache Paths (42 School / Quota-Limited Machines):**
* Redirect Hugging Face (`HF_HOME`) and `uv` (`UV_CACHE_DIR`) caches to a large local partition (e.g., `/goinfre` or `/sgoinfre`) before installing PyTorch, Sentence-Transformers, and Qwen weights.
* Add to `~/.zshrc` or `~/.bashrc`:
```bash
export HF_HOME="/path/to/large/partition/hf_cache"
export UV_CACHE_DIR="/path/to/large/partition/uv_cache"

```


* Reload shell configuration:
```bash
source ~/.zshrc  # or source ~/.bashrc

```




* **Install Dependencies & Environment:**
* Clone the repository and run the Makefile setup target (creates the `uv` virtual environment and installs dependencies):
```bash
make install

```




* **Configure Optional Remote Gemini Fallback:**
* Export `GEMINI_API_KEY` to enable the remote Gemini tier cascade (`gemini-3.8-flash` $\rightarrow$ `gemini-3.6-flash` $\rightarrow$ `gemini-3.5-flash-lite`) or provide it in .env file stored in the root project directory; if unset or offline, the system automatically falls back to local `Qwen/Qwen3-0.6B`:
```bash
export GEMINI_API_KEY="your_api_key_here"

```

### Viewing .npy files

.npy files, such as vector_embeddings.npy, is a NumPy binary file that stores the semantic embeddings (dense vector rows) used for similarity search (consine), where:

- **Shape**: one row per chunk ID.
- **Type**: typically float32.
- **Values**: L2-normalized vectors, usually 384 numbers per row for all-MiniLM-L6-v2.
- **Related file**: vector_metadata.json maps row positions to chunk_id values.

VS Code does not display binary .npy files directly. Inspect it using Python in the terminal, but first activate .venv:

```bash
source /path/to/.venv/bin/activate

python - <<'PY'
import numpy as np

path = "/src/indexing/vector_embeddings.npy"
vectors = np.load(path)

print("Shape:", vectors.shape)
print("Data type:", vectors.dtype)
print("First embedding:", vectors[0] if len(vectors) else "empty")
PY
```

---

## Execution & Expected Output

### 1. Index the Corpus

* **Command (Lexical + Semantic Vector Index):**

*Options:*
`--max_chunk_size: int`
`--corpus_path: str`
`--index_dir: str`
`--semantic: bool`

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

*Options:*
`--query: str`
`--k: int`
`---index_dir: str`
`--hybrid: bool`
`--expand: bool`
`--rerank: bool`

* **Search Only (`--hybrid=True`):**
```bash
uv run python -m src search \
  --query="How do you configure data parallel deployment in vLLM?" \
  --top_k=5 \
  --hybrid=True

```


* **Expected Output:** Ranked JSON/formatted list of top-$k$ source spans (`file_path`, character offsets `first_character_index`–`last_character_index`, and relevance score).


* **Grounded Answer Generation (`--verbose=True` inspects fallback tier & context):**

*Options:*
`--query: Any`
`--k: int`
`--corpus_path: str`
`--index_dir: str`
`--hybrid: bool`
`--expand: bool`
`--rerank: bool`
`--model: str`
`--verbose: bool`

```bash
uv run python -m src answer \
  --question="How do you configure data parallel deployment in vLLM?" \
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




*(Pass `--model=local` to bypass remote tiers and run offline on `Qwen/Qwen3-0.6B`.)*

### 3. Batch Dataset Execution & Evaluation


* **Batch Search & Answer:**

*Batch Search Options:
`--dataset_path: str`
`--k: int`
`--save_directory`
`--index_dir: str`
`--hybrid: bool`
`--expand: bool`
`--rerank: bool`


*Batch Answer Options:
`--student_search_results_path: str`
`--save_directory: str`
`--corpus_path: str`
`--index_dir: str`
`--model: str`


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


* **Expected Output:** Progress bars (`Loading weights: 100%`, `Searching Dataset: 100%`, followed by confirmation that `StudentSearchResults` / `StudentSearchResultsAndAnswer` JSON files were atomically saved.

For example:


Loading weights: 100%|█████████████████████████████████| 103/103 [00:00<00:00, 5356.38it/s]
Searching Dataset: 100%|█████████████████████████████████| 100/100 [02:14<00:00,  1.35s/it]
Saved student_search_results to 'data/output/search_results/UnansweredQuestions/dataset_docs_public.json'.


* **Evaluate Retrieval (`moulinette-ubuntu`):**

*Dataset Testing*
```bash
uv run python -m src index
```

Output:

Traversing: 100%|██████████████████████████████| 2621/2621 [00:00<00:00, 6282.20file/s]
Chunking: 100%|███████████████████████████████| 2621/2621 [00:00<00:00, 10914.57file/s]
Tokenizing: 100%|████████████████████████████| 16408/16408 [01:05<00:00, 251.02chunk/s]
Ingestion complete! Indexed 16408 chunks under data/processed


```bash
uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k=10 \
  --save_directory=data/output/search_results/UnansweredQuestions
```

Output:

Searching Dataset: 100%|█████████████████████████| 100/100 [00:02<00:00, 39.49it/s]
Saved student_search_results to 'data/output/search_results/UnansweredQuestions/dataset_docs_public.json'.

```bash
uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_code_public.json \
  --k=10 \
  --save_directory=data/output/search_results/UnansweredQuestions
```

Output:
Searching Dataset: 100%|███████████████████████████| 99/99 [00:02<00:00, 34.08it/s]
Saved student_search_results to 'data/output/search_results/UnansweredQuestions/dataset_code_public.json'.

Evaluation (42 Prague only):

```bash
./moulinette-ubuntu evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k=10 --max_context_length=2000
```

```bash
./moulinette-ubuntu evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_code_public.json \
  data/datasets/AnsweredQuestions/dataset_code_public.json \
  --k=10 --max_context_length=2000
```

* **Expected Output:** Schema validation (`Student data is valid: True`) and `Recall@1`, `Recall@3`, `Recall@5`, and `Recall@10` metrics.

For documents:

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


For code:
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

* **Start the Local Server:**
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


* **Expected Web / API Behavior:**
* Open `[http://127.0.0.1:8000](http://127.0.0.1:8000)` in a browser to access the interactive Web UI (or `[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)` for Swagger API docs).
* Submitting a query triggers hybrid retrieval against the loaded index and displays the active model tier, grounded answer, and clickable source file paths with character-span offsets.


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

* **Retrieval Tuning & Failure Analysis:** Used AI as a co-pilot to take on new and challenging tasks, diagnose top-$k$ miss patterns, formulate ranking and tokenization hypotheses (IDF filename-stem precision, unique query-term coverage, `tests/` downweighting, pool-level cosine normalization, consonant collapsing, and hyphen-number token joining), analyze search results to find misses and validate trade-offs against `moulinette-ubuntu` benchmarks.


* **Architecture, Fallback & Interface Design (`src/generation/`, `src/api/server.py`, `src/main.py`):** Used AI to structure the multi-tier Gemini fallback chain (`gemini-3.8-flash` $\rightarrow$ `gemini-3.6-flash` $\rightarrow$ `gemini-3.5-flash-lite`) with offline `Qwen/Qwen3-0.6B` fallback, `--verbose` diagnostics, and FastAPI/Web UI workflows.

* **Documentation & README Drafting (`README.md`):** Used AI to organize, edit, and format project overview, feature breakdowns, installation/execution instructions, implementation notes, and reference sections while keeping final implementation choices and evaluation metrics grounded in verified runs.



## Implementation

### System Architecture

* **CLI Entrypoint & Schemas (`src/main.py`, `src/models.py`):** Exposes `index`, `search`, `search_dataset`, `answer`, `answer_dataset`, and `serve` via Python Fire; enforces strict Pydantic/JSON data contracts (`StudentSearchResults`, `StudentSearchResultsAndAnswer`).
* **Indexing Pipeline (`src/indexing/`):** Orchestrates directory scanning (`traversal.py`), syntax-aware chunking (`chunking.py`), code/Unicode tokenization (`tokenizer.py`), BM25/IDF index construction (`idf.py`, `indexer.py`), and optional `all-MiniLM-L6-v2` dense embeddings (`vector_index.py`).
* **Retrieval & Caching (`src/retrieval/`):** Executes BM25 scoring (`search.py`), rerank-first hybrid blending (`hybrid.py`), optional query expansion (`query_expansion.py`) and cross-encoder reranking (`reranker.py`), and in-memory/disk caching (`cache.py`).
* **Generation & Fallback (`src/generation/`):** Builds character-bounded context windows (`prompts.py`) and routes prompts across a multi-tier Gemini cascade (`gemini-3.8-flash` $\rightarrow$ `gemini-3.6-flash` $\rightarrow$ `gemini-3.5-flash-lite`) with offline fallback to local `Qwen/Qwen3-0.6B` (`generator.py`, `registry.py`).
* **HTTP API & Web UI (`src/api/server.py`):** Serves search and grounded answer endpoints over FastAPI/Uvicorn for programmatic and browser-driven interaction.



### Traversal Strategy

* **Extension Filtering & State Tracking (`src/indexing/traversal.py`, `src/indexing/indexer.py`):** Scans allowed code, documentation, and config extensions while persisting file metadata and chunk configuration signatures (`max_chunk_size:overlap`) in `index_state.json`.
* **Incremental Delta Updates:** Computes file changes and deletions against `index_state.json` to re-index or purge only modified/removed files rather than rebuilding the full index from scratch (`< 2s` traversal/chunking across `2,621` files).



### Chunking Strategy

* **Syntax-Aware Splitting (`src/indexing/chunking.py`):**
* Markdown (`.md`): Splits along fence-safe `#`/`##`/`###` heading boundaries (merging tiny leading sections) with paragraph/heading fallbacks inside oversized sections (`max_size=2000`, `overlap=200`).
* Python (`.py`): Splits along top-level `class`, `def`, and `async def` boundaries while preserving `max_size` and `overlap` constraints.
* Fallback (`.txt`, `.rst`, `.c`, `.cu`, `.h`, config/scripts): Splits on line boundaries with `max_size` and `overlap` enforcement.


* **Context Header Enrichment (`src/indexing/indexer.py`):** Prepends `File:` path metadata, doubled `Section:` heading breadcrumbs for `.md`/`.rst` (BM25F-style field weighting), and enclosing `Symbol:` signatures for `.py` chunks.



### Retrieval Method

* **Tokenization & Normalization (`src/indexing/tokenizer.py`):** Applies `NFKD` diacritic folding and case-folding, filters English stopwords, preserves verbatim `snake_case`/`camelCase` identifiers alongside split sub-tokens and acronym splits, collapses doubled trailing consonants after `-ing`/`-ed` stripping (`embedding` $\rightarrow$ `embed`), and joins hyphenated letter-number tokens (`GPT-2` $\rightarrow$ `gpt2`).


* **BM25 Lexical Scoring (`src/retrieval/search.py`):** Computes saturated TF/IDF scores with `bm25_b = 0.45`, applies a unique query-term coverage multiplier (`1.0 + 0.30 * coverage`), downweights `tests/` paths by `0.65x` unless `"test"`/`"tests"` is queried, and applies an IDF-weighted, precision-squared filename-stem boost (`1.0 + 0.20 * min(idf_weight, 2.5) * (stem_precision ** 2)`).


* **Rerank-First Hybrid Search (`src/retrieval/hybrid.py`):** Fetches a `pool_k = max(k * 5, 50)` BM25 candidate pool, min-max normalizes both BM25 scores and `all-MiniLM-L6-v2` cosine similarities across the pool, and blends them (`0.75 * norm_bm25 + 0.25 * norm_cos`); keeps `ms-marco-MiniLM-L-6-v2` cross-encoder reranking optional (`--rerank=False` by default).



### Performance Analysis

* **Throughput & Latency:** Traverses/chunks `2,621` files in `< 2s`, builds BM25 + semantic embeddings in `< 1m 05s`, and runs `100`-question hybrid batch searches in `< 2s`.
* **Recall Gains (`moulinette-ubuntu`, `--k=10 --max_context_length=2000`, `--hybrid=True`):**
* **Docs (`100` questions):** `Recall@1`: **63.0%** | `Recall@3`: **83.0%** | `Recall@5`: **89.0%** (91.0% raw top-5 prior to 2,000-char context truncation) | `Recall@10`: **94.0%** (up from 89.0%).
* **Code (`99` questions):** `Recall@1`: **58.6%** (up from 55.6%) | `Recall@3`: **81.8%** (up from 72.7%) | `Recall@5`: **84.8%** (up from 78.8%) | `Recall@10`: **91.9%** (up from 88.9%).





### Answer Generation Methods

* **Context Assembly (`src/generation/prompts.py`):** Packs top retrieved spans up to the configured character budget with file path and span metadata so answers stay grounded in retrieved evidence.
* **Multi-Tier Cascade & Local Fallback (`src/generation/generator.py`, `src/generation/registry.py`):** Cascades across `gemini-3.8-flash` $\rightarrow$ `gemini-3.6-flash` $\rightarrow$ `gemini-3.5-flash-lite` when `GEMINI_API_KEY` is configured, automatically falling back to offline `Qwen/Qwen3-0.6B` on API failure or when `--model=local` is passed, with `--verbose` diagnostics for inspecting model tier selection and retrieved sources.

### Web UI Features, Responsiveness & UX Enhancements

* **Interactive Query & Inspection Interface (`src/api/server.py`):** Provides browser-accessible search and grounded QA alongside OpenAPI/Swagger endpoints (`[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)`).
* **Responsive Feedback & Source Traceability:** Displays active generation model tier, synthesized answer text, and ranked source spans (`file_path` and character ranges) with clear loading/error states without blocking CLI workflows.

### Design Decisions

* **Rerank-First Hybrid Blending Over Parallel RRF:** Retained normalized score blending (`0.75` lexical / `0.25` semantic) over top-50 BM25 candidates after testing showed RRF underperformed on this corpus.


* **Cross-Encoder Disabled by Default:** Kept `--rerank=False` by default after benchmarking `ms-marco-MiniLM-L-6-v2` showed a `12.2%` drop in Code `Recall@1` (`55.6%` $\rightarrow$ `43.4%`) and ~5 minutes of CPU runtime per dataset.

`Hybrid_method` is only active when `hybrid` retrieval is enabled (`hybrid=True` via CLI/API/config) and a semantic vector index (vector_embeddings.npy + vector_metadata.json) is present.

It is read from ConfigManager (config.py) and passed as `method=hybrid_method` into search_hybrid() (hybrid.py) during searching.

`"blend"` (default): Fetches max(k * 5, 50) BM25 candidates, scores those candidates with cosine similarity, min-max normalizes both, and blends them with lexical_weight / semantic_weight.

`"rrf"`: Runs vector_index.search (query, embedder, k=pool_k) independently and fuses the lexical and semantic rankings using reciprocal_rank_fusion().

*How to Test `"blend"` vs. `"rrf"`*

1. **Make sure a semantic vector index exists** (already present in `data/processed/` for `test_repo`, or build one with `--semantic=True`):
   ```bash
   uv run python -m src index --semantic=True
   ```
2. **Test `"blend"`** (current `config.json` setting):
   ```bash
   uv run python -m src search "print" --k=5 --hybrid=True
   ```
3. **Test `"rrf"`** by temporarily setting `"hybrid_method": "rrf"` in `config.json` (or passing a separate `--config_path=config_rrf.json` without editing `config.json`):
   ```bash
   uv run python -m src --config_path=config_rrf.json search "print" --k=5 --hybrid=True
   ```
   *(Because `hybrid_method` is part of the `QueryCache` key, switching between `"blend"` and `"rrf"` will compute and cache each method's scores independently—you will see RRF scores around `0.01–0.02` vs. blended scores in `0.0–1.0`.)*

4. **Test invalid `hybrid_method` fallback** (e.g., `"hybrid_method": "invalid"` in a test config):
   `ConfigManager` prints `Warning: 'hybrid_method' must be 'blend' or 'rrf'. Using default.` and falls back to `"blend"`.

5. **Standalone RRF unit smoke test:**
   ```bash
   uv run python -m src.retrieval.hybrid
   ```

* **Moderate Length Normalization (`bm25_b = 0.45`):** Lowered `b` from `0.75` to `0.45` to prevent short stub chunks from outranking detailed documentation spans under `--max_context_length=2000`.


* **Externalized Defaults (`config.json`):** Centralized chunking, BM25, vector model, and top-$k$ defaults with defensive clamping and fallbacks.

### Challenges Faced

* **Semantic Score Compression:** Raw `all-MiniLM-L6-v2` cosine similarities clustered tightly across top candidates (~15x narrower spread than min-max normalized BM25), reducing vector influence until pool-level min-max normalization was added.


* **Stemming & Hyphenation Mismatches:** Suffix stripping without consonant collapsing turned `"embedding"` into `"embedd"` (missing `LLM.embed()`), and hyphen splitting separated `"GPT-2"` from `"gpt2"` (`GPT2LMHeadModel`) until joined tokens were added.


* **Sibling-File & Test-Suite Collisions:** Files like `expert_parallel_deployment.md` and `tests/` files competed with target docs (`data_parallel_deployment.md`), resolved via test downweighting, unique query-term coverage, and IDF-weighted squared stem precision.


* **2,000-Character Context Truncation in `moulinette`:** Long rank-1/rank-2 chunks consumed the 2,000-character evaluation budget before lower-ranked truth spans were counted, explaining the 2-point gap between raw top-5 (`91.0%`) and `moulinette` `Recall@5` (`89.0%`).

### Example Usage

```bash
# 1. Index corpus with semantic embeddings
uv run python -m src index --semantic=True

# 2. Single-query hybrid search & verbose answer generation
uv run python -m src search \
  --query="How do you configure data parallel deployment in vLLM?" \
  --top_k=5 \
  --hybrid=True

uv run python -m src answer \
  --question="How do you configure data parallel deployment in vLLM?" \
  --hybrid=True \
  --model=gemini-3.8-flash \
  --verbose=True

# 3. Batch evaluation with moulinette-ubuntu
uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k=10 \
  --save_directory=data/output/search_results/UnansweredQuestions \
  --hybrid=True

./moulinette-ubuntu evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k=10 --max_context_length=2000

# 4. Launch local HTTP server & Web UI
uv run python -m src serve --host=127.0.0.1 --port=8000

```

### What Could Be Improved

* **True Multi-Language Search & Retrieval:** Current tokenization and stemming (`_get_stopwords`, `_light_stem`, `_collapse_double_consonant`, and English-oriented expansion terms) are tuned for English alongside basic Unicode diacritic folding. Supporting additional languages requires language-specific stopword lists, morphological stemmers/lemmatizers, script/compound handling, and per-language normalization rules tailored to each target language.



### Recall Performance Optimization

* **Failure-Mode Diagnostics (`data/output/scripts/analyze_misses.py`):**
* Joined `AnsweredQuestions` ground truth with `StudentSearchResults` by `question_id` at $k=5$ using file-path and character-span overlap.
* Isolated four root causes: intra-file chunk ranking, sibling-filename lexical collisions, unit-test/code TF dominance over Markdown, and tokenizer/cosine scaling mismatches.


* **Syntax-Aware Chunking & Metadata Field Boosting (`src/indexing/chunking.py`, `src/indexing/indexer.py`):**
* Split Markdown on fence-safe `#`/`##`/`###` boundaries and Python on `class`/`def`/`async def` boundaries (`max_chunk_size=2000`, `overlap=200`).
* Prepended `File:` and `Section:` heading breadcrumbs (doubled for `.md`/`.rst`) and `Symbol:` signatures for `.py` to apply BM25F-style field weighting.


* **Code-Aware Tokenization & Stemming Fixes (`src/indexing/tokenizer.py`):**
* Preserved verbatim `snake_case`/`camelCase` identifiers alongside split sub-tokens, `NFKD` diacritic folding, and English stopword filtering.
* Added trailing double-consonant collapsing (`_collapse_double_consonant`) after `-ing`/`-ed` stripping so `"embedding"` stems to `"embed"` instead of `"embedd"` (matching `LLM.embed()`).
* Added regex joining (`\b([A-Za-z]{2,})-(\d+)\b`) to emit `gpt2` from `"GPT-2"`, aligning prose queries with identifiers like `GPT2LMHeadModel`.


* **BM25 Coverage, Test Penalty & IDF Stem Precision (`src/retrieval/search.py`):**
* Added unique query-term coverage multiplier (`1.0 + 0.30 * coverage`) to prioritize chunks matching distinct query terms over single-term repetition.
* Applied soft downweight (`0.65x`) to `/tests/` and `tests/` paths unless `"test"`/`"tests"` appears in the query, preventing unit tests from crowding out docs and source files.
* Added IDF-weighted, precision-squared filename-stem boost (`1.0 + 0.20 * min(idf_weight, 2.5) * (stem_precision ** 2)`) to resolve sibling collisions (e.g., `data_parallel_deployment.md` over `expert_parallel_deployment.md`).


* **Rerank-First Hybrid Fusion & Cosine Normalization (`src/retrieval/hybrid.py`):**
* Retained rerank-first candidate pooling (`pool_k = max(k * 5, 50)`) with `0.75` lexical / `0.25` semantic linear blending over parallel RRF after empirical RRF regression testing.
* Min-max normalized `all-MiniLM-L6-v2` cosine similarities across the top-50 candidate pool (`(cos_val - min_cos) / cos_span`) to match the `[0, 1]` BM25 range and eliminate ~15x semantic compression.
* Removed per-file rank decay (`0.93 ** seen`) after confirming it penalized valid multi-chunk hits inside long documentation files.


* **BM25 Length Normalization Tuning (`config.json`):**
* Benchmarked `bm25_b` at `0.75`, `0.60`, and `0.45`; locked `"bm25_b": 0.45` to prevent short stub chunks from outranking detailed documentation sections under `moulinette`'s `--max_context_length=2000` budget.


* **Cross-Encoder Ablation (`src/retrieval/reranker.py`):**
* Benchmarked `cross-encoder/ms-marco-MiniLM-L-6-v2` (`--rerank=True`) and disabled it by default (`--rerank=False`) after it reduced Code `Recall@1` by 12.2% (`55.6%` $\rightarrow$ `43.4%`) and added ~5 min CPU latency per dataset.


* **Final Recall Performance (`moulinette-ubuntu`, `--k=10 --max_context_length=2000`, `--hybrid=True`):**


* **Docs (`100` questions):** `Recall@1`: **63.0%** | `Recall@3`: **83.0%** | `Recall@5`: **89.0%** (91.0% raw top-5 before 2,000-char context truncation) | `Recall@10`: **94.0%** (up from 89.0%).


* **Code (`99` questions):** `Recall@1`: **58.6%** (up from 55.6%) | `Recall@3`: **81.8%** (up from 72.7%) | `Recall@5`: **84.8%** (up from 78.8%) | `Recall@10`: **91.9%** (up from 88.9%).
