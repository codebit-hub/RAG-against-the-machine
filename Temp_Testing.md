Here is a complete, copy-pasteable test suite covering every command, parameter, and edge case exposed by `Fire_CLI` in [src/main.py](file:///home/denis/PROJECTS/ML04/RAG/Code_/src/main.py).

> **Note:** Commands marked `(expects error)` exit with code `1` and print `Error: ...` to `stderr` (no Python traceback). Commands marked `(expects warning)` print `Warning: ...` to `stderr` and fall back to [config.json](file:///home/denis/PROJECTS/ML04/RAG/Code_/config.json) defaults.

---



---

### 1. `index` (`max_chunk_size`, `corpus_path`, `index_dir`, `semantic`)

```bash
# Default run (uses config.json: test_repo, max_chunk_size=2000, semantic=False)
==uv run python -m src index

# Explicit mandatory parameters
==uv run python -m src index --max_chunk_size=500 --corpus_path=data/raw/test_repo --index_dir=data/processed

# Build with semantic embeddings enabled
==uv run python -m src index --max_chunk_size=500 --semantic=True

# Explicit semantic=False
==uv run python -m src index --semantic=False

# Edge cases: invalid max_chunk_size (expects warning, falls back to 2000)
==uv run python -m src index --max_chunk_size=0
==uv run python -m src index --max_chunk_size=-100
==uv run python -m src index --max_chunk_size=True
==uv run python -m src index --max_chunk_size="abc"

# Edge cases: chunk_size smaller than config chunk_overlap (200) -> clamps overlap
==uv run python -m src index --max_chunk_size=50

# Edge cases: invalid semantic flag (expects warning, falls back to config False)
==uv run python -m src index --semantic="yes"
==uv run python -m src index --semantic=123

# Edge cases: invalid corpus_path (expects error)
==uv run python -m src index --corpus_path=data/raw/does_not_exist
==uv run python -m src index --corpus_path=config.json
==uv run python -m src index --corpus_path=""
==uv run python -m src index --corpus_path=$'data/raw/\x00test'

# Edge cases: empty directory with no indexable files (expects error: "No valid files found to index.")
==uv run python -m src index --corpus_path=data/raw/test_empty_repo

# Edge cases: invalid index_dir (file instead of dir, null byte, empty) (expects error)
==uv run python -m src index --index_dir=config.json
==uv run python -m src index --index_dir=""
==uv run python -m src index --index_dir=$'data/\x00processed'
```

---

### 3. `search` (`query`, `k`, `index_dir`, `hybrid`, `expand`, `rerank`)

```bash
# Basic positional & keyword query
==uv run python -m src search "print"
==uv run python -m src search --query="print" --k=3

# All bonus flags enabled individually & together
==uv run python -m src search "print" --k=5 --hybrid=True
==uv run python -m src search "oai server" --expand=True
==uv run python -m src search "print" --rerank=True
==uv run python -m src search "print" --k=5 --hybrid=True --expand=True --rerank=True

# Hybrid fallback when vector index is missing (expects warning to stderr, falls back to BM25)
# (Test against an index_dir containing only bm25_index.json without vector_embeddings.npy)
==uv run python -m src search "print" --hybrid=True --index_dir=data/processed

# Edge cases: empty / blank / stopword-only / punctuation-only queries (expects error)
==uv run python -m src search
==uv run python -m src search ""
==uv run python -m src search "   "
==uv run python -m src search "the and or is"
==uv run python -m src search "??!!@@"

# Edge cases: invalid k (expects warning, falls back to default_top_k=5)
==uv run python -m src search "print" --k=0
==uv run python -m src search "print" --k=-5
==uv run python -m src search "print" --k=False
==uv run python -m src search "print" --k="five"

# Edge cases: invalid boolean flags (expects warning, falls back to config False)
==uv run python -m src search "print" --hybrid="invalid" --expand=99 --rerank="yes"

# Edge cases: missing / invalid index_dir (expects error)
==uv run python -m src search "print" --index_dir=data/nonexistent_dir
==uv run python -m src search "print" --index_dir=""
==uv run python -m src search "print" --index_dir=$'data/\x00processed'
```

---

### 4. `search_dataset` (`dataset_path`, `k`, `save_directory`, `index_dir`, `hybrid`, `expand`, `rerank`)

```bash
# Minimal mandatory run (BM25 only, uses default k=5 from config.json)
==uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --save_directory=data/output/search_results/tmp_test

# Full options run
==uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_code_public2.json \
  --k=10 \
  --save_directory=data/output/search_results/tmp_test \
  --index_dir=data/processed \
  --hybrid=True --expand=True --rerank=True

# Edge cases: missing required args (expects error)
==uv run python -m src search_dataset --save_directory=data/output/search_results/tmp_test
==uv run python -m src search_dataset --dataset_path=data/datasets/UnansweredQuestions/dataset_code_public2.json

# Edge cases: invalid dataset_path (missing, directory, empty, null byte, malformed JSON) (expects error)
==uv run python -m src search_dataset --dataset_path=missing.json --save_directory=data/output/search_results/tmp_test
==uv run python -m src search_dataset --dataset_path=data/datasets --save_directory=data/output/search_results/tmp_test
==uv run python -m src search_dataset --dataset_path="" --save_directory=data/output/search_results/tmp_test
==uv run python -m src search_dataset --dataset_path=$'bad\x00.json' --save_directory=data/output/search_results/tmp_test
==uv run python -m src search_dataset --dataset_path=config.json --save_directory=data/output/search_results/tmp_test

# Edge cases: save_directory is an existing file or contains null byte (expects error)
==uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_code_public2.json \
  --save_directory=config.json
==uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_code_public2.json \
  --save_directory=$'data/\x00out'

# Edge cases: invalid k / boolean flags (expects warning, falls back to config)
==uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_code_public2.json \
  --save_directory=data/output/search_results/tmp_test \
  --k=-1 --hybrid="bad" --expand=0 --rerank="no"
```

---

### 5. `answer` (`query`, `k`, `corpus_path`, `index_dir`, `hybrid`, `expand`, `rerank`, `model`, `verbose`)

```bash
# Default local model (Qwen/Qwen3-0.6B)
==uv run python -m src answer "How do I print?"

# Full flags with verbose output
==uv run python -m src answer "How do I print?" \
  --k=3 --corpus_path=data/raw/test_repo --index_dir=data/processed \
  --hybrid=True --expand=True --rerank=True --model=local --verbose=True

# Gemini API tier (falls back to local if GEMINI_API_KEY is missing/unavailable)
==uv run python -m src answer "How do I print?" --model=gemini-3.8-flash

# Edge cases: invalid / unknown model name (expects error: "Unsupported model backend")
==uv run python -m src answer "How do I print?" --model=nonexistent-llm

# Edge cases: empty / whitespace model (expects warning, falls back to default_model="local")
==uv run python -m src answer "How do I print?" --model=""
==uv run python -m src answer "How do I print?" --model="   "

# Edge cases: empty / stopword-only / punctuation queries
==uv run python -m src answer ""                 # expects error
==uv run python -m src answer "   "              # expects error
==uv run python -m src answer "the and or"       # expects "I cannot answer this based on the provided context."

# Edge cases: invalid k / booleans (expects warning, falls back to config)
==uv run python -m src answer "How do I print?" --k=0 --hybrid="nope" --expand=123 --rerank="bad"

# Edge cases: invalid corpus_path or index_dir (expects error)
==uv run python -m src answer "How do I print?" --corpus_path=missing_dir
==uv run python -m src answer "How do I print?" --index_dir=missing_dir
==uv run python -m src answer "How do I print?" --corpus_path=$'bad\x00path'

# Edge case: file deleted after indexing
# 1) Index test_repo, 2) temporarily rename/move a matched file, 3) run:
# uv run python -m src answer "print"
# Expects Warning on stderr: "Source file '...' is missing or removed; no grounded answer can be provided for it."
```

---

### 6. `answer_dataset` (`student_search_results_path`, `save_directory`, `corpus_path`, `index_dir`, `model`)

```bash
# Minimal mandatory run (uses config default_model="local")
uv run python -m src answer_dataset \
  --student_search_results_path=data/output/search_results/tmp_test/dataset_code_public2.json \
  --save_directory=data/output/search_results_and_answer/tmp_test

# Explicit corpus, index, and Gemini model
==uv run python -m src answer_dataset \
  --student_search_results_path=data/output/search_results/tmp_test/dataset_code_public2.json \
  --save_directory=data/output/search_results_and_answer/tmp_test \
  --corpus_path=data/raw/test_repo \
  --index_dir=data/processed \
  --model=gemini-3.8-flash

# Edge cases: missing required args (expects error)
==uv run python -m src answer_dataset --save_directory=data/output/search_results_and_answer/tmp_test
==uv run python -m src answer_dataset --student_search_results_path=data/output/search_results/tmp_test/dataset_code_public2.json

# Edge cases: invalid student_search_results_path (missing, dir, malformed JSON, wrong schema) (expects error)
==uv run python -m src answer_dataset --student_search_results_path=missing.json --save_directory=data/output/search_results_and_answer/tmp_test
==uv run python -m src answer_dataset --student_search_results_path=data/output --save_directory=data/output/search_results_and_answer/tmp_test
==uv run python -m src answer_dataset --student_search_results_path=config.json --save_directory=data/output/search_results_and_answer/tmp_test

# Edge cases: empty model (expects warning, falls back to "local")
==uv run python -m src answer_dataset \
  --student_search_results_path=data/output/search_results/tmp_test/dataset_code_public2.json \
  --save_directory=data/output/search_results_and_answer/tmp_test \
  --model=""
```

---

### 7. `serve` (`host`, `port`, `corpus_path`, `index_dir`)

```bash
# Default host=127.0.0.1, port=8000
uv run python -m src serve

# Custom host, port, corpus, index
uv run python -m src serve --host=127.0.0.1 --port=8080 --corpus_path=data/raw/test_repo --index_dir=data/processed

# Edge cases: invalid port (expects warning, falls back to 8000)
uv run python -m src serve --port=0
uv run python -m src serve --port=-80
uv run python -m src serve --port="abc"

# Edge cases: invalid corpus_path or index_dir (expects error)
uv run python -m src serve --corpus_path=missing_dir
uv run python -m src serve --index_dir=missing_dir
uv run python -m src serve --index_dir=$'bad\x00dir'
```


### 1. Global Initialization (`--config_path`)

```bash
# Default config.json
uv run python -m src search "print"

# Custom valid config file
uv run python -m src --config_path=config.json search "print"

# Non-existent config file (expects error)
uv run python -m src --config_path=nonexistent.json search "print"

# Directory passed as config_path (expects error)
uv run python -m src --config_path=src search "print"

# Empty / whitespace config_path (expects error)
uv run python -m src --config_path="" search "print"
uv run python -m src --config_path="   " search "print"

# Null byte / control char in config_path (expects error)
uv run python -m src --config_path=$'config\x00.json' search "print"
uv run python -m src --config_path=$'config\n.json' search "print"
```
