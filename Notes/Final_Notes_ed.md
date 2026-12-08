# Final RAG Notes

## Mandatory features:
* Ingest and chunk repository source code and documentation files into a persistent search index.
* Retrieve top-$k$ relevant context spans for single queries and batch datasets.
* Ground answers in retrieved spans using a local LLM while handling edge cases and invalid inputs without unhandled tracebacks.
* Evaluate retrieval quality against ground-truth spans using `Recall@k`.

## Minimal performance requirements:
• Indexing time: at most 5 minutes for the whole corpus.
• Retrieval throughput: at most 90 seconds for 200 questions.
• Recall@5: at least 80% on docs questions and 50% on code questions.

### First implementation demonstrated the following performance (80/61:85/71):

* **Corpus Traversal & Chunking:** `< 2s` for `2,621` files.
* **Indexing without Semantic Embeddings:** `< 1m 9s` for `2,621` files (`--semantic=False`).
* **Batch Search Latency:** `< 2s` for `100` questions (`--hybrid=False`).

* **Batch Search:**
- `02:09` minutes for `100` questions on docs
- `01:28` minutes for `99` questions on code
- `03:37` minutes total

* **Recall:**
- **Docs (`100` questions):** `Recall@1`: **59.0%** | `Recall@3`: **76.0%** | `Recall@5`: **80.0%** | `Recall@10`: **85.0%**
- **Code (`99` questions):** `Recall@1`: **35.4%** | `Recall@3`: **52.5%** | `Recall@5`: **61.6%** | `Recall@10`: **71.7%**



## Enhancements Round 1

### Issues

- Intra-file chunk ranking
- Sibling-filename lexical collisions
- Unit-test/code TF dominance over Markdown
- Tokenizer/cosine scaling mismatches.


### Fixes

- Split Markdown on fence-safe `#`/`##`/`###` boundaries and Python on `class`/`def`/`async def` boundaries (`max_chunk_size=2000`, `overlap=200`).
- Prepended `File:` and `Section:` heading breadcrumbs (doubled for `.md`/`.rst`) and `Symbol:` signatures for `.py` to apply BM25F-style field weighting.
- Preserved verbatim `snake_case`/`camelCase` identifiers alongside split sub-tokens, `NFKD` diacritic folding, and English stopword filtering.
- Added trailing double-consonant collapsing (`_collapse_double_consonant`) after `-ing`/`-ed` stripping so `"embedding"` stems to `"embed"` instead of `"embedd"` (matching `LLM.embed()`).
- Added regex joining (`\b([A-Za-z]{2,})-(\d+)\b`) to emit `gpt2` from `"GPT-2"`, aligning prose queries with identifiers like `GPT2LMHeadModel`.
- Added unique query-term coverage multiplier (`1.0 + 0.30 * coverage`) to prioritize chunks matching distinct query terms over single-term repetition.
- Applied soft downweight (`0.65x`) to `/tests/` and `tests/` paths unless `"test"`/`"tests"` appears in the query, preventing unit tests from crowding out docs and source files.
- Added IDF-weighted, precision-squared filename-stem boost (`1.0 + 0.20 * min(idf_weight, 2.5) * (stem_precision ** 2)`) to resolve sibling collisions (e.g., `data_parallel_deployment.md` over `expert_parallel_deployment.md`).
- Retained rerank-first candidate pooling (`pool_k = max(k * 5, 50)`) with `0.75` lexical / `0.25` semantic linear blending over parallel RRF after empirical RRF regression testing.
- Min-max normalized `all-MiniLM-L6-v2` cosine similarities across the top-50 candidate pool (`(cos_val - min_cos) / cos_span`) to match the `[0, 1]` BM25 range and eliminate ~15x semantic compression.
- Removed per-file rank decay (`0.93 ** seen`) after confirming it penalized valid multi-chunk hits inside long documentation files.
- Benchmarked `bm25_b` at `0.75`, `0.60`, and `0.45`; locked `"bm25_b": 0.45` to prevent short stub chunks from outranking detailed documentation sections under `moulinette`'s `--max_context_length=2000` budget.
- Benchmarked `cross-encoder/ms-marco-MiniLM-L-6-v2` (`--rerank=True`) and disabled it by default (`--rerank=False`) after it reduced Code `Recall@1` by 12.2% (`55.6%` $\rightarrow$ `43.4%`) and added ~5 min CPU latency per dataset.



### Enhanced Performance on Public Dataset of Questions (89/85:94/92)
Public dataset initial performance:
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


* **Corpus Traversal & Chunking:** `< 2s` for `2,621` files.
* **Indexing with Semantic Embeddings:**
- Tokenizing: `< 1m 05s` for `2,621` files and `16,817` chunks (`--semantic=True`).
- Embedding: `17m 22s` for `526` batches
* **Batch Search Latency:** `< 2s` for `100` questions (`--hybrid=True`).

* **Batch Search:**
- `02:14` minutes for `100` questions on docs
- `01:19` minutes for `99` questions on code
- `03:33` minutes total

* **Recall:**
* **Docs (`100` questions):** `Recall@1`: **63.0%** | `Recall@3`: **83.0%** | `Recall@5`: **89.0%** | `Recall@10`: **94.0%**
* **Code (`99` questions):** `Recall@1`: **58.6%** | `Recall@3`: **81.8%** | `Recall@5`: **84.8%** | `Recall@10`: **91.9%**




## Enhancements Round 2 for Private Datasets of Questions

1. **Throughput/Cold-start:** Cache `stem_tokens` per `file_path` in `search_bm25`, lazy-import `torch`/`transformers` in `main.py`/`dataset_runner.py`/`indexer.py`, and pre-warm `bm25_index.pkl` during `index`.

2. **Docs Recall@5:** Add doc/code query-intent weighting (plus `.buildkite/` / `examples/` penalty and per-file diversity), fix orphaned `< 200`-char heading chunks in `chunk_markdown`, include directory-path tokens in path boosting, and fix `_light_stem` plural+suffix chaining.

### Issues

- For **every** chunk in `scores` (often thousands–tens of thousands of chunks per query), `search_bm25` runs `Path(file_path).stem` and `tokenize(...)` from scratch. Across 200 queries, this executes `regex.sub`, `unicodedata.normalize`, and `_get_stopwords()` millions of times.

- Every `uv run python -m src search_dataset ...` invocation pays the full cold-start import cost of `torch` and `transformers` even when `hybrid=False` and `rerank=False`.

- `BM25Index.save()` writes `bm25_index.json` with `indent=4`, inflating file size and parse time.
`build_index()` does not write `bm25_index.pkl` / `bm25_index.sig`, so the first `search_dataset` cold start must parse the large indented JSON and run Pydantic `IndexSchema(**raw_data)` validation across every term and posting before creating the pickle cache.

- Code, examples, and CI scripts outranking `docs/` on documentation queries (12 of 21 misses). The ground-truth file is under `docs/`, while the top-5 results are dominated by `.py` files (`vllm/entrypoints/...`, `vllm/model_executor/...`, `examples/online_serving/...`) or `.buildkite/` scripts.
The program does not down-weight `.buildkite/`, `examples/`, or `benchmarks/`, and gives no prose/doc preference when a query is phrased as a natural-language documentation question (no code identifiers like `snake_case`/`camelCase`)

- Filename-stem boosting gives the exact same stem boost to `vllm/entrypoints/cli/serve.py` and `docs/cli/serve.md` because both have `Path(file_path).stem == "serve"`.

- Ultra-short Markdown files and directory-path tokens.
Several missed truths are tiny Markdown pages where the relevant terms are in the **directory path** rather than just the filename stem:
`docs/models/hardware_supported_models/tpu.md` (`0-5` chars), `docs/cli/chat.md` (`0-55`), `docs/cli/serve.md` (`0-115`), `docs/cli/run-batch.md` (`0-123`), `docs/cli/bench/latency.md` (`0-131`), `docs/cli/bench/throughput.md` (`0-137`)

- Tokenizer stemming & compound-word gaps.

- `_light_stem` uses a single `if/elif` pass: `"embeddings"` strips only `-s` → `"embedding"`, whereas `"embedding"` strips `-ing` → `"embed"`. Thus `"embeddings"` does **not** match `"embed"` or `"embedding"`.

- Similarly, `"bench"` (in `docs/cli/bench/latency.md` and `throughput.md`) does not match `"benchmark"` / `"benchmarking"`, and `"multi-modal"` tokenizes to `["multi", "modal"]` without `"multimodal"`.

- Because **`"vLLM"`** starts with lowercase `v` followed by uppercase `LLM` (and similarly `"HuggingFace"`, `"Qwen2.5-Omni"`), `_has_code_identifier()` returns **`True` for almost every single docs question**. That sets `is_nl_query = False` and completely disables the `docs/` boost (`1.18x`) and `.buildkite/`/`examples/` penalties!

- A `1.18x` boost on `docs/` is often overcome by 2–3× higher raw BM25 term frequency in `.py` files. On NL queries (`is_nl_query=True`), increase the `docs/` / `.md` boost (e.g., `1.40x–1.50x`) and mildly attenuate implementation `.py` files (e.g., `0.80x` for `vllm/` `.py` when no code identifier is present).

- These runs are caused by output token budget exhaustion (max_new_tokens) combined with Qwen3's <think> block and a regex edge case—not an input context window overflow.
Qwen/Qwen3-0.6B emits a <think>...</think> reasoning block by default before writing its final answer. In Runs 1 and 3, the model spent all 256 generated tokens inside <think> and hit the generation limit before ever reaching </think> or the final answer.

- Because generation was truncated at 256 tokens before </think> was emitted, the regex did not match, so the entire unclosed <think>... block leaked through even with verbose=False.

- In Run 2 (--verbose=False), sampling happened to produce a shorter <think> block that closed before 256 tokens, so the regex stripped it—leaving only the first few tokens of the actual answer (To configure the OpenAI server for vLLM, use) before hitting the 256-token cap.

- Even though `--k 10` retrieved 10 chunks, `config.json` previously set `"max_context_chars": 3000` (raised to `4000` in Round 2).
In build_context_from_sources, chunks are added sequentially until current_char_count + len(block) > max_context_chars, then the loop breaks.
Chunk [1] (0-1952, ~2,000 chars with header) + Chunk [2] (8079-9262, ~1,184 chars) exceeded 3000 chars, so chunks [2]–[10] were dropped. Thus the input prompt was small (~2,000 chars), confirming there was no input context-window overflow.

- Previously, _PATH_TOKEN_CACHE persisted across all 100 queries in run_search_dataset (both docs and code).
Moving path_token_cache inside search_bm25 created a brand-new empty dict on every query.
Because run_search_dataset calls search_bm25 100 times per dataset and each query scores thousands of chunks, tokenize(p.stem) and tokenize(" ".join(dir_parts)) (regex + Unicode NFKD normalization + stemming) were re-executed from scratch 200 times instead of once per unique file path.


### Fixes

- Precompute `stem_tokens` once per unique `file_path` (either when loading/building `BM25Index` or in a small memoized dict `stem_cache[file_path]`), and move `_get_stopwords()` to a module-level `frozenset` constant instead of rebuilding it on every `tokenize()` call.

- Defer importing `vector_index`, `hybrid`, and `reranker` inside `if use_hybrid:` / `if use_rerank:` and `if build_semantic: True`.

- Pre-warm `bm25_index.pkl` during `index` and compact `bm25_index.json`

- Save compact JSON (no `indent=4`) and write `bm25_index.pkl` + `bm25_index.sig` at the end of `build_index()` so the very first `search_dataset` loads directly from pickle.

- **Query-intent aware weighting:** When the raw query contains no code identifiers (`_` or `camelCase`) and no explicit code/example keywords, apply a mild boost to `.md` / `docs/` chunks (e.g., `1.15x–1.25x`) and/or a mild penalty to `.buildkite/` and `examples/` (similar to the existing `/tests/` penalty).

- **Deduplicate or cap chunks per file in top-k / diversify file types:** The top-5 slots are occupied by different chunks of the *same* `.py` or `.md` file, pushing the target file just outside top-5. Note that Recall@10 is already **0.850** vs Recall@5 **0.790**, meaning the right doc is often sitting at ranks 6–10.

- include **path-segment tokens** (e.g., `docs`, `cli`, `bench`, `hardware`, `supported`, `models`) with a smaller weight alongside `Path(file_path).stem`, not just the final filename stem.

- In `config.json`, `bm25_b` is `0.45`. Raising `bm25_b` slightly (e.g., toward `0.60–0.75`) or reducing the doubled header padding in `_extract_context_header` for ultra-short docs prevents long `README.md` / `.py` files from drowning out 50–130 char doc pages.

- Ensure tiny leading heading-only sections (`< 200` chars) are prepended to the first sub-chunk of the following section (respecting `max_chunk_size`), so an anchor/heading line is never orphaned in its own 22-char chunk.

 - Add small boundary overlap between adjacent Markdown sections (or include the section's heading line inside the raw chunk span when `<= max_chunk_size`), and route `.rst` files through Markdown/section chunking rather than `chunk_fallback`

- Apply plural `-s` stripping before `-ing`/`-ed` stripping in `_light_stem` (or iteratively), and add a small domain-agnostic synonym/decompound pass for hyphenated/compound terms (e.g., joining adjacent `multi` + `modal` → `multimodal`, or normalizing `bench` ↔ `benchmark`)

- - Treat a query as a code query only on genuine code syntax: `snake_case` (`_` between word chars), `file.py`/module paths (`/` or `.py`), `()`/`::`, or `camelCase` excluding known brand/proper-noun tokens (`vllm`, `huggingface`, `openai`, `pytorch`, `rocm`, `fp8`, hyphenated model names).

- For NL queries, ensure **source-type balance** in `top_k` (e.g., when returning `top_k=5`, guarantee that if `docs/`/`.md` chunks appear in the top-20 pool, at least 2–3 of the top-5 slots go to docs rather than letting 5 `.py` chunks fill the entire window). Code-identifier queries still get pure unrestricted ranking, keeping Code Recall@5 well above 50%.

- `bm25_b` is currently `0.45`. Raising it to `0.65–0.75` increases length normalization, helping short doc pages (`docs/cli/serve.md`, `chat.md`, `run-batch.md`, `latency.md`, `tpu.md`) compete against long 2000-character `.py` and `README.md` chunks.

Fixes:
- Increase max_new_tokens in config.json (e.g., to 512 or 1024) so Qwen3 has room to finish <think> and write the full answer.

- Increase max_context_chars in config.json (e.g., toward 8000–12000, as noted in its comment) if you want --k 10 to actually include more than 1–2 chunks.

- If <think> is present without a closing </think>, or if stripping <think>...</think> leaves no final answer:
It prints a warning to sys.stderr noting that generation reached max_new_tokens before producing a final answer, and advises increasing max_new_tokens in config.json or trying a different model.
It returns a clear message (Unable to complete the answer within the output token limit (max_new_tokens=...). Please increase 'max_new_tokens' in config.json or try a different model.) instead of leaking raw <think> reasoning.
verbose=True continues to return the full raw output for debugging.

- If Qwen/Qwen3-0.6B is still slow or burns too many tokens inside <think> with k=10:
Disable Qwen3 thinking mode when verbose=False (or globally for the 0.6B local model) via Qwen3's chat template option (enable_thinking=False when formatting the prompt with the tokenizer), which eliminates <think> overhead entirely and makes 256–512 max_new_tokens plenty fast and reliable.
Or, if a GEMINI_API_KEY is available during evaluation, pass --model gemini-3.8-flash (which already uses ThinkingLevel.LOW in gemini_generator.py).

The answer response time increased by two or three fold, accordingly. However, the anwser itself if final and complete, which is great.

- Per-Instance Caching on BM25Index (No Global Variables)
idf.py: Added self.path_token_cache: dict[str, tuple[frozenset[str], frozenset[str]]] = {} to BM25Index.__init__.
It is not written to bm25_index.json (so IndexSchema and JSON serialization are unchanged), and it is naturally scoped to the BM25Index instance (no global state).

- Updated search_bm25 to reuse index.path_token_cache (with a getattr fallback in case an older .pkl cache is loaded), so all queries sharing the same BM25Index reuse tokenized file paths across the entire dataset run and across warm HTTP requests.



## Final Implementation

### Package Entry Points & Core Configuration

#### `src/__init__.py`, `src/__main__.py`, `src/rag/__init__.py`
* Package exports and CLI entry points (`python -m src` via `src/__main__.py` and `rag` script via `src/rag/__init__.py`) invoking `src.main:main`.

#### `src/config.py` & `config.json`
* Central configuration loader (`ConfigManager`) with comment-stripping JSON parsing (`#` and `//`) and safe type-checked fallbacks for missing or invalid values.
* Key active defaults in `config.json`:
  - `default_max_chunk_size`: `2000`, `chunk_overlap`: `200`
  - `default_top_k`: `5`, `bm25_k1`: `1.5`, `bm25_b`: `0.65`
  - `semantic`: `false`, `hybrid`: `false`, `expand`: `false`, `rerank`: `false`, `hybrid_method`: `"blend"`, `lexical_weight`: `0.75`
  - `default_model`: `"local"`, `model_id`: `"Qwen/Qwen3-0.6B"`, `embed_model_name`: `"sentence-transformers/all-MiniLM-L6-v2"`
  - `max_context_chars`: `4000`, `max_new_tokens`: `1024`, `temperature`: `0.1`

#### `src/models.py`
* Pydantic v2 data models enforcing schema validation across the pipeline:
  - Dataset & evaluation schemas: `RagDataset`, `RagQuestion`, `MinimalSource`, `MinimalSearchResults`, `StudentSearchResults`, `AnswerResult`, `StudentSearchResultsAndAnswer`.
  - Index persistence schema: `IndexSchema` (`config`, `doc_lengths`, `inverted_index`, `chunk_metadata`).

---

### Indexing (`src/indexing/`)

#### `src/indexing/traversal.py`
* Recursively scans the corpus directory, filtering to `allowed_extensions`.
* Computes MD5 hashes for each resolved file path to build the current state dictionary `{resolved_path: md5_hash}`.
* Compares against the previous `index_state.json` to return `(all_files, changed_files, deleted_files, current_state)`.
* Atomically writes and loads `index_state.json` via temporary file replacement.

#### `src/indexing/chunking.py`
* Syntax-aware chunking returning `(start_char, end_char, chunk_text)` spans bounded by `max_chunk_size` and `chunk_overlap`:
  - `chunk_markdown()`: Splits `.md` / `.rst` files on fence-safe `#` / `##` / `###` heading boundaries and merges tiny leading heading-only sections (`< 200` chars) into the following chunk.
  - `chunk_python()`: Splits `.py` files on `class` / `def` / `async def` boundaries.
  - `chunk_fallback()`: Paragraph/line-boundary chunking for all other allowed extensions.

#### `src/indexing/tokenizer.py`
* Code-aware, multilingual `tokenize()` pipeline:
  - Performs `NFKD` Unicode normalization and strips diacritics.
  - Preserves verbatim identifiers (`snake_case`, `camelCase`) alongside split sub-tokens (`JSONParser` → `jsonparser`, `json`, `parser`; `myVariableName` → `myvariablename`, `my`, `variable`, `name`; `version2Parser` → `version2`, `parser`).
  - Joins hyphenated alphanumeric tokens (e.g., `GPT-2` → `gpt2`).
  - Applies `_light_stem()` (plural `-s` stripping, `-ing`/`-ed` stripping, trailing double-consonant collapsing) and filters module-level English stopwords.

#### `src/indexing/idf.py`
* `BM25Index` storing `doc_lengths`, `inverted_index`, `chunk_metadata`, `idf`, `avgdl`, and a per-instance `path_token_cache` (not serialized).
* Supports incremental `add_chunk()` and `remove_file()` updates plus `finalize()` to recompute `avgdl` and BM25 IDF values (`log((N - df + 0.5) / (df + 0.5) + 1.0)`).
* Serializes compact `bm25_index.json` (`save()`) and validates on `load()` via `IndexSchema` with `IndexCorruptionError` guards.

#### `src/indexing/indexer.py`
* `build_index()` orchestrates traversal, syntax-aware chunking, context header injection (`File:`, `Section:`, `Symbol:`), tokenization, and incremental BM25/IDF updates with `tqdm` progress bars.
* Validates `config_sig` (`"{max_chunk_size}:{chunk_overlap}"`) to decide between incremental update and full rebuild.
* Pre-warms `bm25_index.pkl` + `bm25_index.sig` via `IndexCache` at the end of indexing so cold-start searches skip JSON parsing.
* Optionally builds or incrementally updates `VectorIndex` when `semantic=True`.

#### `src/indexing/vector_index.py`
* `SemanticEmbedder`: CPU/auto-device encoder for `sentence-transformers/all-MiniLM-L6-v2` with batch size `32`, max sequence length `256`, attention-masked `_mean_pool()`, and L2 unit normalization.
* `VectorIndex`: Dense `float32` embedding matrix (`vector_embeddings.npy`) aligned by `chunk_id` (`vector_metadata.json`), supporting `add_chunks()`, `remove_file()`, `search()` via dot-product cosine similarity, `save()`, and `load()`.

---

### Retrieval (`src/retrieval/`)

#### `src/retrieval/search.py`
* `search_bm25()`: Computes BM25 scores over `inverted_index` with `k1` and `b` clamping and `safe_avgdl = max(avgdl, 1.0)`.
* Applies query-coverage multiplier (`1.0 + 0.30 * coverage`), IDF-weighted path/stem/directory-token boosts (cached on `index.path_token_cache`), soft downweighting for `/tests/`, `.buildkite/`, and `examples/`, and natural-language vs. code-identifier intent weighting (`_has_code_identifier()`).

#### `src/retrieval/hybrid.py`
* `search_hybrid()`: Combines BM25 lexical scores and dense vector similarity using either:
  - `"blend"` (default): Rerank-first pooling (`pool_k = max(k * 5, 50)`), min-max normalizing both BM25 and cosine scores across the candidate pool to `[0, 1]`, and linearly blending (`0.75 * lexical + 0.25 * semantic`).
  - `"rrf"`: `reciprocal_rank_fusion()` over independent lexical and semantic top-`pool_k` lists.

#### `src/retrieval/reranker.py`
* `CrossEncoderReranker`: Lazy-loaded second-stage reranker using `cross-encoder/ms-marco-MiniLM-L-6-v2` to jointly score `(query, chunk)` pairs (disabled by default via `"rerank": false` after empirical CPU latency and code-recall regression benchmarks).

#### `src/retrieval/query_expansion.py`
* `QueryExpander`: Appends non-duplicate domain synonyms/abbreviations (e.g., `oai` → `openai`, `tp` → `tensor parallel`, `kv` → `key value cache`) when `expand=True`.

#### `src/retrieval/cache.py`
* `IndexCache`: Two-tier BM25 index loader (in-memory + fingerprint-validated `bm25_index.pkl` / `bm25_index.sig`, falling back to `bm25_index.json`).
* `QueryCache`: Bounded JSON cache (`query_cache.json`) keyed by SHA-256 hash of `(query, k, hybrid, expand, k1, b, index_sig)`.

---

### Answer Generation (`src/generation/`)

#### `src/generation/prompts.py`
* `build_context_string()`: Reads raw source spans from disk, skips missing/binary/ghost-edited spans (`ContextBuildError` if all spans are invalid), and enforces `max_context_chars`.
* `format_rag_prompt()`: Wraps system grounding instructions, retrieved context, and user question into chat messages.

#### `src/generation/registry.py`
* `LLMRegistry`: Lazily instantiates, caches, and cascades across backends (`gemini-3.8-flash` → `gemini-3.6-flash` → `gemini-3.5-flash-lite` → `local`) via `generate_with_fallback()`.

#### `src/generation/generator.py`
* `LocalGenerator`: Loads `Qwen/Qwen3-0.6B` using `HF_HOME` cache, formats prompts with the tokenizer chat template, strips `<think>...</think>` blocks when `verbose=False`, and guards against unclosed `<think>` truncation at `max_new_tokens`.

#### `src/generation/gemini_generator.py`
* `GeminiGenerator`: Calls the `google-genai` SDK using `GEMINI_API_KEY` (from environment or `.env`) with retry/backoff on transient `429`/`503` errors and `ThinkingLevel.LOW`.

---

### Web API & UI (`src/api/`)

#### `src/api/server.py`
* `RAGService` & `create_app()`: FastAPI application factory (zero global state) serving `GET /`, `GET /health`, `GET /models`, `POST /search`, and `POST /answer`.
* Validates `k >= 1` via Pydantic (`SearchRequest`, `AnswerRequest`) and guards `_run_retrieval()` against `top_k <= 0` before loading indexes.

#### `src/api/static/index.html`
* Single-page responsive web UI with search/answer modes, model/scope/top-k selectors, local query history drawer, and client-side `k <= 0` validation.

---

### CLI & Batch Execution (`src/main.py`, `src/dataset_runner.py`)

#### `src/main.py`
* `Fire_CLI`: Exposes `index`, `search`, `search_dataset`, `answer`, `answer_dataset`, and `serve` via Python Fire, wrapped in a top-level `CLIError` / `KeyboardInterrupt` boundary (no raw tracebacks).
* Lazy-imports `torch`/`transformers`-dependent modules (`vector_index`, `hybrid`, `reranker`, `query_expansion`, `registry`) only when enabled.
* `_validate_k()` warns on `stderr` and aborts immediately when `k <= 0` before loading indexes, launching retrieval, or loading LLM weights.

#### `src/dataset_runner.py`
* `run_search_dataset()` and `run_answer_dataset()`: Batch-process `RagDataset` and `StudentSearchResults` JSON files with Pydantic validation, early `top_k <= 0` rejection, and `tqdm` progress tracking.

---

## Architecture
* **CLI entry point** (`src/main.py`) enables indexing, single/batch searching, single/batch grounded answering, and launching the web server.
* **Web UI entry point** (`src/api/server.py`) deployed via FastAPI/Uvicorn serves responsive web-based search and grounded answering with clear loading/error states.
* **Indexing pipeline** (`src/indexing/`) performs corpus scanning, syntax-aware chunking, Unicode/code-aware tokenization, Inverse Document Frequency (IDF) calculation, and optional dense vector embedding.
* **Retrieval** (`src/retrieval/`) executes BM25 scoring with optional rerank-first hybrid blending, reciprocal rank fusion, query expansion, cross-encoder reranking, and two-tier index/query caching.
* **Answering** (`src/generation/`) builds character-bounded context windows and routes prompts across a multi-tier Gemini cascade (`gemini-3.8-flash` -> `gemini-3.6-flash` -> `gemini-3.5-flash-lite`) with offline fallback to local `Qwen/Qwen3-0.6B`.



## Performance

### Public Dataset

Public dataset adjusted performance for higher doc recall precision on recall@1 and 3 to meet evaluation requirements:

🎯 Evaluation Results
========================================
📊 Questions evaluated: 100
📈 Recall@1: 0.680 (68.0%)
📈 Recall@3: 0.840 (84.0%)
📈 Recall@5: 0.850 (85.0%)
📈 Recall@10: 0.900 (90.0%)
{'recall@1': 0.68, 'recall@3': 0.84, 'recall@5': 0.85, 'recall@10': 0.9}
denis@debian:~/PROJECTS/ML04/RAG/student$ ./moulinette-ubuntu evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_code_public.json \
  data/datasets/AnsweredQuestions/dataset_code_public.json \
  --k=10 --max_context_length=2000
Student data is valid: True
Total number of questions: 99
Total number of questions with sources: 99
Total number of questions with student sources: 99

🎯 Evaluation Results
========================================
📊 Questions evaluated: 99
📈 Recall@1: 0.556 (55.6%)
📈 Recall@3: 0.697 (69.7%)
📈 Recall@5: 0.798 (79.8%)
📈 Recall@10: 0.848 (84.8%)



### Private dataset performance

--- Test 3/4: Docs Recall@5 (threshold: 0.80) ---
  Evaluating: /home/denis/PROJECTS/ML04/RAG/evaluations/retrieval/2026-12-03_12-08-54/search_results/dataset_docs_private.json
Student data is valid: True
Total number of questions: 100
Total number of questions with sources: 100
Total number of questions with student sources: 100

🎯 Evaluation Results
========================================
📊 Questions evaluated: 100
📈 Recall@1: 0.610 (61.0%)
📈 Recall@3: 0.770 (77.0%)
📈 Recall@5: 0.840 (84.0%)
📈 Recall@10: 0.890 (89.0%)
{'recall@1': 0.61, 'recall@3': 0.77, 'recall@5': 0.84, 'recall@10': 0.89}
PASS: Recall@5 = 0.840 >= 0.8
True
PASSED: Docs Recall@5 meets threshold

--- Test 4/4: Code Recall@5 (threshold: 0.50) ---
  Evaluating: /home/denis/PROJECTS/ML04/RAG/evaluations/retrieval/2026-12-03_12-08-54/search_results/dataset_code_private.json
Student data is valid: True
Total number of questions: 100
Total number of questions with sources: 100
Total number of questions with student sources: 100

🎯 Evaluation Results
========================================
📊 Questions evaluated: 100
📈 Recall@1: 0.510 (51.0%)
📈 Recall@3: 0.690 (69.0%)
📈 Recall@5: 0.750 (75.0%)
📈 Recall@10: 0.780 (78.0%)
{'recall@1': 0.51, 'recall@3': 0.69, 'recall@5': 0.75, 'recall@10': 0.78}
PASS: Recall@5 = 0.750 >= 0.5
True
PASSED: Code Recall@5 meets threshold



## Questions

### "What happens if chunks are too small? Too large?"
* **Too small:** Each chunk loses surrounding context, splits functions or explanations in half, and creates lots of tiny fragments (like orphaned headings). Both BM25 and the LLM miss the bigger picture because the answer is scattered across multiple pieces.
* **Too large:** Relevant sentences get diluted by unrelated text in the same chunk, which hurts BM25 length normalization and cosine precision. Worse, large chunks quickly eat up `max_context_chars` (`4000`) and `moulinette`'s `--max_context_length=2000`, leaving room for only 1–2 chunks in the prompt.
* **Our sweet spot:** `max_chunk_size=2000` with `chunk_overlap=200` on syntax boundaries (Markdown headings, Python `class`/`def`).

---

### Explain the program operation from the beginning till the end and scoring after running:
`uv run python -m src search "How to configure OpenAI server?" --k 10`

1. **CLI Startup & Validation (`src/__main__.py` → `src/main.py`):**
   `Fire_CLI` loads `config.json` via `ConfigManager`, validates that the query is non-empty (`_validate_query`), checks `--k 10` (`_validate_k` > 0), resolves `index_dir` (`data/processed/`), and reads `hybrid`, `expand`, and `rerank` flags (all `false` by default).
2. **Index Loading (`src/retrieval/cache.py`):**
   `_load_index_safely` checks `bm25_index.json`'s `mtime_ns:size` fingerprint against `bm25_index.sig`. Since it matches, it loads the pre-warmed `bm25_index.pkl` directly in milliseconds instead of re-parsing JSON.
3. **Query Tokenization & Cache Check (`src/indexing/tokenizer.py`, `src/retrieval/cache.py`):**
   The query is tokenized into `["how", "configur", "openai", "server"]` (after lowercasing, stemming, and stopword removal). `QueryCache` hashes `(query, k=10, hybrid, expand, k1=1.5, b=0.65, index_sig)` and checks `query_cache.json`. On a cache hit, it returns saved results immediately.
4. **BM25 Scoring & Ranking (`src/retrieval/search.py`):**
   On a cache miss, `search_bm25` looks up postings for each token in `inverted_index` and computes:
   $$\text{BM25}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{\text{tf}_{t,d} \cdot (k_1 + 1)}{\text{tf}_{t,d} + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$
   Then it applies our ranking refinements:
   - **Coverage boost:** `1.0 + 0.30 * coverage` rewards chunks matching multiple distinct query terms (`openai` + `server` + `configur`).
   - **Path/stem boost:** IDF-weighted boost when query terms match the filename stem or directory path (using `index.path_token_cache`).
   - **Intent & path weighting:** Because `"How to configure OpenAI server?"` has no code identifiers (`_has_code_identifier` is `False`), it's treated as a natural-language docs query—boosting `docs/` / `.md` files and softly downweighting `/tests/`, `.buildkite/`, and `examples/`.
5. **Output:**
   Results are sorted descending, sliced to the top 10, saved to `query_cache.json`, checked for missing source files on disk, and printed as `[1] Score: ... | File: ... (start-end)`.

---

### Concisely explain the following questions:

#### 1. "What is Retrieval-Augmented Generation (RAG) and why is it useful?"
RAG combines a **retriever** (which finds relevant chunks from an external corpus at query time) with an **LLM generator** (which reads those chunks to write an answer). It's useful because it grounds the model in up-to-date, domain-specific, or private data (like vLLM v0.10.1 docs/code) without expensive fine-tuning, reduces hallucinations, and lets you cite exact source files.

#### 2. "Walk me through your complete RAG pipeline, from raw documents to a generated answer."
1. **Ingest (`index`):** Traverse the repo (`traversal.py`), split `.md`/`.rst`/`.py`/other files on syntax boundaries (`chunking.py`), prepend `File:`/`Section:`/`Symbol:` headers, tokenize with code-aware splitting/stemming (`tokenizer.py`), build `BM25Index` (`idf.py`) + pre-warm `bm25_index.pkl`, and optionally encode `all-MiniLM-L6-v2` embeddings (`vector_index.py`).
2. **Retrieve (`search`):** Load `BM25Index` via `IndexCache`, score with BM25 + path/intent boosts (`search.py`), optionally blend with dense vector cosine scores (`hybrid.py`) or cross-encoder rerank (`reranker.py`), and return the top-$k$ `(chunk_id, score)` spans.
3. **Generate (`answer`):** Read the raw text spans from disk (`prompts.py`) up to `max_context_chars`, format the grounded system + user prompt, and send it through `LLMRegistry` (`registry.py`)—trying Gemini tiers if configured or falling back to local `Qwen/Qwen3-0.6B` (`generator.py`), stripping `<think>` tags before printing the final answer.

#### 3. "What is the difference between TF-IDF and BM25 as retrieval methods?"
* **TF-IDF** multiplies raw (or log) term frequency by inverse document frequency, so a word repeated 50 times in a huge file can score 50× higher and drown out concise, relevant docs.
* **BM25** improves on TF-IDF in two ways:
  1. **Term-frequency saturation ($k_1$):** Repeated occurrences of the same word give diminishing returns instead of growing linearly.
  2. **Document-length normalization ($b$):** Penalizes long chunks relative to the corpus average length (`avgdl`), preventing long `.py` files or `README.md` from automatically beating short, targeted doc pages.

#### 4. "What implementation choices did you make and why? What trade-offs did you consider?"
* **BM25 default (`hybrid=False`, `rerank=False`):** Pure BM25 with code-aware tokenization + path/intent weighting hits **84% Docs / 75% Code Recall@5** in `< 2s` per 100 queries, whereas loading `torch`/embeddings/cross-encoder adds cold-start and CPU latency (and cross-encoder hurt Code `Recall@1`).
* **Rerank-first hybrid blending (`0.75` lexical / `0.25` semantic) over RRF:** Pooling top-50 BM25 hits and min-max normalizing both scores outperformed parallel RRF in recall tests.
* **Lazy imports & pickle pre-warming:** Deferring `torch`/`transformers` imports and writing `bm25_index.pkl` during `index` cut CLI cold-start overhead dramatically.
* **Qwen3-0.6B local fallback + `max_new_tokens=1024`:** Keeps the pipeline 100% offline-capable while giving Qwen3 enough token budget to finish `<think>` reasoning without truncating the final answer.

#### 5. "If you had more time, what would you improve in your system?"
* **AST-based Python chunking:** Replace regex `class`/`def` splitting with Python `ast` parsing so nested methods, decorators, and docstrings stay cleanly grouped.
* **Quantized/faster local LLM or `enable_thinking=False` toggle:** Cut local CPU `answer` latency while keeping answer quality high.
* **Automated test suite (`pytest`):** Add unit and regression tests for tokenizer edge cases, `k <= 0` guards, cache invalidation, and recall thresholds.

#### 6. What happens in the following process, explain the following output line by line concisely:
`uv run python -m src index -s=True`
* `Traversing: 100%|...| 2621/2621 [00:00<00:00, 3123.57file/s]` — `traversal.py` recursively scanned the corpus, matched 2,621 files with allowed extensions, and MD5-hashed them in `< 1s`.
* `Chunking: 100%|...| 2621/2621 [00:01<00:00, 1541.39file/s]` — `indexer.py` + `chunking.py` split those 2,621 files on syntax boundaries into 16,794 chunks with context headers in ~1s.
* `Tokenizing: 100%|...| 16794/16794 [01:21<00:00, 205.83chunk/s]` — `idf.py` + `tokenizer.py` normalized, split, and stemmed all 16,794 chunks to build `inverted_index`, `doc_lengths`, and `idf` in 1m 21s.
* `Loading weights: 100%|...| 103/103 [00:00<00:00, 1955.77it/s]` — Because `-s=True` (`--semantic=True`) was passed, `vector_index.py` loaded the 103 weight tensors of `all-MiniLM-L6-v2` from the local HuggingFace cache.
* `Embedding: 100%|...| 525/525 [20:44<00:00, 2.37s/batch]` — `SemanticEmbedder.encode()` ran CPU forward passes over 525 batches of 32 chunks (`525 * 32 ≈ 16,794`), mean-pooled and L2-normalized them into `vector_embeddings.npy` in 20m 44s.
* `Ingestion complete! Indexed 16794 chunks under data/processed` — Saved `bm25_index.json`, pre-warmed `bm25_index.pkl` + `bm25_index.sig`, `index_state.json`, `vector_embeddings.npy`, and `vector_metadata.json` to `data/processed/`.





## Evaluation Module
`evaluator.py`

Typical production span-matching thresholds are:

0.05 is unusually lenient and mainly useful for exploratory debugging.
0.30–0.50 is a reasonable starting range.
0.50 is often the conventional default.
0.80 is suitable when spans must align closely.
1.00 requires identical start/end offsets and is often too strict for independently chunked systems.


iou_threshould means intersection over union value and should be greater than 0 (intersection > 0). That prevents threshold 0.0 from matching disjoint spans.


**Recall@k counts matched ground-truth sources**.

```text
Recall@k =
  number of unique ground-truth sources matched by the top-k predictions
  /
  total number of ground-truth sources
```

*total number of ground-truth sources* - these sources are correct text intervals chosen for matching as the correct sources of truth.

*number of unique ground-truth sources matched by the top-k predictions* - these are chunks retrieved by the program.


### Retrieval side

1. The corpus is divided into character-bounded chunks.
2. Default chunk size is `2000` characters with `200` characters of overlap.
3. Chunks are stored and indexed as documents for BM25.
4. The query is tokenized and for each token BM25 assigns each chunk a score using:
   - term frequency
   - inverse document frequency
   - term-frequency saturation `k1`
   - document-length normalization `b`
5. Results are ranked by score and the top-$k$ chunks are returned.
6. Hybrid retrieval can rerank this pool using cosine similarity or a cross-encoder, but it does not change what the evaluator means by recall.

### Evaluation side

For each predefined ground-truth source, the evaluator compares it with every retrieved chunk among the top-$k$:

```text
             intersection
IoU = -------------------------
      union
      (ground-truth length
    + retrieved-chunk length
    - intersection)
```

With `iou_threshold=0.05`, a ground-truth/retrieved pair counts as matching when:

```text
IoU >= 0.05
```

Thus, 5% means 5% of their **union**, not 5% of the ground-truth chunk.

```text
GT:       [10,20)
Retrieved:[10,30)

Intersection = 10
Union        = 20
IoU          = 10 / 20 = 0.50
```

A prediction counts as valid once; each ground-truth source is counted at most once:

```text
Top-k retrieved:
  chunk A matches GT **source 1**
  chunk B matches GT **source 1**
  chunk C matches GT **source 2**
```

Matches:

```text
GT source 1 = hit
GT source 2 = hit
Recall = 2 / 2 = 1.0
```

Do not count chunk B as another hit: it matches the same GT source.

### Complete Recall@k example

Suppose a question has two ground-truth sources:

```text
GT sources: 2
Top-5 predictions:
  Prediction 1 → matches GT source 1
  Prediction 2 → no match
  Prediction 3 → matches GT source 2
  Prediction 4 → no match
  Prediction 5 → no match
```

Then:

```text
matched ground-truth sources = 2
total ground-truth sources    = 2
Recall@5                     = 2 / 2 = 1.0
```

If only the first source matches:

```text
Recall@5 = 1 / 2 = 0.5
```

Finally, missing questions receive zero recall, and the evaluator averages every question's recall to produce the reported dataset-level value.


In sum:

1. **BM25, cosine similarity, or reranking** rank chunks and retrieve the top-$k$ candidates.
2. **IoU matching** independently tests whether those candidates overlap predefined ground-truth spans enough to count.
3. `iou_threshold` decides whether an individual retrieved chunk counts as a matching span.
4. **Unique ground-truth span coverage** determines Recall@k.

```text
Recall@k =
  unique ground-truth spans matched by top-k chunks
  ─────────────────────────────────────────────
  total ground-truth spans
```

At `k = 5`, ten retrieved results would be needed to report Recall@10—but in practice, the first five are compared when calculating Recall@5.

The retrieved ranking determines where ground-truth matches appear:

- `Recall@1`: at least one ground-truth span is matched by the first chunk.
- `Recall@5`: at least some of the ground-truth spans are matched among the first five chunks.
- `Recall@10`: matching is still possible across the first ten chunks.

More candidates increase the chance that all ground-truth spans are represented, but extra candidates do not count twice.

One correction: matching candidates are not guaranteed to contain exactly the ground-truth information. The `IoU` criterion treats a retrieved chunk as a **span-level proxy** for relevance; it only confirms sufficient character-span overlap. Semantic content outside that overlap or irrelevance within the overlapping chunk is not measured.

Using a larger threshold is stricter:

- `0.05`: overlap ≥5% of the union
- `0.50`: overlap ≥50% of the union
- `1.00`: identical spans

Thus, BM25/cosine/reranking controls retrieval ranking, while IoU controls ground-truth matching and Recall@k measures how many distinct ground-truth spans are covered.



== evalutator
== evaluator testing
!!! add into config.json and config.py iou_threshold default value and connect it with evaluate() in main.py
== turn off model thinking
== test model without thinking
== README update
!!! Project image
!!! Project post
!!! Linkedin post



---

### 1. Normal Cases

1. **Standard evaluation on docs & code datasets** (default cutoffs `1, 3, 5, 10` bounded by `student_results.k`):
   ```bash
   uv run python -m src evaluate \
     --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
     --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
    ```

#### Test results on dataset_docs_public with different iou_thresholds
Test results on dataset_docs_public with iou_threshold >= 0.05
Recall@1: 0.690  Recall@3: 0.840  Recall@5: 0.850  Recall@10: 0.910

Test results on dataset_docs_public with iou_threshold >= 0.50
Recall@1: 0.520  Recall@3: 0.640  Recall@5: 0.680  Recall@10: 0.700

Test results on dataset_docs_public with iou_threshold >= 0.80
Recall@1: 0.410  Recall@3: 0.510  Recall@5: 0.530  Recall@10: 0.540

    ```bash
   uv run python -m src evaluate \
     --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_code_public.json \
     --dataset_path data/datasets/AnsweredQuestions/dataset_code_public.json
   ```


#### Test results on dataset_codes_public with different iou_thresholds
Test results on dataset_code_public with iou_threshold >= 0.05
Recall@1: 0.556  Recall@3: 0.727  Recall@5: 0.818  Recall@10: 0.869

Test results on dataset_code_public with iou_threshold >= 0.50
Recall@1: 0.212  Recall@3: 0.263  Recall@5: 0.273  Recall@10: 0.293

Test results on dataset_code_public with iou_threshold >= 0.80
Recall@1: 0.010  Recall@3: 0.020  Recall@5: 0.020  Recall@10: 0.030


2. **Custom `--k` cutoff** (e.g., `--k 5` or a non-standard `--k 7` to verify `_resolve_cutoffs` includes `7`):
   ```bash
   uv run python -m src evaluate \
     --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
     --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json \
     --k 5
   ```
3. **Custom `--iou_threshold`** (e.g., `--iou_threshold 0.5` should lower or equal the recall compared to `0.05`; `--iou_threshold 0.0` matches any overlap on the same `file_path`):
   ```bash
   uv run python -m src evaluate \
     --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
     --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json \
     --iou_threshold 0.5
   ```
4. **Unit checks for `compute_span_iou`** (same file partial overlap, exact match = `1.0`, different file = `0.0`, disjoint spans = `0.0`):
   ```bash
   uv run python -c "
   from src.evaluator import compute_span_iou
   from src.models import MinimalSource
   a = MinimalSource(file_path='a.py', first_character_index=0, last_character_index=100)
   b = MinimalSource(file_path='a.py', first_character_index=50, last_character_index=150)
   c = MinimalSource(file_path='b.py', first_character_index=0, last_character_index=100)
   assert compute_span_iou(a, a) == 1.0
   assert abs(compute_span_iou(a, b) - (50 / 150)) < 1e-9
   assert compute_span_iou(a, c) == 0.0
   print('compute_span_iou normal cases passed')
   "
   ```

---

### 2. Edge & Degenerate Cases

All CLI edge cases should exit cleanly with a `Warning:` or `Error:` message and **never** print an unhandled Python traceback:

| Case | How to Trigger | Expected Behavior |
| :--- | :--- | :--- |
| **Missing required args** | `uv run python -m src evaluate` | `Error: 'student_search_results_path' is required.` (exit `1`) |
| **Non-existent file** | `--student_search_results_path missing.json` | `Error: Search results file 'missing.json' not found.` (exit `1`) |
| **Directory instead of file** | `--dataset_path data/datasets/` | `Error: Dataset file 'data/datasets' not found.` (exit `1`) |
| **Empty path string** | `--dataset_path ""` | `Error: 'dataset_path' cannot be empty.` (exit `1`) |
| **`k = 0` or negative `k`** | `--k 0` or `--k -3` | `Warning: 'k' must be > 0 ... aborting retrieval.` (exit `0`) |
| **Non-integer `k`** | `--k abc` | `Warning: 'k' must be an integer. Using default (...).` and continues |
| **Invalid `iou_threshold`** | `--iou_threshold 1.5` or `--iou_threshold bad` | `Warning: ... Using default (0.05).` and continues |
| **Malformed JSON** | Pass `config.json` (contains `#` comments) as `--student_search_results_path` | `Error: Malformed JSON in Search results ...` (exit `1`) |
| **Wrong JSON schema** | Pass an `AnsweredQuestions` file as `--student_search_results_path` | `Error: Invalid StudentSearchResults format: ...` (exit `1`) |
| **Dataset without `sources`** | Pass `data/datasets/UnansweredQuestions/dataset_docs_public.json` as `--dataset_path` | `Error: Dataset contains no ground-truth 'sources' to evaluate against.` (exit `1`) |
| **Mismatched `question_id`s** | Pass `dataset_docs_public.json` results against `dataset_code_public.json` ground truth | `Warning: 99 of 99 ground-truth questions were not found in search results.` and `Recall@k: 0.000` |
| **Zero-length / inverted spans** | `first_character_index >= last_character_index` in `compute_span_iou` | Returns `0.0` without `ZeroDivisionError` |
| **Empty `sources` in a question** | Ground-truth `AnsweredQuestion` with `sources: []` | Question skipped with warning; if all are empty, raises `CLIError` instead of dividing by zero |

---

### 3. Static Verification

After any edits, run the project's lint and type-check suite:
```bash
make lint
```



!!!

Analyzed SKILL.md:L1-65
Analyzed app.md:L1-85
Analyzed ide.md:L1-76
Searched antigravity.google for Antigravity 2.0 layout file explorer editor pane IDE
Searched antigravity.google for "Antigravity IDE" vs "Antigravity" download OR switch layout

You are currently using **Antigravity 2.0 (the standalone desktop app)**, which is an agent-first workspace (`New Conversation`, `Automations`, `Customizations` on the left and the chat canvas in the middle). It cannot be rearranged into a full VS Code-style 3-pane code editor.

To get the **File Explorer (left) + Editor (middle) + Chat (right)** layout:

1. **Use Antigravity IDE or the VS Code Extension**
   - **Antigravity IDE** (built on VS Code) and the **Antigravity IDE Extensions** (for VS Code, JetBrains, etc.) provide the traditional workbench layout with a file tree on the left, file editor in the middle, and the Antigravity sidebar chat on the right.
   - Both share the same underlying agentic capabilities and `.agents/` workspace customizations, and can be downloaded from https://antigravity.google/.

2. **Optional check inside the Antigravity 2.0 app**
   - If you stay in the desktop app and notice code diffs or developer panels are missing, open **Settings** (`Ctrl+,` on Linux/Windows or `Cmd+,` on macOS) → **General** → **Interface Layout** and ensure it is set to **Software Engineering** (rather than **Knowledge Work**, on v2.30.0+ with personal Google Accounts).
