# Eval 1 Fixes
Analyzing Subject1.txt:L1-300
Analyzing Eval1_notes.md:L1-300
Errored list workspace files
Errored list RAG directory
Analyzing Subject1.txt:L1-300
Analyzed Subject1.txt:L1-300
Analyzing Eval1_notes.md:L1-300
Analyzed Eval1_notes.md:L1-278
Analyzed Subject1.txt:L301-599
Analyzed pyproject.toml:L1-51
Analyzed Makefile:L1-81
Analyzed __main__.py:L1-6
Analyzed __init__.py
Analyzing cli.py:L1-200
Analyzed main.py:L1-200
Analyzed config.json:L1-58
Analyzed main.py:L400-650
Analyzed main.py:L651-916
Analyzed dataset_runner.py:L1-250
Analyzed tokenizer.py:L1-243
Analyzed idf.py:L1-293
Analyzed indexer.py:L1-300
Analyzed search.py:L1-250
Analyzed chunking.py:L1-250
Analyzed traversal.py:L1-194
Analyzed main.py:L200-400
Analyzed cache.py:L1-218
Analyzed chunking.py:L251-413
Analyzed vector_index.py:L1-45
Analyzed reranker.py:L1-45

No code was modified. Below is an analysis of the bottlenecks causing the **200s** retrieval runtime (Test 2/4) and the **0.790** Docs Recall@5 (Test 3/4) in mandatory BM25-only mode (`semantic=false`, `hybrid=false`, `expand=false`, `rerank=false` in [config.json](file:///home/denis/PROJECTS/ML04/RAG/student/config.json#L34-L37)).

---

### 1. Cold Start & Retrieval Throughput Fixes (200s → well under 90s)

1. **Eliminate `tokenize(Path(file_path).stem)` inside the per-hit loop in `search_bm25`** ([search.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/retrieval/search.py#L103-L126))
   - Currently, for **every** chunk in `scores` (often thousands–tens of thousands of chunks per query), `search_bm25` runs `Path(file_path).stem` and `tokenize(...)` from scratch. Across 200 queries, this executes `regex.sub`, `unicodedata.normalize`, and `_get_stopwords()` millions of times.
   - **Fix:** Precompute `stem_tokens` once per unique `file_path` (either when loading/building `BM25Index` or in a small memoized dict `stem_cache[file_path]`), and move `_get_stopwords()` ([tokenizer.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/indexing/tokenizer.py#L34-L50)) to a module-level `frozenset` constant instead of rebuilding it on every `tokenize()` call.

2. **Lazy-import `torch` and `transformers` in CLI and dataset runner** ([main.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/main.py#L59-L66), [dataset_runner.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/dataset_runner.py#L24-L29))
   - Both files eagerly import `SemanticEmbedder` / `VectorIndex` ([vector_index.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/indexing/vector_index.py#L12-L14)) and `CrossEncoderReranker` ([reranker.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/retrieval/reranker.py#L8-L12)) at module top level.
   - Every `uv run python -m src search_dataset ...` invocation pays the full cold-start import cost of `torch` and `transformers` even when `hybrid=False` and `rerank=False`.
   - **Fix:** Defer importing `vector_index`, `hybrid`, and `reranker` inside `if use_hybrid:` / `if use_rerank:` (and `if build_semantic:` in [indexer.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/indexing/indexer.py#L25-L29)).

3. **Pre-warm `bm25_index.pkl` during `index` and compact `bm25_index.json`** ([idf.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/indexing/idf.py#L180-L183), [cache.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/retrieval/cache.py#L51-L76))
   - `BM25Index.save()` writes `bm25_index.json` with `indent=4`, inflating file size and parse time.
   - `build_index()` does not write `bm25_index.pkl` / `bm25_index.sig`, so the first `search_dataset` cold start must parse the large indented JSON and run Pydantic `IndexSchema(**raw_data)` validation across every term and posting before creating the pickle cache.
   - **Fix:** Save compact JSON (no `indent=4`) and write `bm25_index.pkl` + `bm25_index.sig` at the end of `build_index()` so the very first `search_dataset` loads directly from pickle.

---

### 2. Docs Recall@5 Fixes (0.790 → ≥0.80+ in Mandatory Mode)

Inspecting all 21 misses in [Eval1_notes.md](file:///home/denis/PROJECTS/ML04/RAG/student/Notes/Eval1_notes.md#L110-L278) reveals four specific failure modes:

#### A. Code, examples, and CI scripts outranking `docs/` on documentation queries (12 of 21 misses)
In misses #1, #2, #3, #8, #9, #10, #11, #13, #15, #17, #18, #19, the ground-truth file is under `docs/`, while the top-5 results are dominated by `.py` files (`vllm/entrypoints/...`, `vllm/model_executor/...`, `examples/online_serving/...`) or `.buildkite/` scripts.
- **Why it happens:**
  - `search_bm25` ([search.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/retrieval/search.py#L118-L121)) only penalizes `/tests/` (`*= 0.65`). It does not down-weight `.buildkite/`, `examples/`, or `benchmarks/`, and gives no prose/doc preference when a query is phrased as a natural-language documentation question (no code identifiers like `snake_case`/`camelCase`).
  - Filename-stem boosting ([search.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/retrieval/search.py#L126-L149)) gives the exact same stem boost to `vllm/entrypoints/cli/serve.py` and `docs/cli/serve.md` because both have `Path(file_path).stem == "serve"`.
- **Fixes:**
  1. **Query-intent aware weighting:** When the raw query contains no code identifiers (`_` or `camelCase`) and no explicit code/example keywords, apply a mild boost to `.md` / `docs/` chunks (e.g., `1.15x–1.25x`) and/or a mild penalty to `.buildkite/` and `examples/` (similar to the existing `/tests/` penalty).
  2. **Deduplicate or cap chunks per file in top-k / diversify file types:** In misses #7, #8, #17, #18, 3–4 of the top-5 slots are occupied by different chunks of the *same* `.py` or `.md` file, pushing the target file just outside top-5. Note that Recall@10 is already **0.850** vs Recall@5 **0.790**, meaning the right doc is often sitting at ranks 6–10.

#### B. Ultra-short Markdown files and directory-path tokens (Misses #2, #3, #5, #9, #10, #19)
Several missed truths are tiny Markdown pages where the relevant terms are in the **directory path** rather than just the filename stem:
- `docs/models/hardware_supported_models/tpu.md` (`0-5` chars)
- `docs/cli/chat.md` (`0-55`), `docs/cli/serve.md` (`0-115`), `docs/cli/run-batch.md` (`0-123`), `docs/cli/bench/latency.md` (`0-131`), `docs/cli/bench/throughput.md` (`0-137`)
- **Fixes:**
  1. In `search_bm25` ([search.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/retrieval/search.py#L126-L149)), include **path-segment tokens** (e.g., `docs`, `cli`, `bench`, `hardware`, `supported`, `models`) with a smaller weight alongside `Path(file_path).stem`, not just the final filename stem.
  2. In `config.json`, `bm25_b` is `0.45`. Raising `bm25_b` slightly (e.g., toward `0.60–0.75`) or reducing the doubled header padding in `_extract_context_header` ([indexer.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/indexing/indexer.py#L100-L101)) for ultra-short docs prevents long `README.md` / `.py` files from drowning out 50–130 char doc pages.

#### C. Zero overlap / unmerged tiny heading chunks in `chunk_markdown` (Misses #7, #16, #20)
- **Miss #20 (Q98):** Truth is `docs/serving/openai_compatible_server.md (3936-3958)` (22 chars — just the heading/anchor), while TOP 1 is `(3960-5898)` immediately after it.
- **Miss #7 (Q39):** Truth is `aws_neuron.md (596-2220)`, while TOP 1 is `(2222-3556)` and TOP 2 is `(0-595)`.
- **Why it happens:** In `chunk_markdown` ([chunking.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/indexing/chunking.py#L251-L253)), sections `<= max_size` are emitted with **zero overlap** (`(sec_start, sec_end - 1)`), and `_get_md_sections` ([chunking.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/indexing/chunking.py#L222-L227)) fails to merge a `< 200` char heading into the next section whenever the next section is `> max_size` (before sub-splitting) or when `sec_end - sections[-1][0] > max_size`.
- **Fixes:**
  1. Ensure tiny leading heading-only sections (`< 200` chars) are prepended to the first sub-chunk of the following section (respecting `max_chunk_size`), so an anchor/heading line is never orphaned in its own 22-char chunk.
  2. Add small boundary overlap between adjacent Markdown sections (or include the section's heading line inside the raw chunk span when `<= max_chunk_size`), and route `.rst` files through Markdown/section chunking rather than `chunk_fallback` ([chunking.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/indexing/chunking.py#L311-L314)).

#### D. Tokenizer stemming & compound-word gaps ([tokenizer.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/indexing/tokenizer.py#L67-L82))
- `_light_stem` uses a single `if/elif` pass: `"embeddings"` strips only `-s` → `"embedding"`, whereas `"embedding"` strips `-ing` → `"embed"`. Thus `"embeddings"` (used in Misses #11, #15) does **not** match `"embed"` or `"embedding"`.
- Similarly, `"bench"` (in `docs/cli/bench/latency.md` and `throughput.md`) does not match `"benchmark"` / `"benchmarking"` (Misses #2, #10), and `"multi-modal"` tokenizes to `["multi", "modal"]` without `"multimodal"` (Miss #18).
- **Fix:** Apply plural `-s` stripping before `-ing`/`-ed` stripping in `_light_stem` (or iteratively), and add a small domain-agnostic synonym/decompound pass for hyphenated/compound terms (e.g., joining adjacent `multi` + `modal` → `multimodal`, or normalizing `bench` ↔ `benchmark`? Careful to keep it general rather than dataset-specific).

---

### Summary Priority Order
1. **Throughput/Cold-start:** Cache `stem_tokens` per `file_path` in `search_bm25`, lazy-import `torch`/`transformers` in `main.py`/`dataset_runner.py`/`indexer.py`, and pre-warm `bm25_index.pkl` during `index`.
2. **Docs Recall@5:** Add doc/code query-intent weighting (plus `.buildkite/` / `examples/` penalty and per-file diversity), fix orphaned `< 200`-char heading chunks in `chunk_markdown`, include directory-path tokens in path boosting, and fix `_light_stem` plural+suffix chaining.








Analyzed indexer.py:L295-348
Edited tokenizer.py
Edited tokenizer.py
Edited idf.py
Edited indexer.py
Edited indexer.py
Edited indexer.py
Edited chunking.py
Edited chunking.py
Edited search.py
Edited search.py
Edited main.py
Edited main.py
Edited main.py
Edited main.py
Edited main.py
Edited dataset_runner.py
Edited dataset_runner.py
Edited dataset_runner.py
Edited dataset_runner.py

Implemented the cold-start, retrieval throughput, and Docs Recall@5 fixes while keeping `default_max_chunk_size: 2000` and `chunk_overlap: 200` unchanged in [config.json](file:///home/denis/PROJECTS/ML04/RAG/student/config.json#L22-L23), and preserving signature-based cache invalidation (`st_mtime_ns:st_size` of `bm25_index.json`). All changes are marked with `# FIX:` comments and kept within 79 characters per line.

### Summary of Changes

1. **Tokenizer & BM25 Persistence**
   - [tokenizer.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/indexing/tokenizer.py#L23-L108): Moved stopwords to a module-level `_STOPWORDS` `frozenset` so `tokenize()` no longer rebuilds it on every call, and updated `_light_stem()` to strip plural `-s` before `-ing`/`-ed` so `"embeddings"` normalizes to `"embed"` like `"embedding"`.
   - [idf.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/indexing/idf.py#L179-L185): Changed `BM25Index.save()` to write compact JSON (`separators=(",", ":")`) instead of `indent=4` to reduce file size and cold-start JSON parse time.
   - [indexer.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/indexing/indexer.py#L310-L325): Pre-warms `bm25_index.pkl` and `bm25_index.sig` via `IndexCache._save_disk_cache()` at the end of `build_index()` (so an empty `data/processed/` populated by `index` is immediately ready for fast pickle loads on the first `search_dataset`, while still invalidating automatically if `bm25_index.json` changes).

2. **Markdown Chunking**
   - [chunking.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/indexing/chunking.py#L221-L233): Merged `< 200`-character heading/anchor sections into the following section even when the combined section exceeds `max_size` (since `chunk_markdown` sub-splits oversized sections with `max_size=2000` and `overlap=200`), preventing orphaned heading-only chunks.
   - [chunking.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/indexing/chunking.py#L311-L316): Routed `.rst` files through `chunk_markdown()` alongside `.md`.

3. **Search Throughput & Docs Ranking**
   - [search.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/retrieval/search.py#L31-L70): Added `_get_path_tokens()` with `_PATH_TOKEN_CACHE` to compute filename stem and directory-path tokens once per unique `file_path` instead of re-running `tokenize(Path(file_path).stem)` for every matched chunk on every query.
   - [search.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/retrieval/search.py#L160-L237): Added `_has_code_identifier()` query-intent detection to boost `docs/` and `.md`/`.rst` chunks (`1.18x`) and penalize `.buildkite/` (`0.65x`) and `examples/` (`0.80x`) on natural-language queries; added directory-path token boosting; and applied gentle per-file diversity decay in the top candidate pool (`pool_size = max(top_k * 4, 30)`) so a single file does not occupy 4+ of the top-5 slots.

4. **Lazy ML Imports for Fast Cold Start**
   - [main.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/main.py#L50-L65), [dataset_runner.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/dataset_runner.py#L6-L31), and [indexer.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/indexing/indexer.py#L22-L25): Deferred `vector_index`, `hybrid`, `query_expansion`, and `reranker` imports (using `TYPE_CHECKING` for type annotations) so mandatory BM25-only commands (`index`, `search`, `search_dataset`) do not import `torch` or `transformers`.

### Verification Note
`run_command` could not execute in this environment because its configured working directory (`/home/denis/PROJECTS/ML04/RAG/Code_`) does not exist (the project is at `/home/denis/PROJECTS/ML04/RAG/student`). Please run `make lint` and re-run indexing + evaluation in `/home/denis/PROJECTS/ML04/RAG/student` to verify `flake8`, `mypy`, retrieval throughput, and Docs Recall@5.



Analyzed query_expansion.py:L1-72

**Yes — your hypothesis is right.** Code chunks (`.py` files in `vllm/` and `examples/`, plus `.buildkite/` scripts) are taking up the `top_k` slots and pushing the ground-truth docs into ranks 6–10 (which is why Recall@10 was `0.850` while Recall@5 was `0.790` in [Eval1_notes.md](file:///home/denis/PROJECTS/ML04/RAG/student/Notes/Eval1_notes.md#L86-L87)).

### 1. Why `expand=true` Worsened Docs Recall
In [query_expansion.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/retrieval/query_expansion.py#L13-L33), `QueryExpander` appends broad technical terms like `"api"`, `"server"`, `"cuda"`, `"device"`, `"key"`, `"value"`, `"image"`. In `search_bm25`:
- Those generic terms match **Python code files** heavily (`api_server.py`, CUDA/device code, etc.), pushing `.py` chunks higher.
- Adding extra tokens also lowers the query-term `coverage` ratio (`len(matched_terms) / num_unique_q`) for concise doc chunks that don't contain the expanded synonyms.

### 2. Critical Bug Found: Why the Docs Boost Didn't Trigger
In [search.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/retrieval/search.py#L57-L70), `_has_code_identifier(query)` checks:
```python
if any(c.isupper() for c in cleaned[1:]) and any(c.islower() for c in cleaned):
    return True
```
Because **`"vLLM"`** starts with lowercase `v` followed by uppercase `LLM` (and similarly `"HuggingFace"`, `"Qwen2.5-Omni"`), `_has_code_identifier()` returns **`True` for almost every single docs question**. That sets `is_nl_query = False` and completely disables the `docs/` boost (`1.18x`) and `.buildkite/`/`examples/` penalties!

### 3. Recommended Strategy to Raise Docs Recall@5 Above 80%

Since Code Recall@5 is already **~81%** (threshold is **50%**) while Docs Recall@5 is **~79%** (threshold is **80%**), you have plenty of headroom on code and should shift ranking toward docs on natural-language questions:

1. **Fix `_has_code_identifier()` in [search.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/retrieval/search.py#L57-L70):**
   - Treat a query as a code query only on genuine code syntax: `snake_case` (`_` between word chars), `file.py`/module paths (`/` or `.py`), `()`/`::`, or `camelCase` excluding known brand/proper-noun tokens (`vllm`, `huggingface`, `openai`, `pytorch`, `rocm`, `fp8`, hyphenated model names).

2. **Strengthen NL-query `docs/` weighting (or reserve `top_k` slots):**
   - A `1.18x` boost on `docs/` is often overcome by 2–3× higher raw BM25 term frequency in `.py` files. On NL queries (`is_nl_query=True`), increase the `docs/` / `.md` boost (e.g., `1.40x–1.50x`) and mildly attenuate implementation `.py` files (e.g., `0.80x` for `vllm/` `.py` when no code identifier is present).
   - **Even stronger guarantee:** For NL queries, ensure **source-type balance** in `top_k` (e.g., when returning `top_k=5`, guarantee that if `docs/`/`.md` chunks appear in the top-20 pool, at least 2–3 of the top-5 slots go to docs rather than letting 5 `.py` chunks fill the entire window). Code-identifier queries still get pure unrestricted ranking, keeping Code Recall@5 well above 50%.

3. **Increase `bm25_b` in [config.json](file:///home/denis/PROJECTS/ML04/RAG/student/config.json#L33):**
   - `bm25_b` is currently `0.45`. Raising it to `0.65–0.75` increases length normalization, helping short doc pages (`docs/cli/serve.md`, `chat.md`, `run-batch.md`, `latency.md`, `tpu.md`) compete against long 2000-character `.py` and `README.md` chunks.

4. **Keep `expand=false` in mandatory mode.**

If you'd like, I can implement these adjustments in `search.py` and `config.json`.





Analyzed search.py:L50-245
Analyzed config.json:L25-45
Edited search.py
Edited search.py
Edited search.py
Edited config.json

### What "NL" Means in "NL Query"
**NL** stands for **Natural Language**.
- An **NL query** is a plain-English, conceptual, or "how-to" question (e.g., *"What modalities does the Qwen2.5-Omni model support in vLLM?"*), which typically targets documentation (`docs/`, `.md`, `.rst`).
- By contrast, a **code-identifier query** contains programming syntax such as `snake_case` (`max_model_len`), `camelCase` (`SamplingParams`), `.py` filenames, or `::` symbols, which typically targets source code.

---

### Changes Implemented (`# FIX2:`)

1. **Fixed `_has_code_identifier()` in [search.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/retrieval/search.py#L58-L96)**
   - Added `_NON_CODE_PROPER_NOUNS` (`vllm`, `huggingface`, `openai`, `pytorch`, `cmake`, etc.) and ignored hyphenated model names (like `Qwen2.5-Omni`) and possessive `'s` suffixes so documentation questions mentioning `"vLLM"` or `"HuggingFace"` are properly classified as NL queries (`is_nl_query = True`).

2. **Stronger NL-Query Docs vs. Code Weighting in [search.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/retrieval/search.py#L197-L214)**
   - For NL queries, increased the `docs/` / `.md` / `.rst` boost to `1.40x`, penalized `examples/` (`0.75x`) and `.buildkite/` (`0.65x`), and mildly attenuated `vllm/` `.py` implementation files (`0.85x`). Code-identifier queries are unaffected.

3. **Guaranteed Doc Slots in `top_k` for NL Queries in [search.py](file:///home/denis/PROJECTS/ML04/RAG/student/src/retrieval/search.py#L275-L315)**
   - For NL queries (`top_k >= 3`), ensures up to 2 `docs/` / `.md` / `.rst` chunks from the top candidate pool are included in `top_k` (replacing the lowest-ranked non-doc hits if code chunks would otherwise fill all `top_k` slots).

4. **Increased BM25 Length Normalization in [config.json](file:///home/denis/PROJECTS/ML04/RAG/student/config.json#L33-L34)**
   - Raised `bm25_b` from `0.45` to `0.65` so short Markdown pages (`docs/cli/serve.md`, `chat.md`, `tpu.md`, etc.) are not drowned out by long 2000-character code and `README.md` chunks.

Please run `make lint` and re-run `index` + evaluation in `/home/denis/PROJECTS/ML04/RAG/student` (recall that `run_command` in this environment points to the non-existent `Code_` folder).



Fixes Round 3
