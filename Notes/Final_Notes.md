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
- Tokenizing: `< 1m 05s` for `2,621` files and `16817` tokens (`--semantic=True`).
- Embedding: `17m 22s` for `526` tensors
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




## Final Implementation

### Traversal
Recursively traverses corpus directory, enabling:
* Scanning recurrisvely corpus directory, processing only allowed extensions.
    - Each file path found validated, resolved and MD5 hashed.
    - Current index state dict {resolved path: file hash} is built for each file path.
    - If hash of the file in stored state index does not equal to current file hash, this file gets listed in changed files list.
    - Loops over previous index state checking for paths that are not in the current index state and lists mismatches in the deleted list.
    - Returns built lists: all_files, changed files, deleted files, current state index.

* Saving index state file atomically to the designed index directory.
    - Makes/Checks that parent directory for the index directory exists.
    - Dumps index state dictionary in JSON format into index directory to a temporary file and then renames it.

* Loading index state file for incremental actualization.
    - Checks the index state directory exits.
    - Loads JSON file with previous index dictionary.
    - Returns previous index state as key: value dictionary.

* Returns (path, str): all_files, changed files, deleted files, index state {str, str}



### Chunking
Syntax-aware chunking for corpus files.
* Validate max chunk size and overlap values.
* Runs designated chunking for `.py`, `.md, .rst`, and other editable files.

    - chunk_markdown():
        - splits text by sections firsts
        - splits sections further based on headings regex pattern.
        - builds chunks based on max size and overlap.

    - chunk_python():
        - sets regex pattern.
        - performs chunk splits based on regex pattern.
        - builds chunks based on max size and overlap.

    - chunk_fallback():
        - sets regex pattern.
        - performs chunk splits based on regex pattern.
        - builds chunks on max size and overlap.

* Based on chunked data returns list of tuples (start, end, chunk_str)


### Tokenizing

Performs code-aware and multilingual tokenizing.
* Receives chunk's text.
* Splits text into blocks by removing all non-alphanumeric symbols.
* Sets stopwords,which get removed from tokenization.
* Normalizes each block:
    - uses unicode decoding for depicting non-ascii symbols.
    -
* Preserves identifiers myVariableName as are as well as adds them split up in words.
* Splits acronyms JSONParser -> JSON Parser.
* Split camelCase & digit->upper: version2Parser -> version2 Parser.
* Replaces "_" for " ".
* Normalizes decoding of tokens for search with collapsing double consonants and clearing up the stem.
* Match boundary: at least 2 ASCII letters followed by hyphen which is followed by digits, e.g. GPT-4 or ABC-123. Both groups joined and normalized.
* Returns list of valid tokens: ['myvariable', 'my', 'variable'].



### IDF Index calculation
Internal Document Frequency calculation for each tokenized term.
* Initializes key dictionaries and variables: _config, doc_length, inverted_index, chunk_metadata, idf, avgdl.
* Calculates total_len as sum of all doc_length values.
* Calculates num_docs as the length of doc_length dictionary.
* Calculates avgdl as total_len/ num_docs or at least 1 guarding for division.
* Calculates document frequency for each term.
* Calculates Internal Document Frequency for each term.
* Sets method for adding chunks for processing:
    - Gathers chunk's metadata: start/end indices and file path.
    - Tokenizes text of each chunk.
    - Builds doc_length value for the chunk.
    - Builds IDF index for each term by stacking up related chunks with term frequency counts.
* Sets method for removal of all chunks belonging to a removed file_path for incremental updates.
    - Removes metadata, doc_lengths, postings with chunk's TF and terms for identified removed paths.
* Sets method for loading of prevous index.
    @classmethod
    - Reads from JSON file.
    - Validates read data against pydantic schema.
    - Creates new BM25Index instance and assigns to its dicts
        data from loaded JSON
    - Returns new BM25Index with loaded and validated data.



### Indexing
Builds BM25Index by orchestrating corpus traversal, syntax-aware chunking, tokenization, and incremental BM25/IDF indexing with separate progress bars.
* Validates index output directory.
* Validates allowed file extensions.
* Sets state_file, index_file and config_sig (max_chunk_size: overlap)
* Loads previous index state.
* Tranverses corpus files.
* Validates vector index state.
* Validates previous index state stamp "2000:200" or rebuilds index.
* Instantiates an empty BM25Index object.
* Validates if index needs to be incrimented.
* Attempts loading of previous index.
* Updates present index or rebuilds it anew.
* Once BM25Index is built a new timestamp is set at the bottom of current index state.
* Built index is saved to the index file.
* Current state of traversed files is saved to the state file.
* Imports caching function from cache.py, then generates and saves pre-warm signature-validated pickle cache during index, so subsequent cold-start searches skip JSON parsing & validation and load fast index pickle file instead.
* Sets optional method to build semantic vector index embeddings and caches it, which supports incremental updates or rebuilding of the index anew.
* Sets file chunking method, which processes files with progress bar.
    - Reads text from the file.
    - Sets file suffix.
    - Chunks the text.
    - Formats chunk_id, extracts context header.
    - Creates enriched chunk string: header + chunk string
    - Appends enriched chunk to pending_chunks


### Vector Indexing
Lightweight CPU semantic vector index using all-MiniLM-L6-v2.
Stores L2-normalized float32 embeddings (.npy) alongside chunk IDs (.json).

* class SemanticEmbedder - CPU text embedder with mean pooling + L2 normalization.
    - Initiates model, device, model (AutoModel.from_pretrained)
    - Sets encode() method:
        - Generates start indices
        - Sets tqdm for embedding
        - Splits text in 32 int batches
        - Runs model's tokenizer that processes batches: tokenizes/pads/trankates batches to 256 token length.
        - Returns PyTorch tensors
        - These PYTorch tensors are processed by CPU model's transformer neural network of pretrained weights.
        - These tensors or token-level embeddings are converted into one sentence-level vectors by mean pooling.
            - Sets _mean_pool() method:
                - Converts mask into [batch size, tokens, embedding dimension].
                - Converts values to floats.
                - Sums token embeddings across token dimension.
                - Counts non-padding tokens.
                - Divides each text's embedding sun by its number of real tokens. Produces one mean-pooled embedding per text with shape [batch size, embedding dimension].
        - Each sentence-level embedding vector is normalized to unit length across its feature dimension.
        - Returns all vectors stacked vertically into one 2d array.

* VectorIndex - Dense vector index aligned by chunk_id with BM25Index.
    - Initiates model name, chunk_ids list, NDArray embeddings.
    - Sets add_chunk() method that encodes and appends new chunks to the vector index.
        - Converts texts into normalized embedding vectors.
        - If the index is empty, assigns those vectors directly. Else stacks new vectors below the existing embeddings.
        - Appends the chunk IDs, preserving row-to-ID alignment. chunk_ids and texts must have the same length.
    - Sets remove_file() method - Removes every chunk belonging to a specified file using the chunk ID prefix.
        - Sets file prefix to be removed.
        - Calculates indices of chunks to keep.
        - Calculates chunks to be removed by subtracting chunks to keep from total chunks number.
        - If no matching chunks exist, it returns 0 and leaves the index unchanged.
        - If all chunks are removed, embeddings are reset to an empty array.
        - Chunk IDs and embedding rows remain aligned.
    - Sets search() function - Return top-k (chunk_id, cosine_similarity) pairs.
        - Encodes the query into the same normalized embedding space used for document chunks.
        - Calculates cosine similarity using matrix multiplication.
        - Prevents requesting more results than the index contains.
        - Sorts chunk indices by similarity from highest to lowest and keeps only the top k.
        - Maps matching embedding rows back to their chunk IDs and returns (chunk_id, similarity_score) pairs.
    - Sets save() method - Save embeddings (.npy) and metadata (.json) to index_dir.
        - Saves normalized sentence embeddings and related JSON file to index directory.
    - Sets load() method - Load embeddings and metadata from index_dir.
        - Validates loading path and if designated files exist.
        - Loads JSON and embeddings files.
        - Returns vector index


### Search
BM25 search execution and ranking engine.

    Receives query and index.
    Tokenizes query.
    K1 saturation, b doc length, avgdl sanitation
    Scoring for loop for each token:
        Omit token not in inverted index - no match in corpus.
        Get IDF score for token from idf[token].
        For each chunk token is found in, compute token's BM25 contribution:
            Get chunk length doc_len from doc_length[chunk_id].
            Compute TF numerator and TF denominator & Length penalty
            Compute BM25 = term_score = (IDF * TF numerator / TF denominator)
            If a chunk not seen for this query, initialize it to 0 in scores.
            Add token's contribution to that chunk's total in scores[chunk_id]
        Sort scores reversely, in decending order
        Return best top_k sorted scores ranked_results[:top_k]
    Edge cases:
    Corrupted index zero-division due to manual json tempering
    k1 and b values validation
    Index loading failers













### Retrieval

* **Tokenization & Normalization:** Applies `NFKD` diacritic folding and case-folding, filters English stopwords, preserves verbatim `snake_case`/`camelCase` identifiers alongside split sub-tokens and acronym splits, collapses doubled trailing consonants after `-ing`/`-ed` stripping (`embedding` -> `embed`), and joins hyphenated letter-number tokens (`GPT-2` -> `gpt2`).


* **BM25 Lexical Scoring:** Computes saturated TF/IDF scores with `bm25_b = 0.45`, applies a unique query-term coverage multiplier (`1.0 + 0.30 * coverage`), downweights `tests/` paths by `0.65x` unless `"test"`/`"tests"` is queried, and applies an IDF-weighted, precision-squared filename-stem boost (`1.0 + 0.20 * min(idf_weight, 2.5) * (stem_precision ** 2)`).


* **Rerank-First Hybrid Search:** Fetches a `pool_k = max(k * 5, 50)` BM25 candidate pool, min-max normalizes both BM25 scores and `all-MiniLM-L6-v2` cosine similarities across the pool, and blends them (`0.75 * norm_bm25 + 0.25 * norm_cos`); keeps `ms-marco-MiniLM-L-6-v2` cross-encoder reranking optional (`--rerank=False` by default).


### Answer Generation

* **Context Assembly:** Packs top retrieved spans up to the configured character budget with file path and span metadata so answers stay grounded in retrieved evidence.

* **Multi-Tier Cascade & Local Fallback :** Cascades across `gemini-3.8-flash` -> `gemini-3.6-flash` -> `gemini-3.5-flash-lite` when `GEMINI_API_KEY` is configured, automatically falling back to offline `Qwen/Qwen3-0.6B` on API failure or when `--model=local` is passed, with `--verbose` diagnostics for inspecting model tier selection and retrieved sources.



























## Architecture
* CLI entrypoint enables indexing, searching, answering grounded queries via chosen LLM.
* Web UI entrypoint deployed via FastAPI/Unicorn endpoint enables responsive web-based searching and answering grounded queries via chosen LLM with clear loading/error states without blocking CLI workflows.
* Indexing pipeline performs corpus scanning with syntax-aware chunking and Unicode support. It prepares all necessary input data for performing further querying, such as calculating Invert Document Frequency, Term Frequency per chunk for each unique term, average chunk length calculation.
* Retrieval executes BM25 scoring, further enhancing with rerank-first hybrid blending, reciprocal rank fusion, query expansion and cross-encoder reranking and in-memory/disk caching of retrieval results.
* Answering builds character-bounded context windows and routes prompts across a multi-tier Gemini powered cascade ((`gemini-3.8-flash` -> `gemini-3.6-flash` -> `gemini-3.5-flash-lite`) with offline fallback to local `Qwen/Qwen3-0.6B`).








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



Private dataset performance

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







"What happens if chunks are too
small? Too large?"

Explain results and scoring after running:
uv run python -m src search "How to configure OpenAI server?" --k 10

Run and explain:
uv run python -m src answer "How to configure OpenAI server?" --k 10

1. "What is Retrieval-Augmented Generation (RAG) and why is it useful?"
2. "Walk me through your complete RAG pipeline, from raw documents to a generated answer."
3. "What is the difference between TF-IDF and BM25 as retrieval methods?"
4. "What implementation choices did you make and why? What trade-offs did you consider?"
5. "If you had more time, what would you improve in your system?"


!!! Check if in answer verbose is false.
!!! Check why in answer, with verbose=False, the program outputted <think></think> when only the last final answer should be shown? Why do we see the output of LLM's reasoning if verbose is false?

!!! Check local context window limitations
!!! In chunking.py def _get_md_sections(text: str, max_size: int) max_size is not used.
!!! In tokenizer.py def _get_stopwords() -> frozenset[str] is not used in that file.
