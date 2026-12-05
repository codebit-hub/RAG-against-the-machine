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

- These runs are caused by output token budget exhaustion (max_new_tokens) combined with Qwen3's <think> block and a regex edge case—not an input context window overflow.
Qwen/Qwen3-0.6B emits a <think>...</think> reasoning block by default before writing its final answer. In Runs 1 and 3, the model spent all 256 generated tokens inside <think> and hit the generation limit before ever reaching </think> or the final answer.

- Because generation was truncated at 256 tokens before </think> was emitted, the regex did not match, so the entire unclosed <think>... block leaked through even with verbose=False.

- In Run 2 (--verbose=False), sampling happened to produce a shorter <think> block that closed before 256 tokens, so the regex stripped it—leaving only the first few tokens of the actual answer (To configure the OpenAI server for vLLM, use) before hitting the 256-token cap.

- Even though --k 10 retrieved 10 chunks, config.json sets "max_context_chars": 3000.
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


### Retrieval
#### Search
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

#### Hybrid
Hybrid retrieval combining BM25 lexical search and dense vector search
via rerank-first hybrid retrieval.


#### Ryranker
Cross-encoder reranker for second-stage retrieval refinement.
Scores (query, chunk) pairs jointly using a lightweight MiniLM model.


### Answer Generation

#### Prompts
It fetches the raw text and joins it with the main prompt.
    def build_context_string()
        Gets from chunk's metadata, the file name and builds abs path
        Reads the chunk's source text
        Builds and returns context_blocks: \\nchunk's file_path and text
    def format_rag_prompt()
        Get's user question and system context.
        Joins hardcoded system instructions with retrieved context.
        Formats: role: system + sys + context, role: user + question
Checks:
    Missing source file in corpus and ignores it from injection into prompt.
    "Ghost edit": index outdated. The source file was modified: out of range.
        Fix: skip stripped() and empty source files.
    "Token Exhaustion: Context Window Overflow": context exceeds
        LLM's max context range. This prompt will be rejected with error.
        Fix: impose 12000 char max context range.
    "Encoding Mutation": corrupted source file, e.g. txt > binary.
        Fix: Skip unreadable file.
    "Complete Context Collapse": fully corrupted search return - Ghost Edits.
        Fix: Use safe fallback string to prevent hallucination.


max_context_chars limits the input prompt size (how many retrieved characters are sent to the model).

max_new_tokens limits the output generation size (where Qwen3's <think>...</think> reasoning + final answer live).

With default_max_chunk_size: 2000 in config.json, 10 retrieved chunks typically total 12,000–16,000 characters (~3,000–4,000 tokens), and at most ~20,500 characters if every chunk is full-length:

max_context_chars: 12000–16000 (or 20000 if latency is acceptable on your hardware):

20000 guarantees all 10 chunks fit even in the worst case, which is fine for 3 single-question runs if your machine is fast enough.

However, for a small 0.6B model on CPU/low-VRAM, 12000–15000 is usually the sweet spot: it includes the top 7–10 chunks without slowing down prompt prefill or feeding noisy low-ranked tail chunks that cause longer <think> loops.

max_new_tokens: 768–1024:

1024 is a great choice. Unlike max_context_chars, increasing max_new_tokens does not slow down normal responses—generation stops as soon as the model emits its end-of-sequence token, and the extra headroom prevents <think> truncation on harder questions.

#### Registry
Pluggable LLM backend registry with tiered fallback support.
Cascades across Gemini API tiers before falling back to the local LLM.


#### Generator
LLM initialization and response generation engine.
    Retrieves HF_HOME path from os.environ and prints it out for validation.
    Sets pipeline object API: task type, model, mapping, precision settings.
        This instantiates pipline and loads chosen LLM model to preset path.
    Formats a query + context into a prompt.
    Asks LLM to generate answer.
    Prints the final answer.
    Edge cases:
    "Depleted Token Budget due to Chain-of-Thought Leakage"
        LLM hallucinated in loops, ran out of tokens, cut off answer.
        Fix:
            Increase max_new_token to 512, allowing sufficient reasoning.
            Remove <think></think> tags by regex
    "Chatting fillers" e.g. "Based on ....", do ...."
        Extremely precise instructions.

#### Gemini Generator
Gemini API LLM backend for grounded RAG answer generation.
Reads GEMINI_API_KEY from the environment using the google-genai SDK.


#### Web API
Local HTTP API and responsive web UI server for the RAG pipeline.
Built with FastAPI and Uvicorn using a zero-global-state factory pattern.

##### Static Web
Index.html
Local HTTP API and responsive web UI server for the RAG pipeline.
Built with FastAPI and Uvicorn using a zero-global-state factory pattern.


### Configuration Fallback
`config.py` and `config.json`

Central Configuration module for the RAG pipeline.
Loads, parses, and validates settings from config.json.
Enforces safe fallbacks for missing or invalid values.
    Loads content from config.json.
    Strips each line, ignores comments and appends line to raw_lines.
    Joins all loaded lines into a joined str.
    Sanitizes this joined str and removes duplicates.
    Checks if joined str is a valid dict and applies values to _config dict.
    Checks and apply float values where needed.
    Reinitalizes _config with _defaults
    Checks ints, floats, str values.


### Main
Master CLI Orchestrator for the RAG Pipeline.
Enhanced by externalized config.json default parameterization.
Exposes index, search, search_dataset, answer, and answer_dataset.
Handles edge cases gracefully without exposing Python tracebacks.
Handles degenerate inputs and I/O errors gracefully without tracebacks.
    Python Fire CLI
        Main initiates Fire_CLI class via Python Fire CLI.
            Fire_CLI launches ConfigManager() and processes config.json,
            providing sanitized default input and output paths.
        _warn() is used for outputing errors and warnings via sys.stderr.
        _resolve_path() sanitize CLI path args and expands user home dir.
        _validate_query() rejects None or blank queries before searching.
        _validate_positive_int() ensures CLI integer args are valid.
        _load_index_safely() loads BM25 index and catches all bugs.
        _validate_dir() verifies directory exists without OS path error."
        index() ingests data/raw/ and builds BM25 index.
            Validates paths, chunk_size and overlap.
            Instantiates BM25Index()
            Loads each corpus file into memory.
            Uses tqdm for in-progress status display.
            For each file:
                It reads its content as text.
                Chunks that text with syntax-aware chunker.
                Creates chunk_ids.
                Adds each chunk to index for generating IDF.
                Builds IDF index.
                Saves IDF index as .json to designated processed directory.
        search() performs retrieval and returns top-k sources
            for a single query.
            Validates whether the query is empty.
            Loads IDF index from saved persistent .json file.
            Validates the contents of the query for tokanizing.
            Tokanizes the query and uses it to perform a search.
            Prints out search results.
        answer() - answers a single query based on retrieved search results.
            Validates query.
            Generates index from saved, persistent IDF index .json.
            Tokanizes query.
            Performs search in corpus for context.
            Builds context strings.
            Instantiates LocalGenerator() to communicate with LLM.
            Sends the prompt and context to LLM for asnswering.
            Outputs the final, concise answer.

#### Dataset_Runner
Batch dataset execution for BM25 retrieval and LLM answer generation.
Reads and writes JSON payloads validated against src/models.py.


### Models
Pydantic data models for the entire pipeline


## Architecture
* CLI entrypoint enables indexing, searching, answering grounded queries via chosen LLM.
* Web UI entrypoint deployed via FastAPI/Unicorn endpoint enables responsive web-based searching and answering grounded queries via chosen LLM with clear loading/error states without blocking CLI workflows.
* Indexing pipeline performs corpus scanning with syntax-aware chunking and Unicode support. It prepares all necessary input data for performing further querying, such as calculating Invert Document Frequency, Term Frequency per chunk for each unique term, average chunk length calculation.
* Retrieval executes BM25 scoring, further enhancing with rerank-first hybrid blending, reciprocal rank fusion, query expansion and cross-encoder reranking and in-memory/disk caching of retrieval results.
* Answering builds character-bounded context windows and routes prompts across a multi-tier Gemini powered cascade ((`gemini-3.8-flash` -> `gemini-3.6-flash` -> `gemini-3.5-flash-lite`) with offline fallback to local `Qwen/Qwen3-0.6B`).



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

"What happens if chunks are too small? Too large?"

Explain the program operation from the beginning till the end and scoring after running:
uv run python -m src search "How to configure OpenAI server?" --k 10

Concisely explain the following questions:
1. "What is Retrieval-Augmented Generation (RAG) and why is it useful?"
2. "Walk me through your complete RAG pipeline, from raw documents to a generated answer."
3. "What is the difference between TF-IDF and BM25 as retrieval methods?"
4. "What implementation choices did you make and why? What trade-offs did you consider?"
5. "If you had more time, what would you improve in your system?"
6. What happens in the following process, explain the following output line by line concisely
uv run python -m src index -s=True
Traversing: 100%|███████████████████████████████████| 2621/2621 [00:00<00:00, 3123.57file/s]
Chunking: 100%|█████████████████████████████████████| 2621/2621 [00:01<00:00, 1541.39file/s]
Tokenizing: 100%|█████████████████████████████████| 16794/16794 [01:21<00:00, 205.83chunk/s]
Loading weights: 100%|██████████████████████████████████| 103/103 [00:00<00:00, 1955.77it/s]
Embedding: 100%|███████████████████████████████████████| 525/525 [20:44<00:00,  2.37s/batch]
Ingestion complete! Indexed 16794 chunks under data/processed



