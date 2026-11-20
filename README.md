# RAG-against-the-machine
Retrieval-Augmented Generation: ingest and index a codebase, retrieve the most relevant snippets for a question, hand them to a small local model to generate a grounded answer, and measure retrieval quality with recall@k.


## Installation
Before running 'make install', on a 42 Prague computer update terminal session cache path for storing the large dependencies there, instead of the central cache. Add these to your ~/.zshrc or ~/.bashrc:

vim ~/.bashrc or .zshrc


export HF_HOME="/path/to/your/large/partition/hf_cache"
export UV_CACHE_DIR="/path/to/your/large/partition/uv_cache"

To activate new cache settings, run:
source ~/.bashrc or .zshrc


## Implementation

Tech stack:
sys, os, json, hashlib, pathlib, re, regex, math, pydantic, unicodedata, transformers, copy, fire, tqdm

Notes:

Step 1:
    Makefile
    Project Directory Setup & Makefile

Step 2:
    src/models.py
    Core Data Models
    Definision of pydantic key models for data validation

Step 3:
    src/indexing/traversal.py
    Corpus Traversal Testing
    Cross-platform compatibilty: Thanks to pathlib and Path objects, there is cross-platform compatibility: same code works on Windows, Linux, macOS.
    Incremental indexing: comparing hashes with a saved state, avoiding reduntant indenxing.
    Stable change detection: MD5 hashes catch edits, deletions and renamed content reliabily.

Step 4:
    src/indexing/chunking.py
    Syntax-aware chunking for corpus files
    Validate params: max_size and overlap.
    Split text into splits based on regex.
    Chunking:
    Cut up a large split into max_size chunks.
    Accumulate smaller chunks up to max_size.
    Roll back by overlap and start at lowest nearest split point.

Step 5:
    src/indexing/idf.py
    Internal Document Frequency calculation for each tokenized term:
    Initiates data aggregation dicts
    def add_chunk():
        Receives chunk
        Collects chunk_metadata
        Tokenizes text
        Collects token lengths into doc_lengths
        Store into inverted_index under token, chunk_1: frequency
    def build(): IDF
        Calculate avegl
            total_len: Count total number of all tokens
            num_docs: Count total number of docs
            Divide total_len/num_docs
    def save(): Serialization
        Check the writing directory exists
        Aggregate all inputs into 'data' dict
        Dump 'data' into the path
    @classmethod
    def load():
        Reads from JSON file
        Creates BM25Index instance and assigns to its dicts
            data from loaded JSON

Step 6:
    src/indexing/indexer.py
    Orchestrates traversal, chunking and BM25 indexing.
    Determines if the state of the corpuse has changed.
    Reads changed files, chunks them, adds them to idf
    Builds IDF scores.
    Exports IDF scores and current state into state file.
    Edge cases:
        Aboring bm25_index.json by Crtl+C mid-air
        Permission denied on json write out error
        Deletion of indexed file: dict key mising error
        Empty corpus avgdl error

    src/retrieval/search.py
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

Step 7
    Generation Phase: Orchestration LLM

    Building the RAG Prompt
        src/generation/prompts.py
        Context Builder and System Prompt Formatter.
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

    Orchestration LLM
        LLM initialization and response generation engine.
            Retrieves HF_HOME path from os.environ and prints it out for validation.
            Sets pipeline object API: task type, model, mapping, precision settings.
                This instantiates pipline and loads chosen LLM model to preset path.
            Formats a question + context into a prompt.
            Asks LLM to generate answer.
            Prints the final answer.
            Edge cases:
            "Depleted Token Budget due to Chain-of-Thought Leakage"
                LLM hallucinated in loops, ran out of tokens, cut off answer.
                Fix:
                    Increase max_new_token to 512, allowing sufficient reasoning.
                    Remove <think></think> tags by regex
            "Chatting fillers" e.g. "Based on ....", do ...."
                Fix: Extremely precise instructions.

Step 8 CLI Phase

    config.json/config.py
        Integration of default configuration architecture.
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

    main.py
        Python Fire Integration
            Master CLI Orchestrator for the RAG Pipeline.
            Enhanced by externalized config.json default parameterization.
            Exposes index, search, and answer interfaces via Python Fire.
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

    Fire_CLI Testing
        # Normal run -> should build and save bm25_index.json (exit 0)

            ```bash
            uv run python -m src.main index --corpus_path=data/raw/test_repo --max_chunk_size=500
            ```

        # Degenerate max_chunk_size -> should warn to stderr, clamp to default, and succeed (exit 0)

            ```bash
            uv run python -m src.main index --corpus_path=data/raw/test_repo --max_chunk_size=0
            uv run python -m src.main index --corpus_path=data/raw/test_repo --max_chunk_size=-10
            uv run python -m src.main index --corpus_path=data/raw/test_repo --max_chunk_size="abc"
            ```

        # Missing corpus -> should fail with CLIError (exit 1)

            ```bash
            uv run python -m src.main index --corpus_path=data/raw/does_not_exist
            ```

        # Degenerate k -> should warn, clamp to default, and still search (exit 0)

            ```bash
            uv run python -m src.main search "hello" --k=0
            uv run python -m src.main search "hello" --k=-5
            uv run python -m src.main search "hello" --k="abc"
            ```

        # Degenerate queries -> should fail with CLIError (exit 1)

            ```bash
            uv run python -m src.main search ""
            uv run python -m src.main search "   "
            uv run python -m src.main search "!!!@@@###"
            ```

            # Missing index directory -> should fail with CLIError (exit 1)

            ```bash
            uv run python -m src.main search "hello" --index_dir=data/nonexistent_dir
            ```

        # Degenerate queries -> should fail fast WITHOUT loading PyTorch/Qwen

            ```bash
            uv run python -m src.main answer ""
            uv run python -m src.main answer "!!!@@@###" --corpus_path=data/raw/test_repo
            ```

            # Missing corpus -> should fail fast with CLIError (exit 1)

            ```bash
            uv run python -m src.main answer "What does main do?" --corpus_path=data/raw/does_not_exist
            ```

            # Normal end-to-end run -> should retrieve context and generate concise answer (exit 0)

            ```bash
            uv run python -m src.main answer "What does main do?" --k=3 --corpus_path=data/raw/test_repo
            ```

        # Index: integer edge cases

            ```bash
            uv run python -m src.main index --max_chunk_size=1
            uv run python -m src.main index --max_chunk_size=-1
            uv run python -m src.main index --max_chunk_size=0
            uv run python -m src.main index --max_chunk_size=1.5
            uv run python -m src.main index --max_chunk_size=abc
            uv run python -m src.main index --max_chunk_size=true
            uv run python -m src.main index --max_chunk_size=false
            uv run python -m src.main index --max_chunk_size=
            ```

        # Index: path edge cases

            ```bash
            uv run python -m src.main index --corpus_path=
            uv run python -m src.main index --corpus_path='   '
            uv run python -m src.main index --corpus_path=/nonexistent/corpus
            uv run python -m src.main index --corpus_path=data/raw/README.md
            uv run python -m src.main index --corpus_path='~/Documents'
            uv run python -m src.main index --corpus_path=data/raw --index_dir=
            uv run python -m src.main index --corpus_path=data/raw --index_dir=/nonexistent/index
            uv run python -m src.main index --corpus_path=/tmp/empty-rag-corpus --index_dir=data/processed
            ```

        # Index empty repo
        Create an empty corpus and path containing no supported extensions for additional coverage:

            ```bash
            mkdir -p /tmp/empty-rag-corpus
            uv run python -m src.main index --corpus_path=/tmp/empty-rag-corpus --index_dir=data/processed
            ```

        # Search: valid operations

            ```bash
            uv run python -m src.main search --query="print"
            uv run python -m src.main search --query="hello" --k=5
            uv run python -m src.main search --query="tisk" --k=10 --index_dir=data/processed
            uv run python -m src.main search "печать" 5 data/processed
            uv run python -m src.main search --query="tisknout"
            uv run python -m src.main search --query="zzzzzz-no-such-term"

        # Search: query edge cases

            ```bash
            uv run python -m src.main search
            uv run python -m src.main search --query=None
            uv run python -m src.main search --query=
            uv run python -m src.main search --query='   '
            uv run python -m src.main search --query='!!!'
            uv run python -m src.main search --query='123456'
            uv run python -m src.main search --query=$'line1\nline2'

        # Search: top-k edge cases

            ```bash
            uv run python -m src.main search --query="test" --k=1
            uv run python -m src.main search --query="test" --k=-1
            uv run python -m src.main search --query="test" --k=0
            uv run python -m src.main search --query="test" --k=1.5
            uv run python -m src.main search --query="test" --k=abc
            uv run python -m src.main search --query="test" --k=true
            uv run python -m src.main search --query="test" --k=false
            uv run python -m src.main search --query="test" --k=
            ```

        # Test missing, malformed, or corrupt persistent indexes:

            ```bash
            rm -f /tmp/no-index/bm25_index.json
            mkdir -p /tmp/no-index
            uv run python -m src.main search --query="test" --index_dir=/tmp/no-index

            mkdir -p /tmp/corrupt-index
            printf '{bad json' >/tmp/corrupt-index/bm25_index.json
            uv run python -m src.main search --query="test" --index_dir=/tmp/corrupt-index

            printf '\xff\xfe\xfa' >/tmp/corrupt-index/bm25_index.json
            uv run python -m src.main search --query="test" --index_dir=/tmp/corrupt-index
            ```

        # Answer: query edge cases

            ```bash
            uv run python -m src.main answer
            uv run python -m src.main answer --query=None
            uv run python -m src.main answer --query=
            uv run python -m src.main answer --query='   '
            uv run python -m src.main answer --query='!!!'
            uv run python -m src.main answer --query='123'
            ```

        # Unknown commands and arguments

            ```bash
            uv run python -m src.main unknown
            uv run python -m src.main index --unknown_argument=123
            uv run python -m src.main search --unknown_argument=123
            uv run python -m src.main answer --unknown_argument=123
            uv run python -m src.main --unknown_argument=123
            ```

    Dataset Operations








    Dataset Testing

uv run python -m src index

Traversing: 100%|██████████████████████████████| 2621/2621 [00:00<00:00, 6282.20file/s]
Chunking: 100%|███████████████████████████████| 2621/2621 [00:00<00:00, 10914.57file/s]
Tokenizing: 100%|████████████████████████████| 16408/16408 [01:05<00:00, 251.02chunk/s]
Ingestion complete! Indexed 16408 chunks under data/processed



uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k=10 \
  --save_directory=data/output/search_results/UnansweredQuestions

Searching Dataset: 100%|█████████████████████████| 100/100 [00:02<00:00, 39.49it/s]
Saved student_search_results to 'data/output/search_results/UnansweredQuestions/dataset_docs_public.json'.


uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_code_public.json \
  --k=10 \
  --save_directory=data/output/search_results/UnansweredQuestions

Searching Dataset: 100%|███████████████████████████| 99/99 [00:02<00:00, 34.08it/s]
Saved student_search_results to 'data/output/search_results/UnansweredQuestions/dataset_code_public.json'.


./moulinette-ubuntu evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k=10 --max_context_length=2000

Student data is valid: True
Total number of questions: 100
Total number of questions with sources: 100
Total number of questions with student sources: 100

🎯 Evaluation Results
========================================
📊 Questions evaluated: 100
📈 Recall@1: 0.590 (59.0%)
📈 Recall@3: 0.760 (76.0%)
📈 Recall@5: 0.800 (80.0%)
📈 Recall@10: 0.850 (85.0%)
{'recall@1': 0.59, 'recall@3': 0.76, 'recall@5': 0.8, 'recall@10': 0.85}


./moulinette-ubuntu evaluate_student_search_results \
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
📈 Recall@1: 0.354 (35.4%)
📈 Recall@3: 0.525 (52.5%)
📈 Recall@5: 0.616 (61.6%)
📈 Recall@10: 0.717 (71.7%)
{'recall@1': 0.35353535353535354, 'recall@3': 0.5252525252525253, 'recall@5': 0.6161616161616161, 'recall@10': 0.7171717171717171}



Expected run:
uv run python -m src answer_dataset  \
--student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json  \
--save_directory data/output/search_results_and_answer/UnansweredQuestions

Loaded 100 questions ... Processed 100 of 100 questions
Saved student_search_results_and_answer to .../UnansweredQuestions/dataset_docs_public.json



Actual runs:
uv run python -m src answer_dataset \
  --student_search_results_path=data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory=data/output/search_results_and_answer/UnansweredQuestions

Loading Qwen/Qwen3-0.6B via cache: /home/denis/PROJECTS/ML04/RAG/cache/hf_cache...
Loading weights: 100%|█████████████████████████| 311/311 [00:00<00:00, 5552.46it/s]
Answering Dataset:  11%|██▏                 | 11/100 [1:52:47<11:13:30, 454.05s/it]^Answering Dataset:  11%|██▏                 | 11/100 [1:56:23<15:41:41, 634.85s/it]


uv run python -m src answer_dataset   --student_search_results_path=data/output/search_results/UnansweredQuestions/dataset_docs_public.json   --save_directory=data/output/search_results_and_answer/UnansweredQuestions

Loading Qwen/Qwen3-0.6B via cache: /home/denis/PROJECTS/ML04/RAG/cache/hf_cache...
Loading weights: 100%|████████████████████████████████████████| 311/311 [00:00<00:00, 5546.35it/s]
Answering Dataset:   3%|█▏                                      | 3/100 [03:32<1:57:12, 72.50s/it]



uv run python -m src answer_dataset \
--student_search_results_path=data/output/search_results/UnansweredQuestions/dataset_docs_public.json
--save_directory=data/output/search_results_and_answer/UnansweredQuestions

Loading Qwen/Qwen3-0.6B via cache: /home/denis/PROJECTS/ML04/RAG/cache/hf_cache...
Loading weights: 100%|████████████████████████████████████████| 311/311 [00:00<00:00, 5546.35it/s]
Answering Dataset:  16%|█████▎                           | 16/100 [9:15:07<226:32:33, 9708.97s/it]^Answering Dataset:  16%|█████▍                            | 16/100 [9:15:51<48:38:16, 2084.48s/it]

Operation cancelled by user.



$ uv run python -m src answer_dataset   \
--student_search_results_path=data/output/search_results/UnansweredQuestions/dataset_docs_public_shortened.json   \
--save_directory=data/output/search_results_and_answer/UnansweredQuestions

Loading Qwen/Qwen3-0.6B via cache: /home/denis/PROJECTS/ML04/RAG/cache/hf_cache...
Loading weights: 100%|████████████████████████████████████████| 311/311 [00:00<00:00, 6328.89it/s]
Answering Dataset: 100%|████████████████████████████████████████████| 5/5 [06:41<00:00, 80.36s/it]
Saved student_search_results_and_answer to 'data/output/search_results_and_answer/UnansweredQuestions/dataset_docs_public_shortened.json'.



Issues:
solved: Incorrect paths
solved: Repeating indexing
solved: Orphaned indexer and traversal
solved: Inconsistency in output formatting


Bonus Features

Bonus 1
1. Semantic embeddings: add a vector index built with a lightweight CPU model (such as all-MiniLM-L6-v2) next to your lexical index.

Test run 1
uv run python -m src.indexing.vector_index
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
config.json: 100%|█████████████████████████████████████| 612/612 [00:00<00:00, 827kB/s]
tokenizer_config.json: 100%|███████████████████████████| 350/350 [00:00<00:00, 710kB/s]
vocab.txt: 100%|████████████████████████████████████| 232k/232k [00:00<00:00, 10.3MB/s]
tokenizer.json: 100%|███████████████████████████████| 466k/466k [00:00<00:00, 25.3MB/s]
special_tokens_map.json: 100%|█████████████████████████| 112/112 [00:00<00:00, 153kB/s]
model.safetensors: downloading bytes: █████████████████████████████| 85.0MB, 5.87MB/s
model.safetensors: reconstructing file: 100%|█████████████| 90.9MB / 90.9MB, 7.66MB/s
Loading weights: 100%|█████████████████████████████| 103/103 [00:00<00:00, 5257.04it/s]
doc_a_0_40: 0.7384
doc_b_0_40: -0.0266



uv run python -m src index --corpus_path=data/raw/test_repo --semantic=True
Traversing: 100%|████████████████████████████████████| 7/7 [00:00<00:00, 3055.48file/s]
Chunking: 100%|█████████████████████████████████████| 7/7 [00:00<00:00, 10668.65file/s]
Tokenizing: 100%|███████████████████████████████████| 7/7 [00:00<00:00, 2044.86chunk/s]
Loading weights: 100%|█████████████████████████████| 103/103 [00:00<00:00, 5195.72it/s]
Embedding: 100%|██████████████████████████████████████| 1/1 [00:00<00:00, 11.59batch/s]
Ingestion complete! Indexed 7 chunks under data/processed


Testing Bonus 1
uv run python -m src.indexing.vector_index

uv run python -m src index --corpus_path=data/raw/test_repo --semantic=True







Bonus 2
2. Hybrid retrieval: combine the lexical and semantic rankings into a single result list.












3. Incremental indexing: when a file changes, re-index only that file instead of rebuilding the whole index.
4. Caching: cache the index and query results to speed up cold start and repeated queries.
5. Local HTTP API: expose querying the index and answering questions over a small local HTTP API, so the system can be driven by something other than the CLI.













## Resources
https://en.wikipedia.org/wiki/Retrieval-augmented_generation general info

https://www.youtube.com/watch?v=T-D1OfcDW1M very simple rag explanation
https://www.ai-bites.net/tf-idf-and-bm25-for-rag-a-complete-guide/ simple formula explanation
https://en.wikipedia.org/wiki/Okapi_BM25 contains formula improvements
https://www.geeksforgeeks.org/python/how-to-calculate-cosine-similarity-in-python/  Cosine Similarity in Vectors
https://www.geeksforgeeks.org/maths/dot-product/  Dot product calculation a . b = sum(ai * bi), angle between two vectors using dot product a . b = ||a|| * ||b|| * cos(Q)

https://www.geeksforgeeks.org/compiler-design/abstract-syntax-tree-vs-parse-tree/
https://www.geeksforgeeks.org/java/abstract-syntax-tree-ast-in-java/
https://www.youtube.com/watch?v=2uBcjEecr38  Raciprocal Rank Fusion score normalization sum(1/k+ranks(d))
https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion
https://www.geeksforgeeks.org/python/python-fire-module/
https://www.geeksforgeeks.org/python/md5-hash-python/
https://www.geeksforgeeks.org/machine-learning/precision-and-recall-in-machine-learning/
https://denim-bosworth-b13.notion.site/28_Recall-K-3d3e6e3c12ea80f18471e6a9fbd438ad

https://www.w3schools.com/python/ref_module_hashlib.asp
https://www.w3schools.com/python/ref_module_pathlib.asp
https://www.geeksforgeeks.org/python/pathlib-module-in-python/
https://www.w3schools.com/python/ref_module_re.asp
https://www.geeksforgeeks.org/python/re-finditer-in-python/
https://www.geeksforgeeks.org/python/working-with-unicode-in-python/

https://huggingface.co/docs/transformers/main_classes/pipelines
https://www.geeksforgeeks.org/deep-learning/transformers-pipeline/
https://www.geeksforgeeks.org/python/progress-bars-in-python/

https://www.geeksforgeeks.org/python/copy-python-deep-copy-shallow-copy/
https://www.geeksforgeeks.org/python/python-fire-module/

