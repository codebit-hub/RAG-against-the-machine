*This project has been created as part of the 42 curriculum by dporhomo.*

# RAG-against-the-machine


### New resources:





## Implementation

### Tech stack:
sys, os, json, hashlib, pathlib, re, regex, math, pydantic, unicodedata, transformers, copy, fire, tqdm, pickle,


### Perform tests
Testing and validating config.json
for paths: empty, Null, "", \x00, incorrect, too long,

check that there is a single source of allowed extenstions with falback to config.py


in search create a check if a file gets removed or can't be found after the index is already build, there should be a warning for that term.


if Hybrid=True, but vector_embeddings.npy or vector_metadata.json is missing, the program quitely falls back to only lexical search. There should be a warning to sys.stderr.
_semantic_checked ensures semantic loading is attempted only once.



generator.generate_answer() verbose=true/false, if on return raw_output.strip()
and clean output


add to search rerank bool
        hybrid: bool = False,
        expand: bool = False,
        rerank: bool = False,

 def answer(
        self,
        query: Any = None,
        k: int | None = None,
        corpus_path: str | None = None,
        index_dir: str | None = None,
        hybrid: bool = False,
        expand: bool = False,
        model: str = "local",
        verbose: bool = False,

    def answer_dataset(
        self,
        student_search_results_path: str | None = None,
        save_directory: str | None = None,
        corpus_path: str | None = None,
        index_dir: str | None = None,
        model: str = "local",




!!! add overlap to index() in main
def index(
        self,
        max_chunk_size: int | None = None,
        corpus_path: str | None = None,
        index_dir: str | None = None,
        semantic: bool = False
    ) -> None:

    building BM25 index requires:
    build_index(
            repo_path=target_corpus,
            output_dir=target_index_dir,
            max_chunk_size=chunk_size,
            overlap=overlap,
            allowed_exts=self.allowed_exts,
            warn_fn=self._warn,
            err_cls=CLIError,
            build_semantic=bool(semantic), !!!
            embed_model_name=embed_model,
            config=self.cfg.to_dict(),




make search options consistent

     def search(
        self,
        query: str = "",
        k: int | None = None,
        index_dir: str | None = None,
        hybrid: bool = False,
        expand: bool = False  !!!

def search_dataset(
        self,
        dataset_path: str | None = None,
        k: int | None = None,
        save_directory: str | None = None,
        index_dir: str | None = None,
        hybrid: bool = False,
        expand: bool = False,
        rerank: bool = False,

    out_file = run_search_dataset(
            cfg=self.cfg,
            index=bm25_index,
            dataset_path=ds_path,
            save_directory=out_dir,
            top_k=top_k,
            err_cls=CLIError,
            vector_index=v_index,
            embedder=embedder,
            expand_query=bool(expand),
            rerank=bool(rerank),
        )


check flag consistenty - no issues so far

def answer(
        self,
        query: Any = None,
        k: int | None = None,
        corpus_path: str | None = None,
        index_dir: str | None = None,
        hybrid: bool = False,
        expand: bool = False,
        model: str = "local",
        verbose: bool = False, !!!
     ) -> None:


out_file = run_answer_dataset(
            cfg=self.cfg,
            index=bm25_index,
            corpus_path=target_corpus,
            results_path=res_path,
            save_directory=out_dir,
            warn_fn=self._warn,
            err_cls=CLIError,
            model=str(model),
        )

def serve(
        self,
        host: str = "127.0.0.1",
        port: int = 8000,
        corpus_path: str | None = None,
        index_dir: str | None = None,

)


Evaluation of the project's recall performance is handled by a separate program we are provided by school. It is moulinette-ubuntu file in the project's root. We dont need to implement it ourselves. README.md explains this and provides even an additional tester that helps to evaluate misses in search results data/output/scripts/analyze_misses.py. The default repository for searching and retrieving is Code_/data/raw/vllm-0.10.1, but I am using test_repo for testing only.  I have updated the first line in README.md. I have also renamed and corrected Instructions section in README.md. I have decided not to implement table of contents in README.md. Notes directory and README_temp.md can be ignored as these are used for my temporary notes. I will remove all unnecessary files, outputs and directories before submission. this is not a submission directory, but a project one.  Campus machines are using python 3.13 or higher. We are all working on python 3.13 or higher version. Yes, --semantic=False should be set as default.
My intent was to implement this proejct's subject requirements, but in addition to use it later as my personal local knowledge base search engine. I could replace vllm-0.10.1 repo with my personal data knowledge base, which I could search and generate grounded answers, not only with Qwen, but also with Gemini capabilities. In addition, I created config.py coupled with config.json for easy control of the programs default settings, which will allow me to use the program easier after some time. config.json was supposed to add an additional layer of security in a form of default settings the program could fall back if the user or evaluator starts entering incorrect/wrong/damaging inputs via terminal or web CLI.
Help me to ensure robustness of validation of config.json inputs, so that config.py builds a valid _config dictionary which is used by program's modules for fall back. Also, check and ensure that all input data that can be passed via terminal and web cli is well validated or falls back to _config settings from config.py backed by config.json. We can use test_repo in config.json for now during this testing.
Also, web and terminal cli enables passes of path arguments. Check and make sure that they are validated for empty, Null, "", \x00, before they are used. All path arguments must least to a valid path, otherwise there should be triggered a warning and the program either defaults to default values from config.json or aborts.
Also, check that there is a single source of allowed extenstions that is specified in config.json. All modules should use fall back default values from validated _config dictionary in config.py.
Also, in search function there seems missing a validation check that if a file gets removed or can't be found after the index has already been built, there should be a warning for that term that for it no grounded answer can be provided.
Also, if Hybrid=True, but vector_embeddings.npy or vector_metadata.json is missing, the program quitely falls back to only lexical search. It is okey, but there should be a warning that the program defaults to lexical search outputted to sys.stderr.
Also, and most importantly, check and ensure consistency of parameters, such as hybrid, expand, rerank, semantic, in all index, search, dataset search and answer and dataset answer functions. Does hybrid means the same as semantic option? Clarify my understanding. I understand that lexical search uses only BM25 scores, semantic option in index creates vector embeddings and enable cosine similarity scores and builds vector index. hybrid option i searching allows creating blended scores: lexical and cosine similarity, that improves the accuracy of the program. rerank option turns on rerank() function from CrossEncoderReranker class in raranker.py. But when is used reciprocal_rank_fusion() from hybrid.py? which flag or option activates it? Check and ensure consistency of used and passed options across all modules. These options must be included in the config.json and validated in config.py and in config.json should be set their default values which are used if evaluator does not specify anything at the program launch. For example, config.json must enable mandatory run of the program as default, which means all bonus features must be set to False in config.json.
Analyze my aforesaid questions and notes. Design implementation strategy to make necessary fixes.
Let's implement in code design improvements you have suggested and new fixes I am requesting above step by step.   But show what insersions, edits, modications in files you make.


sentence-transformers/all-MiniLM-L6-v2 (Bi-Encoder): Used in your config.json (embed_model_name) for VectorIndex. It encodes queries and chunks independently into 384-dimensional vectors for fast cosine-similarity search.


cross-encoder/ms-marco-MiniLM-L-6-v2 (Cross-Encoder): Used in your src/retrieval/reranker.py when --rerank=True. It does not produce embeddings—it takes a (query, chunk) pair jointly and outputs a single relevance score, trained on MS MARCO web passages.


Tester
data/output/scripts/analyze_misses.py is a diagnostic failure-mode auditor that joins your predicted search results against the ground-truth dataset by question_id and prints every question where none of your top-5 retrieved spans overlap with the expected answer span.


Step 6:
    src/indexing/indexer.py

    Edge cases:
        Aboring bm25_index.json by Crtl+C mid-air
        Permission denied on json write out error
        Deletion of indexed file: dict key mising error
        Empty corpus avgdl error

    Hardening:
        3. Rerank-First Hybrid Retrieval (Instead of Global RRF)
        Global RRF hurt your docs score because all-MiniLM-L6-v2 injected semantically vague chunks from unrelated files into the top 5, displacing exact BM25 matches.

        Fix: Use BM25 to retrieve the top 30–50 candidates, then compute cosine similarity only against those candidates and blend normalized BM25 + semantic scores (e.g., 0.7 * norm_bm25 + 0.3 * cosine_sim).

        Why it works: It still qualifies as Hybrid Retrieval (2 bonus points), runs faster, and prevents semantic noise from ever displacing strong lexical matches—while still letting semantic similarity promote the right chunk from rank #8 into the top 5.




    src/retrieval/search.py
    Edge cases:
    Corrupted index zero-division due to manual json tempering
    k1 and b values validation
    Index loading failers


Step 7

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



Testing Bonus 2

uv run python -m src.retrieval.hybrid

uv run python -m src index --max_chunk_size=2000 --semantic=True


uv run python -m src search "how can i print" --k=5 --hybrid=True


uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k=10 \
  --save_directory=data/output/search_results/UnansweredQuestions_hybrid \
  --hybrid=True



Starting from empty data/processed/ and data/output/ directories with all default paths, here is the complete end-to-end run with your bonus features (Semantic + Hybrid + Incremental) through moulinette evaluation:

1. Build Both Lexical & Semantic Indexes (Bonus 1)Bash

uv run python -m src index --max_chunk_size=2000 --semantic=True

(Creates bm25_index.json, index_state.json, vector_embeddings.npy, and vector_metadata.json under data/processed/.)

(Optional check for Bonus 3 — Incremental Indexing: re-running the exact same command immediately prints No files modified. Index is up to date. without re-embedding.)

2. Run Hybrid Search on Both Datasets (Bonus 2)Bash

uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k=10 \
  --save_directory=data/output/search_results/UnansweredQuestions \
  --hybrid=True

uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_code_public.json \
  --k=10 \
  --save_directory=data/output/search_results/UnansweredQuestions \
  --hybrid=True

3. Moulinette evaluation:

./moulinette-ubuntu evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k=10 --max_context_length=2000

./moulinette-ubuntu evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_code_public.json \
  data/datasets/AnsweredQuestions/dataset_code_public.json \
  --k=10 --max_context_length=2000


Timing Note for Defense: Because Subject1.txt caps mandatory indexing at 5 minutes, keep --semantic=False (the default) for the mandatory pass (~1 minute), and use --semantic=True / --hybrid=True when demonstrating Bonuses 1 and 2. Once this run finishes, share the hybrid recall@k scores and we can move on to Bonus 4 (Caching).


Test 1 Output:

uv run python -m src index --max_chunk_size=2000 --semantic=True
Traversing: 100%|██████████████████████████████| 2621/2621 [00:00<00:00, 6245.60file/s]
Chunking: 100%|███████████████████████████████| 2621/2621 [00:00<00:00, 10998.54file/s]
Tokenizing: 100%|████████████████████████████| 16408/16408 [01:08<00:00, 239.47chunk/s]
Loading weights: 100%|█████████████████████████████| 103/103 [00:00<00:00, 4978.49it/s]
Embedding: 100%|██████████████████████████████████| 513/513 [18:18<00:00,  2.14s/batch]
Ingestion complete! Indexed 16408 chunks under data/processed
(rag) \n\n uv run python -m src index --max_chunk_size=2000 --semantic=True
Traversing: 100%|██████████████████████████████| 2621/2621 [00:00<00:00, 6186.70file/s]
No files modified. Index is up to date.
(rag) \n\n uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k=10 \
  --save_directory=data/output/search_results/UnansweredQuestions \
  --hybrid=True
Loading weights: 100%|█████████████████████████████| 103/103 [00:00<00:00, 5910.70it/s]
Searching Dataset: 100%|█████████████████████████████| 100/100 [00:13<00:00,  7.43it/s]
Saved student_search_results to 'data/output/search_results/UnansweredQuestions/dataset_docs_public.json'.
(rag) \n\n uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_code_public.json \
  --k=10 \
  --save_directory=data/output/search_results/UnansweredQuestions \
  --hybrid=True
Loading weights: 100%|█████████████████████████████| 103/103 [00:00<00:00, 5613.77it/s]
Searching Dataset: 100%|███████████████████████████████| 99/99 [00:14<00:00,  6.62it/s]
Saved student_search_results to 'data/output/search_results/UnansweredQuestions/dataset_code_public.json'.
(rag) \n\n ./moulinette-ubuntu evaluate_student_search_results \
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
📈 Recall@1: 0.440 (44.0%)
📈 Recall@3: 0.590 (59.0%)
📈 Recall@5: 0.680 (68.0%)
📈 Recall@10: 0.760 (76.0%)
{'recall@1': 0.44, 'recall@3': 0.59, 'recall@5': 0.68, 'recall@10': 0.76}
(rag) \n\n ./moulinette-ubuntu evaluate_student_search_results \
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
📈 Recall@1: 0.293 (29.3%)
📈 Recall@3: 0.495 (49.5%)
📈 Recall@5: 0.566 (56.6%)
📈 Recall@10: 0.677 (67.7%)
{'recall@1': 0.29292929292929293, 'recall@3': 0.494949494949495, 'recall@5': 0.5656565656565656, 'recall@10': 0.6767676767676768}



Bonus 2 Test 2

uv run python -m src search_dataset   --dataset_path=data/datasets/UnansweredQuestions/dataset_docs_public.json   --k=10   --save_directory=data/output/search_results/UnansweredQuestions   --hybrid=True
Loading weights: 100%|█████████████████████████████| 103/103 [00:00<00:00, 5467.14it/s]
Searching Dataset: 100%|█████████████████████████████| 100/100 [00:12<00:00,  7.87it/s]
Saved student_search_results to 'data/output/search_results/UnansweredQuestions/dataset_docs_public.json'.

uv run python -m src search_dataset   --dataset_path=data/datasets/UnansweredQuestions/dataset_code_public.json   --k=10   --save_directory=data/output/search_results/UnansweredQuestions   --hybrid=True

Loading weights: 100%|█████████████████████████████| 103/103 [00:00<00:00, 5515.58it/s]
Searching Dataset: 100%|███████████████████████████████| 99/99 [00:13<00:00,  7.11it/s]
Saved student_search_results to 'data/output/search_results/UnansweredQuestions/dataset_code_public.json'.

./moulinette-ubuntu evaluate_student_search_results data/output/search_results/UnansweredQuestions/dataset_docs_public.json   data/datasets/AnsweredQuestions/dataset_docs_public.json --k=10 --max_context_length=2000

Student data is valid: True
Total number of questions: 100
Total number of questions with sources: 100
Total number of questions with student sources: 100

🎯 Evaluation Results
========================================
📊 Questions evaluated: 100
📈 Recall@1: 0.510 (51.0%)
📈 Recall@3: 0.670 (67.0%)
📈 Recall@5: 0.740 (74.0%)
📈 Recall@10: 0.850 (85.0%)
{'recall@1': 0.51, 'recall@3': 0.67, 'recall@5': 0.74, 'recall@10': 0.85}

./moulinette-ubuntu evaluate_student_search_results data/output/search_results/UnansweredQuestions/dataset_code_public.json data/datasets/AnsweredQuestions/dataset_code_public.json --k=10 --max_context_length=2000
Student data is valid: True
Total number of questions: 99
Total number of questions with sources: 99
Total number of questions with student sources: 99

🎯 Evaluation Results
========================================
📊 Questions evaluated: 99
📈 Recall@1: 0.333 (33.3%)
📈 Recall@3: 0.525 (52.5%)
📈 Recall@5: 0.636 (63.6%)
📈 Recall@10: 0.717 (71.7%)
{'recall@1': 0.3333333333333333, 'recall@3': 0.5252525252525253, 'recall@5': 0.6363636363636364, 'recall@10': 0.7171717171717171}


One encouraging detail in those numbers: on code, 0.85/0.15 hybrid actually beat your 61.6% lexical baseline, reaching 63.6% (4 stars, just 1.4% shy of 5 stars). On docs, however, it pulled recall@5 down from 80.0% to 74.0%.



Hardening strategy

1. Contextual Indexing (Path + Heading/Symbol Injection)
ix: Prepend the normalized file path (and for Markdown, the active # / ## heading; for Python, the enclosing class / def signature) to the string passed into add_chunk() and embedder.encode(), while keeping first_character_index and last_character_index pointing to the exact original character span.

This improved recall from docs to Recall@5: 0.820 (82.0%), and Recall@5: 0.707 (70.7%).
70.7% on code clears the 5-star threshold (65%), and 82.0% on docs is back above the mandatory pass bar.



2. Dual-Form Identifier Tokenization (snake_case + camelCase)Subject1.txt explicitly hints at this: "a question may paraphrase an idea or quote an identifier verbatim. What you keep at indexing time decides which of the two you can still match."   Fix: When tokenizing, emit both the verbatim identifier (max_model_len, AsyncLLMEngine) and its split sub-tokens (max, model, len, async, llm, engine).

This fix produced on docs recall: Recall@5: 0.830 (83.0%) and on code: Recall@5: 0.788 (78.8%).
78.8% on code is nearly 14 points above the 5-star threshold, and 83.0% on docs is moving steadily toward 85%.


3. Rerank-First Hybrid Retrieval (Instead of Global RRF)
Global RRF hurt your docs score because all-MiniLM-L6-v2 injected semantically vague chunks from unrelated files into the top 5, displacing exact BM25 matches.

Rerank-First Hybrid RetrievalWhat it does: Instead of letting all-MiniLM-L6-v2 pull unrelated chunks from across the entire 16,408-chunk corpus into the top 5, search_hybrid() now fetches a deeper BM25 candidate pool (top 50), normalizes their BM25 scores to [0, 1], and reranks those candidates by blending BM25 with their cosine similarity. Because the signature of search_hybrid() stays identical, no changes are needed in main.py or dataset_runner.py.


uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k=10 \
  --save_directory=data/output/search_results/UnansweredQuestions \
  --hybrid=True

uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_code_public.json \
  --k=10 \
  --save_directory=data/output/search_results/UnansweredQuestions \
  --hybrid=True

Outcome on docs Recall@5: 0.820 (82.0%), on code Recall@5: 0.788 (78.8%)
78.8% on code stays well above the 5-star bar, and 82.0% on docs is solid—especially considering vector_embeddings.npy was built before Step 1 and still lacks the file-path and heading headers.


4. Align Chunk Size to the Embedder Window (1000–1200 chars)Subject1.txt notes that smaller chunks are allowed and explicitly invites reporting their effect on recall@k.   Fix: Test --max_chunk_size=1000 or 1200 with overlap=200.

Outcome:
Chunk Size Optimization, I changed max_chunk_size=1200, on docs Recall@5: 0.820 (82.0%) on code Recall@5: 0.788 (78.8%).


5. Lightweight Query Expansion (+1 Bonus Point)
src/retrieval/query_expansion.py
What it does: Expands common vLLM/ML abbreviations and domain terms (e.g., tp → tensor parallel, kv → key value cache, oai → openai, lora → low rank adaptation) before retrieval. Zero global variables, zero external dependencies, and negligible runtime cost.

Chunk Size Optimization, I changed max_chunk_size=1200, on docs Recall@5: 0.820 (82.0%) on code Recall@5: 0.788 (78.8%)

Lightweight Query Expansion, on docs Recall@5: 0.800 (80.0%), on code Recall@5: 0.778 (77.8%).

To keep QueryExpander live for the bonus point while restoring your 83.0% / 78.8% default recall, gate it behind expand: bool = False in src/dataset_runner.py and src/main.py.

Outcome of test:
uv run python -m src search "How to enable tp and kv cache?" --k=5
[1] Score: 17.0359 | File: data/raw/vllm-0.10.1/docs/getting_started/installation/cpu.md (7105-9095)
[2] Score: 16.9965 | File: data/raw/vllm-0.10.1/docs/features/quantization/quantized_kvcache.md (0-1963)
[3] Score: 16.5711 | File: data/raw/vllm-0.10.1/vllm/config/__init__.py (156759-158758)
[4] Score: 16.2801 | File: data/raw/vllm-0.10.1/vllm/distributed/kv_transfer/kv_connector/v1/nixl_connector.py (38137-40136)
[5] Score: 16.1385 | File: data/raw/vllm-0.10.1/docs/features/automatic_prefix_caching.md (0-1565)

uv run python -m src search "How to enable tp and kv cache?" --k=5 --expand=True
[1] Score: 26.8652 | File: data/raw/vllm-0.10.1/vllm/model_executor/models/stablelm.py (3525-5524)
[2] Score: 24.6860 | File: data/raw/vllm-0.10.1/vllm/distributed/kv_transfer/kv_lookup_buffer/base.py (1156-3155)
[3] Score: 24.4541 | File: data/raw/vllm-0.10.1/vllm/model_executor/models/granitemoehybrid.py (9382-11381)
[4] Score: 24.3617 | File: data/raw/vllm-0.10.1/vllm/attention/ops/rocm_aiter_paged_attn.py (349-2348)
[5] Score: 23.8428 | File: data/raw/vllm-0.10.1/vllm/attention/ops/paged_attn.py (1172-3171)



3. Incremental indexing: when a file changes, re-index only that file instead of rebuilding the whole index.
Implemented with Bonus 2.



4. Caching: cache the index and query results to speed up cold start and repeated queries.

Index Cache (cold-start speedup): Saves a binary pickle mirror (bm25_index.pkl) next to bm25_index.json, validated against the JSON file's modification timestamp and byte size. Loading a binary pickle is typically 5–10× faster than parsing a large JSON index, and it also holds an in-memory reference that Bonus


Test:
make lint && make lint-strict
uv run python -m src.retrieval.cache

time uv run python -m src search "How to enable tp and kv cache?" --k=5
time uv run python -m src search "How to enable tp and kv cache?" --k=5



uv run python -m src.retrieval.cache

Cache hit: [('doc_a_0_100', 12.34)]


time uv run python -m src search "How to enable tp and kv cache?" --k=5

[1] Score: 17.0359 | File: data/raw/vllm-0.10.1/docs/getting_started/installation/cpu.md (7105-9095)
[2] Score: 16.9965 | File: data/raw/vllm-0.10.1/docs/features/quantization/quantized_kvcache.md (0-1963)
[3] Score: 16.5711 | File: data/raw/vllm-0.10.1/vllm/config/__init__.py (156759-158758)
[4] Score: 16.2801 | File: data/raw/vllm-0.10.1/vllm/distributed/kv_transfer/kv_connector/v1/nixl_connector.py (38137-40136)
[5] Score: 16.1385 | File: data/raw/vllm-0.10.1/docs/features/automatic_prefix_caching.md (0-1565)

real	0m5.481s
user	0m5.715s
sys	0m0.655s


time uv run python -m src search "How to enable tp and kv cache?" --k=5

[1] Score: 17.0359 | File: data/raw/vllm-0.10.1/docs/getting_started/installation/cpu.md (7105-9095)
[2] Score: 16.9965 | File: data/raw/vllm-0.10.1/docs/features/quantization/quantized_kvcache.md (0-1963)
[3] Score: 16.5711 | File: data/raw/vllm-0.10.1/vllm/config/__init__.py (156759-158758)
[4] Score: 16.2801 | File: data/raw/vllm-0.10.1/vllm/distributed/kv_transfer/kv_connector/v1/nixl_connector.py (38137-40136)
[5] Score: 16.1385 | File: data/raw/vllm-0.10.1/docs/features/automatic_prefix_caching.md (0-1565)

real	0m3.803s
user	0m4.226s
sys	0m0.466s


time uv run python -m src search "How to enable tp and kv cache?" --k=5
ls -lh data/processed/

[1] Score: 17.0359 | File: data/raw/vllm-0.10.1/docs/getting_started/installation/cpu.md (7105-9095)
[2] Score: 16.9965 | File: data/raw/vllm-0.10.1/docs/features/quantization/quantized_kvcache.md (0-1963)
[3] Score: 16.5711 | File: data/raw/vllm-0.10.1/vllm/config/__init__.py (156759-158758)
[4] Score: 16.2801 | File: data/raw/vllm-0.10.1/vllm/distributed/kv_transfer/kv_connector/v1/nixl_connector.py (38137-40136)
[5] Score: 16.1385 | File: data/raw/vllm-0.10.1/docs/features/automatic_prefix_caching.md (0-1565)

real	0m3.856s
user	0m4.243s
sys	0m0.406s
total 203M
-rw-rw-r-- 1 denis denis 161M Nov 20 23:04 bm25_index.json
-rw-rw-r-- 1 denis denis  17M Nov 21 12:10 bm25_index.pkl
-rw-rw-r-- 1 denis denis   29 Nov 21 12:10 bm25_index.sig
-rw-rw-r-- 1 denis denis  566 Nov 21 12:10 query_cache.json
drwxrwxr-x 2 denis denis 4.0K Nov 19 11:49 test_empty
-rw-rw-r-- 1 denis denis  25M Nov 20 17:12 vector_embeddings.npy
-rw-rw-r-- 1 denis denis 1.3M Nov 20 17:12 vector_metadata.json


That caching speedup is clear: bm25_index.pkl (17 MB vs. 161 MB JSON) cut cold-start search time from 5.48s → 3.80s, and query_cache.json is now active.



5. Local HTTP API: expose querying the index and answering questions over a small local HTTP API, so the system can be driven by something other than the CLI.

(Local HTTP API) will reuse directly.Query Cache (repeated-query speedup): Persists a bounded query_cache.json in index_dir, keyed by a SHA-256 hash of (query, k, hybrid, expand, k1, b, index_signature). Repeated queries return immediately, and any index rebuild automatically invalidates stale entries.


1. Backend: FastAPI + Uvicorn (Zero Global Variables)Why FastAPI: It natively uses your existing pydantic models for request/response validation, automatically generates interactive /docs (Swagger UI) for easy peer-evaluation demos, and keeps the BM25Index warm in RAM via IndexCache so API queries return in milliseconds.   No global variables: Encapsulate all state (ConfigManager, IndexCache, QueryCache, optional VectorIndex/SemanticEmbedder, and loaded generators) inside a RAGService class created inside a create_app(...) factory function.CLI entry point: Add a serve command to Fire_CLI in src/main.py so the server starts with:


uv run python -m src serve --host=127.0.0.1 --port=8000


Step 1: Install Dependencies
Bash
uv add fastapi uvicorn

Step 2: Create Pluggable LLM Registry (src/generation/registry.py)
This isolates LLM backends behind a Protocol so adding Gemini or OpenAI later only requires registering one new class—zero changes to the API routes or UI.

Step 3: Create FastAPI Server (src/api/__init__.py & src/api/server.py)
Create an empty src/api/__init__.py file, then create src/api/server.py (zero global variables—all state lives inside RAGService instantiated by create_app()):

Step 4: Create Responsive Google-Style UI (src/api/static/index.html)
Create directory src/api/static/ and save this self-contained, mobile-first web UI with a slide-out History drawer (☰), Clear History button, and dynamic Model selector:



uv run python -m src serve --host=127.0.0.1 --port=8000

uv run python -m src serve --host=127.0.0.1 --port=8000

to find a function in a file:
grep -n "def serve" src/main.py

Fixes:
1. Dark/Light theme
2. Make the logo link
3. Home reset button


Full control of the program via web UI was not implemented. It required reindexing, path validation, live progress reporting and particularly thread-safe hot reloading, which would be an overshot for this project.

Web UI will be strictly read-only for searching and answering: zero thread-safety risks, zero reindexing overhead and full project compliance.


Web UI Enhancements (implemented)
Hybrid Balance: wight shifting for lexical/semantic weights
Scope filter: all, docs, code
Bypass Cache: use cache
BM25 k1 and b variables
Context Budget: 1000/2000/4000




Output after Bonus 5 Completed
rm -rf data/processed/* data/output/*
(rag) \n\n uv run python -m src index --max_chunk_size=2000 --semantic=True
Traversing: 100%|████████████████████████████████████| 2621/2621 [00:00<00:00, 5693.43file/s]
Chunking: 100%|██████████████████████████████████████| 2621/2621 [00:00<00:00, 2813.37file/s]
Tokenizing: 100%|██████████████████████████████████| 16408/16408 [01:03<00:00, 257.55chunk/s]
Loading weights: 100%|███████████████████████████████████| 103/103 [00:00<00:00, 5114.76it/s]
Embedding: 100%|████████████████████████████████████████| 513/513 [20:53<00:00,  2.44s/batch]
Ingestion complete! Indexed 16408 chunks under data/processed
(rag) \n\n uv run python -m src index --max_chunk_size=2000 --semantic=True
Traversing: 100%|████████████████████████████████████| 2621/2621 [00:00<00:00, 6361.84file/s]
No files modified. Index is up to date.
(rag) \n\n uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k=10 \
  --save_directory=data/output/search_results/UnansweredQuestions \
  --hybrid=True
Loading weights: 100%|███████████████████████████████████| 103/103 [00:00<00:00, 5424.85it/s]
Searching Dataset: 100%|███████████████████████████████████| 100/100 [00:04<00:00, 20.64it/s]
Saved student_search_results to 'data/output/search_results/UnansweredQuestions/dataset_docs_public.json'.
(rag) \n\n uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_code_public.json \
  --k=10 \
  --save_directory=data/output/search_results/UnansweredQuestions \
  --hybrid=True
Loading weights: 100%|███████████████████████████████████| 103/103 [00:00<00:00, 4665.52it/s]
Searching Dataset: 100%|█████████████████████████████████████| 99/99 [00:06<00:00, 15.00it/s]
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
📈 Recall@1: 0.610 (61.0%)
📈 Recall@3: 0.770 (77.0%)
📈 Recall@5: 0.830 (83.0%)
📈 Recall@10: 0.850 (85.0%)
{'recall@1': 0.61, 'recall@3': 0.77, 'recall@5': 0.83, 'recall@10': 0.85}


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
📈 Recall@1: 0.556 (55.6%)
📈 Recall@3: 0.747 (74.7%)
📈 Recall@5: 0.798 (79.8%)
📈 Recall@10: 0.859 (85.9%)
{'recall@1': 0.5555555555555556, 'recall@3': 0.7474747474747475, 'recall@5': 0.797979797979798, 'recall@10': 0.8585858585858586}
(rag) \n\n time uv run python -m src search "How to enable tp and kv cache?" --k=5 --expand=True
[1] Score: 26.8652 | File: data/raw/vllm-0.10.1/vllm/model_executor/models/stablelm.py (3525-5524)
[2] Score: 24.6860 | File: data/raw/vllm-0.10.1/vllm/distributed/kv_transfer/kv_lookup_buffer/base.py (1156-3155)
[3] Score: 24.4541 | File: data/raw/vllm-0.10.1/vllm/model_executor/models/granitemoehybrid.py (9382-11381)
[4] Score: 24.3617 | File: data/raw/vllm-0.10.1/vllm/attention/ops/rocm_aiter_paged_attn.py (349-2348)
[5] Score: 23.8428 | File: data/raw/vllm-0.10.1/vllm/attention/ops/paged_attn.py (1172-3171)

real	0m4.143s
user	0m4.604s
sys	0m0.423s
(rag) \n\n time uv run python -m src search "How to enable tp and kv cache?" --k=5 --expand=True
[1] Score: 26.8652 | File: data/raw/vllm-0.10.1/vllm/model_executor/models/stablelm.py (3525-5524)
[2] Score: 24.6860 | File: data/raw/vllm-0.10.1/vllm/distributed/kv_transfer/kv_lookup_buffer/base.py (1156-3155)
[3] Score: 24.4541 | File: data/raw/vllm-0.10.1/vllm/model_executor/models/granitemoehybrid.py (9382-11381)
[4] Score: 24.3617 | File: data/raw/vllm-0.10.1/vllm/attention/ops/rocm_aiter_paged_attn.py (349-2348)
[5] Score: 23.8428 | File: data/raw/vllm-0.10.1/vllm/attention/ops/paged_attn.py (1172-3171)

real	0m4.023s
user	0m4.434s
sys	0m0.432s



Fresh contextual embeddings pushed code even higher—up to 79.8% recall@5 (nearly 15 points above the 5-star bar).

Recall on docs:
📈 Recall@5: 0.830 (83.0%)
📈 Recall@10: 0.850 (85.0%)

Recall on code:
📈 Recall@5: 0.798 (79.8%)
📈 Recall@10: 0.859 (85.9%)

You are only 2 questions away from 85% (3 stars) on dataset_docs_public.json. Notice that Recall@10 is 85.0% while Recall@5 is 83.0%—meaning the right doc chunks are mostly either just outside the top 5 or being crowded out by Python files with heavy docstrings and CLI help text (arg_utils.py, __init__.py).



Performance Enhancement Fixes

1. Error Analysis on Recall 10 files
    Revealed:
        1. Missing parent headings in long files.
        2. Underweighted filenames and titles

2. Heading & Path Field Boosting (BM25)
    Fixes:
        Tracks the full active Markdown heading stack (# H1 > ## H2 > ### H3) up to each chunk's start offset, while ignoring # comments inside fenced code blocks (```).

        Applies lightweight BM25F-style field boosting by repeating the File: and Section: header twice for documentation files (.md, .rst), while leaving .py behavior unchanged so your 79.8% code recall stays protected.

        Tests results:
        on docs
        📈 Recall@5: 0.830 (83.0%)
        📈 Recall@10: 0.860 (86.0%)

        on code:
        📈 Recall@5: 0.788 (78.8%)
        📈 Recall@10: 0.859 (85.9%)

        Improved doc 10 recall slightly.
        Chanding bi-encoder to cross-encoder

3. Cross-Encoder Reranking

    The highest-leverage move right now—with zero re-indexing—is Step 3: Cross-Encoder Reranking. Unlike a bi-encoder (all-MiniLM-L6-v2), a cross-encoder (cross-encoder/ms-marco-MiniLM-L-6-v2) reads the query and each candidate chunk together, which is dramatically better at ranking natural-language documentation questions into the top 5.

    Application of cross-encoder/ms-marco-MiniLM-L-6-v2

            Search results:
                Searching speed:
                without --reranking: 5 sec for dataset
                with --reranking:    7 min for dataset

            Accuracy results:
            Recall on docs
            📈 Recall@5: 0.790 (79.0%)
            📈 Recall@10: 0.830 (83.0%)

            Recall on code:
            📈 Recall@5: 0.778 (77.8%)
            📈 Recall@10: 0.838 (83.8%)

            That is a very clear result: cross-encoder/ms-marco-MiniLM-L-6-v2 dropped docs from 83.0% → 79.0% and code from 78.8% → 77.8% while taking ~7 minutes per dataset. Two reasons explain why: it was trained on short web-search snippets rather than technical Markdown/code, and its 512-token limit truncates the back half of 2,000-character chunks. Keep --rerank=False as your default (just like --expand=False).


Test commands with a new flag:
uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k=10 \
  --save_directory=data/output/search_results/UnansweredQuestions \
  --hybrid=True \
  --rerank=True

uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_code_public.json \
  --k=10 \
  --save_directory=data/output/search_results/UnansweredQuestions \
  --hybrid=True \
  --rerank=True





4. Light Stemming/Stopword Filtering

Drops English filler words (how, does, what, the, with, from, etc.) that add noise to natural-language docs questions.

Applies light suffix normalization (models → model, endpoints → endpoint, supported/supporting → support, architectures → architecture) only to plain alphabetic words (length ≥ 5).

Protects code recall: Verbatim snake_case and camelCase identifiers (mm_kwargs, _call_hf_processor, AsyncLLMEngine) are kept completely untouched.

Zero global variables: The stopword set lives inside _get_stopwords() so it stays compliant with your strict linting rules.

Test output:
Recall on docs:
📈 Recall@5: 0.860 (86.0%)
📈 Recall@10: 0.870 (87.0%)

Recall on code:
📈 Recall@5: 0.798 (79.8%)
📈 Recall@10: 0.889 (88.9%)

86.0% on docs (clearing the 3-star 85% threshold) while holding 79.8% on code (and 88.9% Recall@10) is a strong jump.


* BM25 is purely lexical, not grammatical: BM25 treats text as a bag of words and sums $\text{IDF}(t) \cdot \text{TF\_norm}(t, d)$ for every query term. Even though filler words like "what", "how", "the", and "for" have low IDF, they are not zero—especially in a mixed code/docs repo where .py files have fewer English filler words than .md files. Removing them stops irrelevant chunks from collecting free points just for repeating common English words.

* Cleaner length normalization (b = 0.75): BM25 penalizes chunks based on their total token count (dl / avgdl). Stripping stopwords removes noise from that token count so BM25 measures content density instead of prose verbosity.

* Semantics stay intact where they actually live: Your neural embedder (all-MiniLM-L6-v2) still encodes the raw, un-tokenized query and chunk text. So you keep 100% of the natural-language grammar in the semantic stage while making the lexical BM25 stage sharper.



5. Markdown-Aware Heading Splitting

Markdown-Aware Heading SplittingRight now, chunk_markdown() splits on \n\n+ and \n(?=#+ ), and then _build_chunks() greedily merges consecutive blocks up to 2,000 characters. That means two unrelated sections (## Topic A and ## Topic B) often get packed into a single 2,000-character chunk, diluting BM25 scores and causing the Section: breadcrumb header to only reflect the first topic.

What this edit does:

Splits .md files into logical sections at # / ## / ### headings (while ignoring # comments inside fenced code blocks ```).

Keeps short, standalone headings (e.g., a # Title with < 200 chars before ## Intro) merged with the section below them so no tiny orphan chunks are created.

Only falls back to paragraph-level _build_chunks() when a single section exceeds max_size, preserving exact character offsets for moulinette-ubuntu.

Tests:

uv run python -m src.indexing.chunking

Output just lexical --semantics=False
on docs:
📈 Recall@5: 0.870 (87.0%)
📈 Recall@10: 0.880 (88.0%)

on code:
📈 Recall@5: 0.788 (78.8%)
📈 Recall@10: 0.869 (86.9%)

87.0% Recall@5 on docs (and 88.0% Recall@10) on pure lexical search is a great result—up 7 full points from your 80.0% baseline.



rm -f data/processed/index_state.json
uv run python -m src index --max_chunk_size=2000 --semantic=True


uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k=10 \
  --save_directory=data/output/search_results/UnansweredQuestions \
  --hybrid=True

uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_code_public.json \
  --k=10 \
  --save_directory=data/output/search_results/UnansweredQuestions \
  --hybrid=True

Outcome:

uv run python -m src index --max_chunk_size=2000 --semantic=True
Traversing: 100%|██████████████████████████| 2621/2621 [00:00<00:00, 6423.15file/s]
Chunking: 100%|████████████████████████████| 2621/2621 [00:00<00:00, 2835.92file/s]
Tokenizing: 100%|████████████████████████| 16817/16817 [01:09<00:00, 240.82chunk/s]
Loading weights: 100%|█████████████████████████| 103/103 [00:00<00:00, 5396.46it/s]
Embedding: 100%|██████████████████████████████| 526/526 [20:40<00:00,  2.36s/batch]
Ingestion complete! Indexed 16817 chunks under data/processed


Search on dataset --hybrid=True

Recall on docs:
📈 Recall@5: 0.870 (87.0%)
📈 Recall@10: 0.890 (89.0%)


Recall on code:
📈 Recall@5: 0.788 (78.8%)
📈 Recall@10: 0.889 (88.9%)


Gemini Integration

Advantages

1. Stateless vs Growning History
A chat window resends the entire conversation history (plus any uploaded files) on every turn, easily consuming 10,000–50,000+ input tokens per message in a long session. Your RAG plugin is stateless: each call sends only a short system prompt, your single question, and the exact top-$k$ retrieved spans capped by max_context_chars (2,000 chars ≈ 500–600 tokens).


2. Zero Tokens for Pure Search
BM25 + hybrid retrieval runs 100% locally. You only spend API tokens when you explicitly trigger Search & Answer (or src answer) function.


3. Higher Answer Quality: A 0.6B local model (Qwen3-0.6B) struggles to synthesize complex code or multi-chunk docs. gemini-2.5-flash follows strict grounding instructions accurately and explains code cleanly.

4.  Fast & Light on CPU/RAM: Offloading generation to the API keeps your laptop's RAM and CPU free and typically returns answers in 1–2 seconds instead of tens of seconds.

5. Predictable Cost Control: Your existing max_context_chars setting (in config.json and the Web UI's Advanced options) acts as a hard ceiling on input tokens per request.

6. Offline Fallback Intact: "local" remains the default backend, so the project still works 100% offline with zero API key required.


Testing
Issues:
* LLM hallucinating and overflowing the max context window, producing no final answer.
* Enabling toggling between a full context reply and outputing of the final answer only.
* 503 Unavailable service (503 (overloaded) and 429 (rate limit) errors).
    A 503 UNAVAILABLE on a paid pay-as-you-go key is normal during traffic spikes on newer models—pay-as-you-go shares dynamic capacity pools rather than reserving dedicated throughput. Most 503 spikes clear within a few seconds, which is why production API clients always pair a request timeout with automatic retries and exponential backoff.
    1. xponential Backoff with Jitter (Primary Fix): Automatically retry transient 503 (overloaded) and 429 (rate limit) errors 2–3 times with increasing delays (1.5s → 3s → 6s plus small random jitter) before failing.
    2. Explicit Fallback Model or Local Mode: Because LLMRegistry already supports "local" and any gemini-* ID, you can either pass a different Gemini tier via --model=... when one pool is busy, or fall back to --model=local offline.

Gemini tires

Using the same GEMINI_API_KEY, you can cascade across separate Google serving pools before falling back to your local model.

Recommended Fallback Chain
Priority    |   Model ID    |   Role1   |
(Primary)   |gemini-3.8-flash | Strongest Flash model for coding and technical RAG|
2 (Tier 2)  |gemini-3.6-flash | Stable previous-gen Flash on a separate serving pool|
3 (Tier 3)  |gemini-3.5-flash-lite | High-throughput, low-cost Flash-Lite tier4 |
(Final)     |local (Qwen/Qwen3-0.6B) | 100% offline fallback when all remote tiers are down|
(If you explicitly pass --model=local, it skips remote tiers and runs offline immediately.)


uv run python -m src serve --host=127.0.0.1 --port=8000
INFO:     Started server process [56864]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     127.0.0.1:51818 - "GET / HTTP/1.1" 200 OK
INFO:     127.0.0.1:51818 - "GET /models HTTP/1.1" 200 OK
INFO:     127.0.0.1:51826 - "GET /models HTTP/1.1" 200 OK
INFO:     127.0.0.1:51826 - "GET /favicon.ico HTTP/1.1" 404 Not Found
Loading weights: 100%|█████████████████████████████████| 103/103 [00:00<00:00, 5416.96it/s]
Warning: Tier 'gemini-3.8-flash' is unavailable (Gemini API request failed: 504 DEADLINE_EXCEEDED. {'error': {'code': 504, 'message': 'Deadline expired before operation could complete.', 'status': 'DEADLINE_EXCEEDED'}}).

Clamping to 'gemini-3.6-flash'...
INFO:     127.0.0.1:48750 - "POST /answer HTTP/1.1" 200 OK






clean run from Fire-CLI:
uv run python -m src answer "How do I enable LoRA?" --hybrid=True --model=gemini-3.8-flash

clean run from Server:
uv run python -m src serve --host=127.0.0.1 --port=8000

run with .env:
uv run --env-file .env python -m src serve --host=127.0.0.1 --port=8000

uv run python -m src serve --host=127.0.0.1 --port=8000

# Clean final answer + sources
uv run python -m src answer "How do I enable LoRA?" --hybrid=True --model=gemini-3.8-flash

# Verbose (full context + model reasoning + final answer)
uv run python -m src answer "How do I enable LoRA?" --hybrid=True --model=gemini-3.8-flash --verbose=True

# Local Qwen verbose
uv run python -m src answer "How do I enable LoRA?" --hybrid=True --model=local --verbose=True



Batch Testing:

uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_code_public2.json \
  --save_directory=data/output/search_results \
  --hybrid=True

uv run python -m src answer_dataset \
  --student_search_results_path=data/output/search_results/dataset_code_public2.json \
  --save_directory=data/output/search_results/AnsweredQuestions \
  --model=gemini-3.8-flash

or --model=local

# Step 1: Retrieve top-k spans for the 2 test questions
uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_code_public2.json \
  --save_directory=data/output/search_results \
  --hybrid=True

# Step 2: Batch-answer using Gemini (with tiered fallback to local)
uv run python -m src answer_dataset \
  --student_search_results_path=output/search_results/student_search_results.json \
  --save_directory=output/search_results \
  --model=gemini-3.8-flash




## Trouble-Shooting Recall Round 2

Your analyze_misses.py output is very clear: you only need 3–4 of these 12 misses to cross 90% Recall@5 on docs, and 8 of the 12 misses fall into just three concrete failure patterns visible in your code.

1. Filename and path signal is weak in scoring
    - IDF without filename boost.
    - Data length normalization omits higher priority but longer documents.

    Fix:
    Add Filename/Path Stem Boost in search.py

2. Cross-encoder reranking isn't used
    - Right file found, but incorrect chunk was used.
    Fix:
    Soft Downweight for tests/ Paths in search.py

3. Code files crowding out docs files.
    - top-k results are all py files.
    - code files repeat the exact identifiers
    Fix:
    True Parallel Hybrid (BM25 + Dense RRF) in hybrid.py

4. Incorrect tokanization of model names with numbers
    - GPT2LMHeadModel > ["gpt2", "lm", "head", "model"]. Because gpt ≠ gpt2, the exact model name never matches.
    Fix:
    Add Overlap Between Markdown Sections in chunking.py



Turning on --rerank=True worsned recall:
on Docs Recall@5 (87% → 88%), but dropped Code Recall@1 by 12.2% (55.6% → 43.4%) and Code Recall@10 by 3.0% (88.9% → 85.9%), while adding ~5 minutes per dataset on CPU.

Fixes:
1. Add filename=stem Boost + soft tests/ downweight


Use Rerank-First Linear Score Blending instead of True Parallel RRF

Test:
Recall on docs:
🎯 Evaluation Results
========================================
📊 Questions evaluated: 100
📈 Recall@1: 0.650 (65.0%)
📈 Recall@3: 0.820 (82.0%)
📈 Recall@5: 0.870 (87.0%)
📈 Recall@10: 0.910 (91.0%)


Recall on code:
🎯 Evaluation Results
========================================
📊 Questions evaluated: 99
📈 Recall@1: 0.586 (58.6%)
📈 Recall@3: 0.808 (80.8%)
📈 Recall@5: 0.869 (86.9%)
📈 Recall@10: 0.909 (90.9%)

- Huge Code Win: Downweighting tests/ and boosting filename stems gave Code +8.1% on both Recall@3 and Recall@5, bringing Code almost level with Docs (86.9% vs 87.0%).

- Docs Recall@10 Is Now 91.0%: Four of the remaining Docs misses are already inside your top 10 (ranks 6–10), just shy of the top 5.


Findings:
- Cosine Similarity Is Under-Scaled in search_hybrid() (Q3, Q4, Q82, Q98)
In src/retrieval/hybrid.py, norm_bm25 is min-max normalized across [0.0, 1.0] (a full 1.0 spread), while cos_clamped is raw cosine similarity from all-MiniLM-L6-v2 (which only varies between ~0.45 and ~0.65 across top-50 candidates—a 0.20 spread). Multiplied by 0.75 and 0.25, BM25 has a 0.75 range while semantic similarity only has a ~0.05 range (15x weaker), so embeddings barely break ties on conceptual docs questions.

- Single-File Flooding & Equal-Weight Stem Boosts (Q75, Q90, Q7)
- Tokenization bug
    * Double-consonant stemming: _light_stem() turns "embedding" into "embedd" (len > 6 + -ing), which fails to match LLM.embed() in Q3 (pooling_models.md).

    * Hyphenated model names: "GPT-2" splits into ["gpt", "2"], whereas supported_models.md uses GPT2LMHeadModel → ["gpt2", "lm", "head", "model"] (Q65).

- Code Files Crowding Out Docs on API Queries (Q5, Q18, Q85, Q98)
    Because .py files repeat exact identifiers (mm_kwargs, lora, chat_templates) with higher term frequency than Markdown prose, .py files still take 3–4 of the top-5 slots on API-focused docs questions.


Fix:
- Min-max normalize cosine scores + soft per-file decay (0.93 ** seen)
- IDF-weighted filename stem boost + stronger tests/ downweight (0.65)
- Collapse doubled consonants after -ing/-ed (embedd→embed) + emit joined hyphen-digit tokens (GPT-2→gpt2)

Outcome:
recall on docs:
🎯 Evaluation Results
========================================
📊 Questions evaluated: 100
📈 Recall@1: 0.690 (69.0%)
📈 Recall@3: 0.810 (81.0%)
📈 Recall@5: 0.860 (86.0%)
📈 Recall@10: 0.920 (92.0%)

recall on code:
🎯 Evaluation Results
========================================
📊 Questions evaluated: 99
📈 Recall@1: 0.586 (58.6%)
📈 Recall@3: 0.808 (80.8%)
📈 Recall@5: 0.869 (86.9%)
📈 Recall@10: 0.909 (90.9%)

The tokenizer and normalized cosine scaling pushed Docs Recall@1 up to 69.0% (+4.0%) and Recall@10 up to 92.0%, while Code stayed steady at 90.9% Recall@10.

Recall 86/87

- Per-file decay (0.93 ** seen) hurt same-file misses: 7 of your 13 misses (Q7, Q18, Q42, Q65, Q73, Q75, Q90) already have the exact target file in the top 5, with the right chunk sitting in ranks 6–10. Penalizing 0.93 ** seen pushed later chunks of the same file further down (causing Q73 and Q6 to slip out of top 5).

- Repeated topic words beat distinct query-term coverage: In Q73 ("minimum vLLM version required for P2P NCCL connector"), overview chunks that repeat p2p and nccl many times outscored the actual answer chunk that matches minimum + version + p2p_nccl_connector. Rewarding unique query-term coverage fixes this across all same-file misses.

- Unmatched stem tokens in similar filenames: In Q75, data_parallel_deployment.md matched 3/3 stem tokens (100%), whereas expert_parallel_deployment.md matched only 2/3 (expert was unmatched). Weighting by stem precision separates them cleanly.



Recall: 87/86.9  94/91

🎯 Evaluation Results
========================================
📊 Questions evaluated: 100
📈 Recall@1: 0.680 (68.0%)
📈 Recall@3: 0.840 (84.0%)
📈 Recall@5: 0.870 (87.0%)
📈 Recall@10: 0.940 (94.0%)


🎯 Evaluation Results
========================================
📊 Questions evaluated: 99
📈 Recall@1: 0.586 (58.6%)
📈 Recall@3: 0.808 (80.8%)
📈 Recall@5: 0.869 (86.9%)
📈 Recall@10: 0.909 (90.9%)




Another test after small twiking
"bm25_b": 0.45,
Recall: 89/84 94/91

🎯 Evaluation Results
========================================
📊 Questions evaluated: 100
📈 Recall@1: 0.630 (63.0%)
📈 Recall@3: 0.830 (83.0%)
📈 Recall@5: 0.890 (89.0%)
📈 Recall@10: 0.940 (94.0%)


🎯 Evaluation Results
========================================
📊 Questions evaluated: 99
📈 Recall@1: 0.586 (58.6%)
📈 Recall@3: 0.818 (81.8%)
📈 Recall@5: 0.848 (84.8%)
📈 Recall@10: 0.919 (91.9%)




Another test after small twiking
"bm25_b": 0.60,

Recall: 87/83 94/91

Recall:
🎯 Evaluation Results
========================================
📊 Questions evaluated: 100
📈 Recall@1: 0.660 (66.0%)
📈 Recall@3: 0.830 (83.0%)
📈 Recall@5: 0.870 (87.0%)
📈 Recall@10: 0.940 (94.0%)


🎯 Evaluation Results
========================================
📊 Questions evaluated: 99
📈 Recall@1: 0.586 (58.6%)
📈 Recall@3: 0.808 (80.8%)
📈 Recall@5: 0.838 (83.8%)
📈 Recall@10: 0.919 (91.9%)



Final rerun with:
"bm25_b": 0.45,

Recall: 89/84.8 94/91.9


./moulinette-ubuntu evaluate_student_search_results   data/output/search_results/UnansweredQuestions/dataset_docs_public.json   data/datasets/AnsweredQuestions/dataset_docs_public.json   --k=10 --max_context_length=2000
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
\n\n ./moulinette-ubuntu evaluate_student_search_results   data/output/search_results/UnansweredQuestions/dataset_code_public.json   data/datasets/AnsweredQuestions/dataset_code_public.json   --k=10 --max_context_length=2000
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

uv run python data/output/scripts/analyze_misses.py

[Miss #1 | Q3] What method does vLLM's LLM class provide for generating embedding vectors from prompts?
  TRUTH : ['data/raw/vllm-0.10.1/docs/models/pooling_models.md (3619-4765)']
  TOP 1 : data/raw/vllm-0.10.1/docs/models/generative_models.md (943-2651)
  TOP 2 : data/raw/vllm-0.10.1/docs/getting_started/quickstart.md (1991-3863)
  TOP 3 : data/raw/vllm-0.10.1/docs/getting_started/quickstart.md (3596-5138)
  TOP 4 : data/raw/vllm-0.10.1/vllm/entrypoints/llm.py (51698-53697)
  TOP 5 : data/raw/vllm-0.10.1/docs/features/spec_decode.md (620-2595)

[Miss #2 | Q7] How is the number of placeholder feature tokens for an image calculated in vLLM's multimodal implementation?
  TRUTH : ['data/raw/vllm-0.10.1/docs/contributing/model/multimodal.md (9837-11737)']
  TOP 1 : data/raw/vllm-0.10.1/docs/contributing/model/multimodal.md (6389-8196)
  TOP 2 : data/raw/vllm-0.10.1/docs/contributing/model/multimodal.md (7423-8991)
  TOP 3 : data/raw/vllm-0.10.1/docs/design/mm_processing.md (543-1485)
  TOP 4 : data/raw/vllm-0.10.1/vllm/multimodal/processing.py (8269-10268)
  TOP 5 : data/raw/vllm-0.10.1/vllm/multimodal/processing.py (6533-8268)

[Miss #3 | Q18] What is the fastest matrix multiplication kernel in vLLM's torch compile autotuning for an 8x2048 by 2048x3072 matrix multiplication?
  TRUTH : ['data/raw/vllm-0.10.1/docs/design/torch_compile.md (10307-12199)']
  TOP 1 : data/raw/vllm-0.10.1/vllm/_custom_ops.py (30272-31891)
  TOP 2 : data/raw/vllm-0.10.1/vllm/_custom_ops.py (36050-37378)
  TOP 3 : data/raw/vllm-0.10.1/docs/design/torch_compile.md (12199-12744)
  TOP 4 : data/raw/vllm-0.10.1/vllm/model_executor/layers/fused_moe/moe_align_block_size.py (256-2255)
  TOP 5 : data/raw/vllm-0.10.1/vllm/_custom_ops.py (34205-36049)

[Miss #4 | Q42] Which model architectures support tensor parallelism in vLLM for the Llama family of models?
  TRUTH : ['data/raw/vllm-0.10.1/docs/models/supported_models.md (17942-19791)']
  TOP 1 : data/raw/vllm-0.10.1/docs/configuration/optimization.md (4250-5041)
  TOP 2 : data/raw/vllm-0.10.1/docs/configuration/optimization.md (5042-5718)
  TOP 3 : data/raw/vllm-0.10.1/docs/models/supported_models.md (30672-32657)
  TOP 4 : data/raw/vllm-0.10.1/docs/features/quantization/gguf.md (0-1831)
  TOP 5 : data/raw/vllm-0.10.1/docs/serving/parallelism_scaling.md (2951-4286)

[Miss #5 | Q76] What CUDA architectures are supported for Marlin MOE kernels in vLLM?
  TRUTH : ['data/raw/vllm-0.10.1/CMakeLists.txt (32779-34672)']
  TOP 1 : data/raw/vllm-0.10.1/CMakeLists.txt (34860-36834)
  TOP 2 : data/raw/vllm-0.10.1/vllm/model_executor/layers/quantization/utils/nvfp4_moe_support.py (0-1989)
  TOP 3 : data/raw/vllm-0.10.1/CMakeLists.txt (12195-14190)
  TOP 4 : data/raw/vllm-0.10.1/vllm/model_executor/layers/quantization/kernels/mixed_precision/marlin.py (805-2804)
  TOP 5 : data/raw/vllm-0.10.1/vllm/model_executor/layers/quantization/kernels/mixed_precision/marlin.py (0-804)

[Miss #6 | Q82] What are the two ways to format input when making requests to vLLM's classify endpoint?
  TRUTH : ['data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md (16632-18629)']
  TOP 1 : data/raw/vllm-0.10.1/docs/features/reasoning_outputs.md (1673-3269)
  TOP 2 : data/raw/vllm-0.10.1/examples/online_serving/opentelemetry/README.md (0-1935)
  TOP 3 : data/raw/vllm-0.10.1/docs/features/disagg_prefill.md (4986-5892)
  TOP 4 : data/raw/vllm-0.10.1/docs/features/structured_outputs.md (1847-3648)
  TOP 5 : data/raw/vllm-0.10.1/vllm/entrypoints/llm.py (55298-57297)

[Miss #7 | Q85] Which vLLM model architectures support LoRA fine-tuning?
  TRUTH : ['data/raw/vllm-0.10.1/docs/models/supported_models.md (12654-14537)']
  TOP 1 : data/raw/vllm-0.10.1/vllm/lora/models.py (0-1886)
  TOP 2 : data/raw/vllm-0.10.1/docs/features/lora.md (0-1881)
  TOP 3 : data/raw/vllm-0.10.1/vllm/lora/models.py (13608-15607)
  TOP 4 : data/raw/vllm-0.10.1/docs/features/lora.md (4075-4694)
  TOP 5 : data/raw/vllm-0.10.1/docs/features/lora.md (6100-8079)

[Miss #8 | Q90] What OpenAI APIs are supported by vLLM's OpenAI-compatible server?
  TRUTH : ['data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md (7569-9381)']
  TOP 1 : data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md (1953-3933)
  TOP 2 : data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md (3007-3959)
  TOP 3 : data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md (3960-5898)
  TOP 4 : data/raw/vllm-0.10.1/docs/getting_started/quickstart.md (9263-10779)
  TOP 5 : data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md (0-1952)

[Miss #9 | Q91] Where can I find a complete example of structured outputs in vLLM online serving?
  TRUTH : ['data/raw/vllm-0.10.1/docs/features/structured_outputs.md (5461-5535)']
  TOP 1 : data/raw/vllm-0.10.1/docs/features/structured_outputs.md (311-2299)
  TOP 2 : data/raw/vllm-0.10.1/docs/features/structured_outputs.md (10855-11963)
  TOP 3 : data/raw/vllm-0.10.1/examples/online_serving/structured_outputs/README.md (0-991)
  TOP 4 : data/raw/vllm-0.10.1/docs/features/structured_outputs.md (1847-3648)
  TOP 5 : data/raw/vllm-0.10.1/docs/features/structured_outputs.md (5537-6680)

Total misses at Recall@5: 9 / 100





Final Test Sequence:
# 1. Clean previous artifacts
rm -rf data/processed/* data/output/*

# 2. Full index with Contextual Headers, Dual-Form Tokenizer, & Semantic Embeddings (Bonus 1)
uv run python -m src index --max_chunk_size=2000 --semantic=True

# 3. Verify Incremental Indexing (Bonus 3 — should finish in <1s)
uv run python -m src index --max_chunk_size=2000 --semantic=True

# 4. Run Rerank-First Hybrid Search over both datasets (Bonus 2)
uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k=10 \
  --save_directory=data/output/search_results/UnansweredQuestions \
  --hybrid=True

uv run python -m src search_dataset \
  --dataset_path=data/datasets/UnansweredQuestions/dataset_code_public.json \
  --k=10 \
  --save_directory=data/output/search_results/UnansweredQuestions \
  --hybrid=True

# 5. Evaluate final Recall@k with moulinette-ubuntu
./moulinette-ubuntu evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k=10 --max_context_length=2000

./moulinette-ubuntu evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_code_public.json \
  data/datasets/AnsweredQuestions/dataset_code_public.json \
  --k=10 --max_context_length=2000

# 6. Verify Query Expansion (Bonus) and Caching speedup (Bonus 4)
time uv run python -m src search "How to enable tp and kv cache?" --k=5 --expand=True
time uv run python -m src search "How to enable tp and kv cache?" --k=5 --expand=True

# 7. Launch Local HTTP API & Web UI (Bonus 5)
uv run python -m src serve --host=127.0.0.1 --port=8000



# 8. Test Misses
uv run python data/output/scripts/analyze_misses.py




Ran list scripts in data/output/scripts/
Analyzed analyze_misses.py:L1-101

[analyze_misses.py](file:///home/denis/PROJECTS/ML04/RAG/Code_/data/output/scripts/analyze_misses.py) is a diagnostic script that identifies **which questions failed `Recall@5`** by comparing your search output JSON (`StudentSearchResults`) against the ground-truth `AnsweredQuestions` JSON.

### 1. What It Identifies & Tests
- **Missed questions at top-$k$ (`k=5`):** It pairs each predicted entry with its corresponding ground-truth entry (via `zip(preds, truths)`) and tests whether **any** of the top-$k$ `retrieved_sources` matches **any** ground-truth `sources` entry (`hit = any(_spans_overlap(ps, ts) ...)`).
- **Diagnostic output:** Whenever `not hit`, it increments `misses` and prints the question text, the expected `TRUTH` file paths and character spans, and the `TOP 1..k` predicted file paths and spans, followed by `Total misses at Recall@5: <misses> / <total>`.

### 2. Core Comparison (`_spans_overlap`)
In [`_spans_overlap`](file:///home/denis/PROJECTS/ML04/RAG/Code_/data/output/scripts/analyze_misses.py#L24-L36), two source spans count as a match **if and only if**:
1. **Path match:** After normalizing `\` to `/`, one `file_path` ends with the other:
   ```python
   p_path.endswith(t_path) or t_path.endswith(p_path)
   ```
2. **Character-range overlap:** The two `[first_character_index, last_character_index]` intervals intersect by at least 1 character:
   ```python
   max(p_start, t_start) < min(p_end, t_end)
   ```

*(Note: unlike `moulinette-ubuntu`, which checks an IoU > 0.05 threshold and exact `file_path` equality, `analyze_misses.py` uses any positive character overlap and suffix-based path matching as a fast local diagnostic.)*







In this codebase, `--hybrid=True` (`"hybrid_method": "rrf"`) and `--rerank=True` operate at **different stages** of the pipeline and use **different model architectures**:

| Aspect | `--hybrid=True` + `"hybrid_method": "rrf"` | `--rerank=True` (`CrossEncoderReranker`) |
| :--- | :--- | :--- |
| **Pipeline stage** | **First-stage retrieval & fusion** ([hybrid.py](file:///home/denis/PROJECTS/ML04/RAG/Code_/src/retrieval/hybrid.py#L83-L92)) | **Second-stage candidate refinement** ([reranker.py](file:///home/denis/PROJECTS/ML04/RAG/Code_/src/retrieval/reranker.py#L66-L113)) |
| **Models / signals** | BM25 lexical + `all-MiniLM-L6-v2` **bi-encoder** (precomputed chunk embeddings) | `cross-encoder/ms-marco-MiniLM-L-6-v2` **cross-encoder** |
| **How it scores** | Runs BM25 and vector search independently (`pool_k = max(k * 5, 50)`), then fuses by **rank position**: $\sum \frac{\text{weight}}{60 + \text{rank}}$ | Reads raw chunk text from disk and runs joint cross-attention over every `(query, chunk)` pair |
| **Can find chunks with 0 keyword overlap?** | **Yes** — `vector_index.search()` searches all dense embeddings independently of BM25 | **No** — it only reorders the top `max(k, 25)` candidates already returned by BM25 (or hybrid) |
| **Prerequisites** | Requires semantic index (`index --semantic=True`); otherwise warns and falls back to BM25 | Works with **BM25 alone** (`--hybrid=False`) or combined with hybrid (`--hybrid=True --rerank=True`) |
| **Query-time cost** | Fast on CPU (encodes 1 query + matrix multiply) | Slower on CPU (reads up to 25 files/spans from disk + 25-pair transformer forward pass) |

### In short
- **`--hybrid=True` + `"rrf"`** widens **recall** by combining keyword ranking (BM25) and semantic ranking (bi-encoder) into one candidate list.
- **`--rerank=True`** improves **precision/ordering** of the top `max(k, 25)` candidates by reading the actual text and scoring query–chunk interaction directly.
- They are **complementary**: you can run `--rerank=True` alone on top of BM25, `--hybrid=True` alone, or both together (`--hybrid=True --rerank=True`).
