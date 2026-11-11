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
json, hashlib, pathlib, re,

Notes:

Step 1: Project Directory Setup & Makefile

Step 2: Core Data Models (src/models.py)
Definision of pydantic key models for data validation

Step 3: Corpus Traversal Testing (traveral.py)
Cross-platform compatibilty: Thanks to pathlib and Path objects, there is cross-platform compatibility: same code works on Windows, Linux, macOS.
Incremental indexing: comparing hashes with a saved state, avoiding reduntant indenxing.
Stable change detection: MD5 hashes catch edits, deletions and renamed content reliabily.

Step 4: Syntax-aware chunking for corpus files
    Validate params: max_size and overlap.
    Split text into splits based on regex.
    Chunking:
    Cut up a large split into max_size chunks.
    Accumulate smaller chunks up to max_size.
    Roll back by overlap and start at lowest nearest split point.

Step 5: Aggregator of input data for BM25 lexical indexing
	Tokenizing words.
		Replace all non-alphanums with spaces, splits up snake_case
		Adds wall words to tokens, ensuring adding of lower-case camelcase
		Detect camelCase in words and split them up and add them to tokens.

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
