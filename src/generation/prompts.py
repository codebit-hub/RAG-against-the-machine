"""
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
    """

from pathlib import Path

from src.indexing.idf import BM25Index


def build_context_string(
        results: list[tuple[str, float]],
        index: BM25Index,
        repo_path: Path,
        max_context_chars: int = 12000
) -> str:
    """Extracts text of retrieved chunks and injects it into LLM prompt."""

    # Check: No search matches provide fallback message for LLM
    fallback_message = "No releveant context found in the corpus."

    if not results:
        return fallback_message

    # Extracts retreived chunks for injecting into LLM prompt
    context_blocks = []
    current_char_count = 0

    for _, (chunk_id, _) in enumerate(results, 1):
        # Check: Outdata index
        if chunk_id not in index.chunk_metadata:
            continue

        metadata = index.chunk_metadata.get(chunk_id, {})
        file_path = str(metadata.get("file_path", "Unknown"))
        char_start = int(metadata.get("first_character_index", 0))
        char_end = int(metadata.get("last_character_index", 0))

        try:
            source_file = repo_path / file_path
            source_text = source_file.read_text(encoding="utf-8")

            # Check: Ghost Edit: text ouf of range - empty
            raw_chunk = source_text[char_start:char_end + 1].strip()
            if not raw_chunk:
                continue

            # Format raw chunk text so LLM knows the source file
            block = f"--- File: {file_path} ---\n{raw_chunk.strip()}\n"

            # Check: LLM's max content range limit overflow
            if current_char_count + len(block) > max_context_chars:
                print(
                    "Notice: LLM's context limit reached. "
                    f"Truncating results to {max_context_chars} symbols."
                )
                break

            context_blocks.append(block)
            current_char_count += len(block)

        except (OSError, UnicodeDecodeError):
            # Check: corrupted source file; ignore it from injection
            continue

    # Check: Complete context collapse: empty context results
    if not context_blocks:
        return fallback_message

    return "\n".join(context_blocks)


def format_rag_prompt(
    question: str,
    context: str
) -> list[dict[str, str]]:
    """
    Constructs the OpenAI-compatible message history.
    Enforces a strict grounding constraint on the LLM.
    """

    system_instruction = (
        "You are a strict, concise software engineering assistant. "
        "Answer the user's question "
        "based EXCLUSIVELY on the provided codebase context.\n\n"
        "Rules:\n"
        "1. If the answer is not in the context, reply exactly: "
        "'I cannot answer this based on the provided context.'\n"
        "2. Do not use outside knowledge or hallucinate file names.\n"
        "3. Cite the relevant files in your explanation.\n"
        "4. Be extremely concise. Provide the direct answer "
        "without introductory filler."
        f"{context}"
    )

    return [
        {
            "role": "system",
            "content": system_instruction
        },
        {
            "role": "user",
            "content": question
        }
    ]


def main() -> None:
    """Tests context builder and prompt formatting."""

    index_path = Path("data/processed/bm25_index.json")
    repo_path = Path("data/raw/test_repo")

    if not index_path.exists():
        print("Run src.indexing.indexer first.")
        return

    index = BM25Index.load(index_path)

    mock_results = [("main.py_0_26", 1.25)]

    context = build_context_string(mock_results, index, repo_path)
    messages = format_rag_prompt("What does the main function do?", context)

    print("--- Generated Context ---")
    print(context)

    print("\n--- Final LLM Messages ---")
    for msg in messages:
        print(f"Role: {msg['role']}")
        print(f"Content:\n{msg['content']}\n")


if __name__ == "__main__":
    main()
