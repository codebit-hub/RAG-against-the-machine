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

import sys
from pathlib import Path

from src.indexing.idf import BM25Index
from src.models import MinimalSource


class ContextBuildError(Exception):
    """Raised when no valid context can be extracted for a query."""


def _resolve_source_file(
    file_path: str, repo_path: Path | None
) -> Path | None:
    """Resolves relative path or falls back to repo_path."""

    if not file_path or "\x00" in file_path:
        return None

    candidate = Path(file_path)

    try:
        if candidate.is_absolute():
            if repo_path is None:
                return candidate if candidate.is_file() else None
            repo_resolved = repo_path.resolve()
            cand_resolved = candidate.resolve()
            if not cand_resolved.is_relative_to(repo_resolved):
                return None
            return cand_resolved if cand_resolved.is_file() else None

        if repo_path is not None:
            repo_resolved = repo_path.resolve()
            joined = (repo_resolved / candidate).resolve()
            if not joined.is_relative_to(repo_resolved):
                return None
            if joined.is_file():
                return joined

        return candidate if candidate.is_file() else None
    except OSError:
        return None


def build_context_from_sources(
        sources: list[MinimalSource],
        max_context_chars: int = 12000,
        repo_path: Path | None = None
) -> str:
    """Build LLM context from MinimalSource objects."""

    # Raise ContextBuildError if no readable context is found.
    if not sources:
        raise ContextBuildError("No relevant context found in the corpus.")

    context_blocks: list[str] = []
    current_char_count = 0

    for src in sources:
        source_file = _resolve_source_file(src.file_path, repo_path)
        if source_file is None:
            print(
                f"Warning: Source file '{src.file_path}' is missing or "
                "inaccessible; no grounded answer can be provided for it.",
                file=sys.stderr,
            )
            continue

        try:
            source_text = source_file.read_text(encoding="utf-8")

            raw_chunk = source_text[
                src.first_character_index:src.last_character_index + 1
            ].strip()

            if not raw_chunk:
                continue

            block = f"--- File: {src.file_path} ---\n{raw_chunk}\n"
            if current_char_count + len(block) > max_context_chars:
                break

            context_blocks.append(block)
            current_char_count += len(block)

        except (OSError, UnicodeDecodeError) as err:
            print(
                f"Warning: Cannot read source file '{src.file_path}' "
                f"({err}); skipping for grounded context.",
                file=sys.stderr,
            )
            continue

    if not context_blocks:
        raise ContextBuildError(
            "No readable context blocks could be extracted."
        )

    return "\n".join(context_blocks)


def build_context_string(
        results: list[tuple[str, float]],
        index: BM25Index,
        repo_path: Path,
        max_context_chars: int = 12000
) -> str:
    """Extracts text of retrieved chunks and injects it into LLM prompt."""

    # Check: No search matches provide fallback message for LLM
    if not results:
        raise ContextBuildError(
            "No relevant context found in the corpus."
        )

    # Extracts retreived chunks for injecting into LLM prompt
    sources: list[MinimalSource] = []

    for chunk_id, _ in results:
        # Check: Outdata index
        if chunk_id not in index.chunk_metadata:
            continue

        meta = index.chunk_metadata[chunk_id]

        sources.append(
            MinimalSource(
                file_path=str(meta.get("file_path", "Unknown")),
                first_character_index=int(
                    meta.get("first_character_index", 0)),
                last_character_index=int(
                    meta.get("last_character_index", 0))
            )
        )

    return build_context_from_sources(
        sources, max_context_chars, repo_path
    )


def format_rag_prompt(
    question: str,
    context: str
) -> list[dict[str, str]]:
    """
    Constructs the OpenAI-compatible message history.
    Enforces a strict grounding constraint on the LLM.
    """

    system_instruction = (
        "You are a concise software engineering assistant. "
        "Answer the user's question using ONLY facts from the provided "
        "context below.\n\n"
        "Rules:\n"
        "1. Answer directly from the relevant snippets in the context, "
        "even if other snippets are unrelated.\n"
        "2. Only say you do not have enough information if the context "
        "truly contains nothing relevant to the question.\n"
        "3. Cite the relevant file path(s) in your answer.\n"
        "4. Be concise and direct without introductory filler.\n\n"
        f"Context:\n{context}"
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

    try:
        context = build_context_string(mock_results, index, repo_path)
    except ContextBuildError as err:
        print(f"Context error: {err}")
        return

    messages = format_rag_prompt("What does the main function do?", context)

    print("--- Generated Context ---")
    print(context)

    print("\n--- Final LLM Messages ---")
    for msg in messages:
        print(f"Role: {msg['role']}")
        print(f"Content:\n{msg['content']}\n")


if __name__ == "__main__":
    main()
