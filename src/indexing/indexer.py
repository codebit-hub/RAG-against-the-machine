"""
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
"""

import sys
from pathlib import Path

from src.indexing.traversal import get_files_to_process, save_index_state
from src.indexing.chunking import (
    chunk_python, chunk_markdown, chunk_fallback
)
from src.indexing.idf import BM25Index


def check_writable(output_dir: Path) -> None:
    """Fail-fast: ensures valid output write permissions and space."""

    output_dir.mkdir(parents=True, exist_ok=True)
    test_file = output_dir / ".write_test"

    try:
        test_file.touch()
        test_file.unlink()
    except OSError as err:
        print("Crititcal Error: "
              f"Cannot write to {output_dir}. {err}", file=sys.stderr)
        sys.exit(1)


def build_index(repo_path: Path, output_dir: Path) -> None:
    """
    Build BM25 index for the repository.
    Use incremental traversal to skip unchanged files.
    If file changes detected, rebuilds index from curr state.
    """

    # Fail-fast check: output_dir write permission check
    check_writable(output_dir)

    # Output files
    state_file = output_dir / "index_state.json"
    index_file = output_dir / "bm25_index.json"

    # Check for changes using MD5 hashing engine
    files_to_process, current_state = get_files_to_process(
        repo_path, state_file
    )

    if not files_to_process:
        print("No files modified. Index is up to date.")
        return

    print(f"Detected {len(files_to_process)} changed file(s).")
    print("Rebuilding index to ensure accurate IDF scores...")

    index = BM25Index()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Iterate over all valid files in curr repo state
    # Usage of list(current_state.keys()) removes unresolved deleted files
    for rel_path_str in list(current_state.keys()):
        abs_path = repo_path / rel_path_str

        try:
            text = abs_path.read_text(encoding="utf-8")
        except Exception as err:
            print(f"Warning: Could not read {rel_path_str}: {err}")
            # Check: unreadable file is removed from indexing
            del current_state[rel_path_str]
            continue

        # Route to correct chunking strategy
        if abs_path.suffix == ".py":
            chunks = chunk_python(text)
        elif abs_path.suffix == ".md":
            chunks = chunk_markdown(text)
        else:
            chunks = chunk_fallback(text)

        # Process chunks and add them to inverted index
        for start_idx, end_idx in chunks:
            # Create deterministic unique ID for a chunk
            chunk_id = f"{rel_path_str}_{start_idx}_{end_idx}"
            chunk_text = text[start_idx:end_idx + 1]

            index.add_chunk(
                chunk_id=chunk_id,
                text=chunk_text,
                start_idx=start_idx,
                end_idx=end_idx,
                file_path=rel_path_str
            )
    # Serialize to disk
    index.build()
    index.save(index_file)
    save_index_state(state_file, current_state)

    print(f"Successfully indexed {len(current_state)} total files.")


def main() -> None:
    """Tests the orchistration pipeline."""

    # Setup a mock repository
    test_repo = Path("data/raw/test_repo")
    test_repo.mkdir(parents=True, exist_ok=True)

    py_file = test_repo / "main.py"
    py_file.write_text("def hello_world():\n    pass", encoding="utf-8")

    md_file = test_repo / "README.md"
    md_file.write_text("# Test Repo\n\nThis is a test.", encoding="utf-8")

    output_dir = Path("data/processed")

    print("---Run 1: Initial Indexing ---")
    build_index(test_repo, output_dir)

    print('\n----Run 2: Incremental Check (should be skippped) ---')
    build_index(test_repo, output_dir)

    # print("\n--- Run 3: Modifying a file ---")
    # py_file.write_text(
    #   "def hello_world():\n    print('hi')", encoding="utf-8"
    # )
    # build_index(test_repo, output_dir)

    # Cleanup
    # py_file.unlink()
    # md_file.unlink()
    # test_repo.rmdir()

    # state_file = output_dir / "index_state.json"
    # if state_file.exists():
    #     state_file.unlink()

    # index_file = output_dir / "bm25_index.json"
    # if index_file.exists():
    #     index_file.unlink()


if __name__ == "__main__":
    main()
