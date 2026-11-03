"""
Corpus file traversal and incremental indexing router.
It filters out heavy binaries and unsupported files.
It computes MD5 hashes of each file's contents.
It compareds hashes to detect changes in the corpus.
"""

import hashlib
import json
from pathlib import Path


# Exlcude unsupported extensions to avoid parsing
# large binaries, keeping ingestion under 5 min.
ALLOWED_EXTENSIONS: set[str] = {
    ".py", ".md", ".txt", ".rst",
    ".cpp", ".cc", ".cu", ".h",
    ".toml", ".yaml", ".json", ".sh"
}


def compute_file_hash(file_path: Path) -> str:
    """Computes MD5 hash of a file's contents."""

    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        # Read in 4 KB chunks to avoid memory limits with large files
        for chunk in iter(lambda: f.read(4096), b""):
            hasher.update(chunk)
        return hasher.hexdigest()


def load_index_state(state_path: Path) -> dict[str, str]:
    """Load previous indexing state (file hashes)."""

    if not state_path.exists():
        return {}

    with open(state_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        # Type-chekcing the loaded JSON
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items()}

    return {}


def save_index_state(state_path: Path, state: dict[str, str]) -> None:
    """Save the current indexing state."""

    state_path.parent.mkdir(parents=True, exist_ok=True)

    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=4)


def get_files_to_process(
        raw_dir: Path,
        state_path: Path
) -> tuple[list[Path], dict[str, str]]:
    """Traverse directory and return only files to be indexed."""

    previous_state = load_index_state(state_path)
    current_state: dict[str, str] = {}
    files_to_process: list[Path] = []

    if not raw_dir.exists():
        print(f"Warning: Directory {raw_dir} does not exist.")
        return files_to_process, current_state

    for file_path in raw_dir.rglob("*"):
        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in ALLOWED_EXTENSIONS:
            continue

        file_hash = compute_file_hash(file_path)
        # Store relative path as a string for JSON serialization
        rel_path = str(file_path.relative_to(raw_dir))
        current_state[rel_path] = file_hash
        print(f"rel_path: {rel_path} and hash: {current_state[rel_path]}")

        # if the file is new or modified, add it to the list
        if previous_state.get(rel_path) != file_hash:
            files_to_process.append(file_path)

    return files_to_process, current_state


def main() -> None:
    """Tests traversal and incremental logic."""

    test_dir = Path("data/raw/test_corpus")
    test_dir.mkdir(parents=True, exist_ok=True)

    test_file1 = test_dir / "example.py"
    test_file2 = test_dir / "example.md"
    test_file3 = test_dir / "example.txt"
    test_file1.write_text("print('Hello world!')", encoding="utf-8")
    test_file2.write_text("## Hello world!\n", encoding="utf-8")
    test_file3.write_text("This is simple text.", encoding="utf-8")

    state_file = Path("data/processed/index_state.json")

    print("--- First run (should process all files) ---")

    files, states = get_files_to_process(test_dir, state_file)
    print(f"files: {files}, state: {states}")

    for f in files:
        print(f"File to index: {f}")

    save_index_state(state_file, states)

    print("\n--- Second run (should process nothing) ---")
    files, states = get_files_to_process(test_dir, state_file)

    if not files:
        print("No files changed. Incremental indexing works!")

    print("\n--- Modifying file and running third time ---")
    test_file1.write_text("def hello():\n    pass", encoding="utf-8")
    files, states = get_files_to_process(test_dir, state_file)
    for f in files:
        print(f"Needs processing: {f}")

    # Clean up test environment
    test_file1.unlink()
    test_file2.unlink()
    test_file3.unlink()
    test_dir.rmdir()
    if state_file.exists():
        state_file.unlink()


if __name__ == "__main__":
    main()
