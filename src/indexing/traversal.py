"""
Corpus file traversal, MD5 hashing, and incremental diffing.
Filters files by allowed extensions and normalizes paths relative to cwd.
    Filters out heavy binaries and unsupported files.
    Computes MD5 hashes of each file's contents.
    Compares hashes to detect changes in the corpus.
"""

import hashlib
import json
from pathlib import Path
from tqdm import tqdm


def compute_file_hash(file_path: Path) -> str:
    """Compute the MD5 hash of a file's contents in 4 KB chunks."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(4096), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def normalize_corpus_path(file_path: Path, cwd_resolved: Path) -> str:
    """Return a POSIX path relative to cwd when possible."""
    file_resolved = file_path.resolve()
    if file_resolved.is_relative_to(cwd_resolved):
        return file_resolved.relative_to(cwd_resolved).as_posix()
    return file_path.as_posix()


def load_index_state(state_path: Path) -> dict[str, str]:
    """Load previous indexing state (file hashes) from JSON."""
    if not state_path.exists():
        return {}
    try:
        with open(state_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items()}
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}
    return {}


def save_index_state(state_file: Path, state: dict[str, str]) -> None:
    """Atomically save the current indexing state to JSON."""
    state_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_file.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=4)
    tmp_path.replace(state_file)


def scan_corpus(
    raw_dir: Path,
    allowed_exts: set[str],
    previous_state: dict[str, str],
    show_progress: bool = True,
) -> tuple[
    list[tuple[Path, str]],
    list[tuple[Path, str]],
    list[str],
    dict[str, str],
]:
    """
    Traverse raw_dir and diff against previous_state.

    Returns:
        all_files: All valid (file_path, stored_path) pairs.
        changed_files: New or modified (file_path, stored_path) pairs.
        deleted_paths: Previously indexed stored_paths no longer present.
        current_state: Mapping of stored_path -> md5_hash.
    """
    cwd_resolved = Path.cwd().resolve()
    all_files: list[tuple[Path, str]] = []
    changed_files: list[tuple[Path, str]] = []
    current_state: dict[str, str] = {}

    if not raw_dir.exists() or not raw_dir.is_dir():
        return all_files, changed_files, [], current_state

    candidates = [
        file_path
        for file_path in raw_dir.rglob("*")
        if file_path.is_file()
        and file_path.suffix.lower() in allowed_exts
    ]

    for file_path in tqdm(
        candidates,
        desc="Traversing",
        unit="file",
        disable=not show_progress,
    ):
        stored_path = normalize_corpus_path(file_path, cwd_resolved)
        try:
            file_hash = compute_file_hash(file_path)
        except OSError:
            continue

        current_state[stored_path] = file_hash
        all_files.append((file_path, stored_path))
        if previous_state.get(stored_path) != file_hash:
            changed_files.append((file_path, stored_path))

    deleted_paths = [
        path
        for path in previous_state
        if not path.startswith("__") and path not in current_state
    ]
    return all_files, changed_files, deleted_paths, current_state


def main() -> None:
    """Test traversal and incremental diffing on a temporary directory."""
    test_dir = Path("data/raw/test_traversal")
    test_dir.mkdir(parents=True, exist_ok=True)
    py_file = test_dir / "example.py"
    py_file.write_text("print('Hello world!')", encoding="utf-8")

    state_file = Path("data/processed/test_state.json")
    exts = {".py", ".md", ".txt"}

    _, changed, deleted, state = scan_corpus(test_dir, exts, {})
    print(f"Run 1 -> changed: {len(changed)}, deleted: {len(deleted)}")
    save_index_state(state_file, state)

    prev = load_index_state(state_file)
    _, changed, deleted, _ = scan_corpus(test_dir, exts, prev)
    print(f"Run 2 -> changed: {len(changed)}, deleted: {len(deleted)}")

    py_file.unlink()
    test_dir.rmdir()
    if state_file.exists():
        state_file.unlink()


if __name__ == "__main__":
    main()

"""
def main() -> None:
    Tests traversal and incremental logic.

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

"""
