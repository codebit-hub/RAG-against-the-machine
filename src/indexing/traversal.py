"""
Corpus file traversal, MD5 hashing, and incremental diffing.
    Computes MD5 hexadecimal hash for each file (32-char/128 bit).
    Converts file path to posix '/' format.
    Loads previous index_state (file_hashes: file_path: hash) from JSON.
    Saves index_state automically to tmp_path, then renames as state.
    Processes corpus files:
        Filters files by allowed extensions, normalizes paths relative to cwd.
        Computes MD5 hashes of each file's contents.
        Compares hashes to detect changes in the corpus.
        Only returns states: all, changed, deleted file paths, curr_state.
"""

import hashlib
import json
from pathlib import Path
from tqdm import tqdm


def compute_file_hash(file_path: Path) -> str:
    """Compute the MD5 hash of a file's contents in 4 KB chunks."""

    # Creates md5 hash object, reads file in bytes
    try:
        hasher = hashlib.md5()
        with open(file_path, "rb") as handle:
            for chunk in iter(lambda: handle.read(4096), b""):
                hasher.update(chunk)

        # Returns hexadecimal hash for the file:
        # d41d8cd98f00b204e9800998ecf8427e
        return hasher.hexdigest()

    except OSError:
        raise


def normalize_corpus_path(file_path: Path, cwd_resolved: Path) -> str:
    """Return a POSIX path relative to cwd when possible."""

    # Resolves path into an absolute path, incl. symb.links
    try:
        file_resolved = file_path.resolve()
    except OSError:
        return file_path.as_posix()

    # cwd - project root directory /home/user/project
    # If file is within cwd, converts file path relative to cwd
    # .as_posix() uses / separators, even on Windows
    # returns only relative path: data/raw/repo/file.py as posix

    if file_resolved.is_relative_to(cwd_resolved):
        return file_resolved.relative_to(cwd_resolved).as_posix()

    # relative path: data/raw/repo/filename.py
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

    # Ensures parent directory exists
    state_file.parent.mkdir(parents=True, exist_ok=True)

    # Atomically saves to tmp, defending against manual save abort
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

    # Create empty state objects
    cwd_resolved = Path.cwd().resolve()
    all_files: list[tuple[Path, str]] = []
    changed_files: list[tuple[Path, str]] = []
    current_state: dict[str, str] = {}

    # Check if raw_dir exists, if not return all empty
    if not raw_dir.exists():
        raise FileNotFoundError(f"Corpus directory '{raw_dir}' not found.")
    if not raw_dir.is_dir():
        raise NotADirectoryError(
            f"Corpus path '{raw_dir}' is not a directory."
        )

    # Collects candiate file paths from all subdirectories
    candidates = [
        file_path
        for file_path in raw_dir.rglob("*")
        if file_path.is_file()
        and file_path.suffix.lower() in allowed_exts
    ]

    # Processes file_paths, normalizes them, check states, filters them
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

    # Collects deleted file paths
    # Ignores reserved state entries with keys "__file"
    deleted_paths = [
        path
        for path in previous_state
        if not path.startswith("__") and path not in current_state
    ]

    # Returns all states
    return all_files, changed_files, deleted_paths, current_state


def main() -> None:
    """Test traversal and incremental diffing on a temporary directory."""

    test_dir = Path("data/raw/test_repo")
    test_dir.mkdir(parents=True, exist_ok=True)
    py_file = test_dir / "example.py"
    py_file.write_text("print('Hello world!')", encoding="utf-8")

    state_file = Path("data/processed/test_state.json")
    exts = {".py", ".md", ".txt"}

    all_files, changed, deleted, state = scan_corpus(test_dir, exts, {})
    print(
        f"Run 1 -> all: {len(all_files)}, "
        f"changed: {len(changed)}, deleted: {len(deleted)}")
    save_index_state(state_file, state)

    prev = load_index_state(state_file)
    all_files, changed, deleted, _ = scan_corpus(test_dir, exts, prev)
    print(
        f"Run 2 -> all {len(all_files)}, "
        f"changed: {len(changed)}, deleted: {len(deleted)}")

    py_file.unlink()
    # test_dir.rmdir()
    # if state_file.exists():
    #     state_file.unlink()


if __name__ == "__main__":
    main()
