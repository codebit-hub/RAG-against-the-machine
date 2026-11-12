"""Orchestrates traversal, chunking and BM25 indexing."""


from pathlib import Path

from src.indexing.traversal import get_files_to_process, save_index_state
from src.indexing.chunking import (
	chunk_python, chunk_markdown, chunk_fallback
)
from src.indexing.idf import BM25Index


def build_index(repo_path: Path, output_dir: Path) -> None:
	"""
	Build BM25 index for the repository.
	Use incremental traversal to skip unchanged files.
	If file changes detected, rebuilds index from curr state.
	"""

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
	for rel_path_str in current_state.keys():
		abs_path = repo_path / rel_path_str

		try:
			text = abs_path.read_text(encoding="utf-8")
		except Exception as err:
			print(f"Warning: Could not read {rel_path_str}: {err}")
			continue

		# Route to correct chunking strategy
		if abs_path.suffix == ".py":
			chunks = chunk_python(text)
		elif abs_path.suffix == ".md":
			chunks = chunk_markdown(text)
		else:
			chunks = chunk_fallback(text)

		# Process chunks and add them to inverted index
