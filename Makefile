# RAG against the machine

# Cache routing (HF_HOME, UV_CACHE_DIR) is handled dynamically
# via user dotfiles (.zshrc/.bashrc) to free up the system cache

# Master external directory for all dependencies
export EXTERNAL_DIR := ../External

# Route vLLM and LLM downloads to a designated partition
export HF_HOME := $(EXTERNAL_DIR)/hf_cache

#Route uv's package download cache dir (bypasses ~/.cache/uv/)
export UV_CACHE_DIR := $(EXTERNAL_DIR)/uv_cache

# 3. Create the virtual environment here
export UV_PROJECT_ENVIRONMENT := $(EXTERNAL_DIR)/venv

.PHONY: install run debug clean fclean lint lint-strict

install:
	uv sync --all-groups

run:
	uv run python -m src

debug:
	uv run python -m pdb -m src

clean:
	rm -rf .mypy_cache
	rm -rf .pytest_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

fclean: clean
	rm -rf $(UV_PROJECT_ENVIRONMENT)

# Linting
lint:
	uv run flake8 .
	uv run mypy . \
	--warn-return-any \
	--warn-unused-ignores \
	--ignore-missing-imports \
	--disallow-untyped-defs \
	--check-untyped-defs

lint-strict:
	uv run flake8 .
	uv run mypy . --strict
