# RAG against the machine

# Cache routing (HF_HOME, UV_CACHE_DIR) is handled dynamically
# via user dotfiles (.zshrc/.bashrc) to free up the system cache

NAME	= RAG
SHELL	= /bin/bash

# Toolchain
PYTHON	= uv run python
FLAKE8	= uv run flake8
MYPY	= uv run mypy

# Directories
SRC_DIR	= src

# Launching
.PHONY: all
all: run

# Installation (-f: file, -nt: newer than)
.PHONY: install
install:
		@if [[ ! -f .install_stamp || \
		pyproject.toml -nt .install_stamp || \
		uv.lock -nt .install_stamp ]]; then \
		echo "Installing project dependencies using uv..."; \
		uv sync --all-groups; \
		touch .install_stamp; \
	else \
		echo "Nothing to do: everything is already setup."; \
	fi

# Execution
.PHONY: run
run: install
	@echo "Running RAG CLI..."
	$(PYTHON) -m $(SRC_DIR) index

# Debugging
.PHONY: debug
debug: install
	@echo "Running RAG CLI in Debug Mode..."
	$(PYTHON) -m pdb -m $(SRC_DIR) index

# Validation
.PHONY: lint
lint:
	@echo "Running Flake8..."
	$(FLAKE8) $(SRC_DIR)
	@echo "Running MyPy..."
	$(MYPY) $(SRC_DIR) \
		--warn-return-any \
		--warn-unused-ignores \
		--ignore-missing-imports \
		--disallow-untyped-defs \
		--check-untyped-defs

.PHONY: lint-strict
lint-strict:
	@echo "Running strict MyPy..."
	$(FLAKE8) $(SRC_DIR)
	$(MYPY) $(SRC_DIR) --strict

# Cleanup
.PHONY: clean
clean:
	@echo "Cleaning cache files..."
	rm -rf .mypy_cache
	rm -rf .pytest_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

.PHONY: fclean
fclean: clean
	@echo "Performing deep clean..."
	rm -rf .venv
	rm -f .install_stamp

.PHONY: re
re: fclean all
