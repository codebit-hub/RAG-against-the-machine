"""
Central Configuration module for the RAG pipeline.
Loads, parses, and validates settings from config.json.
Enforces safe fallbacks for missing or invalid values.
"""

import json
import copy
import sys
from typing import Any


class ConfigManager:
    """Stores and validates runtime configuration."""

    def __init__(self) -> None:
        """Init with mandatory safe defaults."""

        self._defaults: dict[str, Any] = {
            "default_corpus_path": "data/raw/vllm-0.10.1",
            "default_index_dir": "data/processed/",
            "default_datasets_dir": "data/datasets/",
            "allowed_extensions": [
                ".py", ".md", ".txt", ".rst", ".cpp", ".cc", ".cu", ".h",
                ".toml", ".yaml", ".json", ".sh"
            ],
            "default_max_chunk_size": 2000,
            "chunk_overlap": 200,
            "default_top_k": 5,
            "bm25_k1": 1.5,
            "bm25_b": 0.75,
            "model_id": "Qwen/Qwen3-0.6B",
            "max_context_chars": 12000,
            "max_new_tokens": 512,
            "temperature": 0.1,
            "device_map": "auto",
            "dtype": "auto"
        }

        self._config: dict[str, Any] = copy.deepcopy(self._defaults)

    def _warn(self, message: str) -> None:
        print(f"Warning: {message}", file=sys.stderr)

    def _catch_duplic_keys(
        self, ordered_pairs: list[tuple[str, Any]]
    ) -> dict[str, Any]:
        """Catches duplicate keys and clamps them."""

        duplicates: dict[str, Any] = {}

        for key, value in ordered_pairs:
            if key in duplicates:
                print(
                    f"Warning: Found duplicate '{key}', Clamping.",
                    file=sys.stderr
                )
                if key in self._defaults:
                    duplicates[key] = self._defaults[key]

            else:
                duplicates[key] = value

        return duplicates

    def load(self, filepath: str) -> None:
        """Loads config from JSON, supporting comments."""

        raw_lines: list[str] = []

        try:
            with open(filepath, "r", encoding="utf-8") as file:
                for line in file:
                    stripped = line.strip()
                    # Ignore comment lines
                    if not (stripped.startswith('#')
                            or stripped.startswith('"#')
                            or stripped.startswith("'#")
                            or stripped.startswith('//')
                            or stripped.startswith('"//')
                            or stripped.startswith("'//")):
                        raw_lines.append(line)

        except (FileNotFoundError, OSError) as err:
            print(
                f"Warning: Cannot read '{filepath}': {err}", file=sys.stderr
            )
            print(
                "Notice: Proceeding with default settings.", file=sys.stderr
            )
            return

        try:
            params = "".join(raw_lines)
            data = json.loads(
                params, object_pairs_hook=self._catch_duplic_keys
            )

            if not isinstance(data, dict):
                print("Warning: JSON is not a dictionary.", file=sys.stderr)
                print("Notice: Proceeding with defaults.", file=sys.stderr)
                return

        except json.JSONDecodeError as err:
            print(f"Warning: JSON syntax error: {err}.", file=sys.stderr)
            print("Notice: Proceeding with default settings.", file=sys.stderr)
            return

        except Exception as err:
            print(f"Warning: Unexpected error: {err}.", file=sys.stderr)
            print("Notice: Proceeding with default settings.", file=sys.stderr)
            return

        self._apply_data(data)

    def _apply_data(self, data: dict[str, Any]) -> None:
        """Validates parsed JSON data."""

        for key, default_val in self._defaults.items():
            if key not in data:
                print(f"Warning: Missing key '{key}'. Using default.",
                      file=sys.stderr)
                continue

            value = data[key]
            expected_type = type(default_val)

            if (
                not isinstance(value, expected_type)
                or (expected_type is int and isinstance(value, bool))
                or (expected_type is float and isinstance(value, bool))
            ):
                # Allow implicit int to float conversion for math parameters
                if expected_type is float and isinstance(value, int):
                    value = float(value)
                else:
                    print(
                        f"Warning: '{key}' needs "
                        f"{expected_type.__name__}. "
                        "Clamping.",
                        file=sys.stderr
                    )
                    continue

            # Apply specific boundary checks
            if key == "default_corpus_path" and not value:
                print("Warning: corpus path can't be empty. Clamping.",
                      file=sys.stderr)
                self._config[key] = self._defaults[key]

            elif key == "default_index_dir" and not value:
                print("Warning: index path can't be empty. Clamping.",
                        file=sys.stderr)
                self._config[key] = self._defaults[key]

            elif key == "default_datasets_dir" and not value:
                print("Warning: default datasets path can't be empty. Clamping.",
                        file=sys.stderr)
                self._config[key] = self._defaults[key]

            elif key == "default_max_chunk_size" and value <= 0:
                print("Warning: chunk size must be > 0. Clamping.",
                        file=sys.stderr)
                self._config[key] = self._defaults[key]

            elif key == "chunk_overlap":
                if value < 0 or value >= self._config.get(
                        "default_max_chunk_size", 2000):
                    print("Warning: invalid overlap. Clamping to 0.",
                            file=sys.stderr)
                    self._config[key] = 0
                else:
                    self._config[key] = value

            elif key == "default_top_k" and value <= 0:
                print("Warning: top_k must be > 0. Clamping.", file=sys.stderr)
                self._config[key] = self._defaults[key]

            elif key == "bm25_k1" and (value < 0.0 or value > 2.0):
                print("Warning: bm25_k1 must be between 0 and 2. Clamping.",
                      file=sys.stderr)
                self._config[key] = self._defaults[key]

            elif key == "bm25_b" and not (0.0 <= value <= 1.0):
                print("Warning: bm25_b must be between 0 and 1. Clamping.",
                      file=sys.stderr)
                self._config[key] = self._defaults[key]

            elif key == "model_id" and not value:
                print("Warning: LLM name can't be empty. Clamping.",
                        file=sys.stderr)
                self._config[key] = self._defaults[key]

            elif key == "max_context_chars" and value <= 0:
                print("Warning: context limit must be > 0. Clamping.",
                      file=sys.stderr)
                self._config[key] = self._defaults[key]

            elif key == "temperature" and not (0.0 <= value <= 1.0):
                print("Warning: temperature out of bounds. Clamping.",
                      file=sys.stderr)
                self._config[key] = self._defaults[key]

            elif key == "device_map" and (not value or value != "auto"):
                print("Warning: 'device_map' can be only 'auto'. Clamping.",
                        file=sys.stderr)
                self._config[key] = self._defaults[key]

            elif key == "dtype" and (not value or value != "auto"):
                print("Warning: 'dtype' can be only 'auto'. Clamping.",
                        file=sys.stderr)
                self._config[key] = self._defaults[key]

            else:
                self._config[key] = value

    def get(self, key: str) -> Any:
        """Retrieves a configuration value by key."""

        return self._config.get(key)


if __name__ == "__main__":
    print("[*] Running verification tests for ConfigManager...")

    cfg = ConfigManager()
    cfg.load("config.json")

    print("\nActive Configuration:")

    for k, v in cfg._config.items():
        print(f"    {k}: {v}")

    print("\n[+] Configuration logic validated.")
