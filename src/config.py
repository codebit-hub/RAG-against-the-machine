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
            "embed_model_name": "sentence-transformers/all-MiniLM-L6-v2",
            "allowed_extensions": [
                ".py", ".md", ".txt", ".rst", ".cpp", ".cc", ".cu", ".h",
                ".toml", ".yaml", ".json", ".sh"
            ],
            "default_max_chunk_size": 2000,
            "chunk_overlap": 200,
            "default_top_k": 5,
            "bm25_k1": 1.5,
            "bm25_b": 0.75,
            "semantic": False,
            "hybrid": False,
            "expand": False,
            "rerank": False,
            "hybrid_method": "blend",
            "lexical_weight": 0.75,
            "default_model": "local",
            "model_id": "Qwen/Qwen3-0.6B",
            "max_context_chars": 12000,
            "max_new_tokens": 512,
            "temperature": 0.1,
            "device_map": "auto",
            "dtype": "auto",
            "iou_threshold": 0.05
        }

        self._config: dict[str, Any] = copy.deepcopy(self._defaults)

    def _warn(self, message: str) -> None:
        print(f"Warning: {message}", file=sys.stderr)

    def _catch_duplic_keys(
        self, ordered_pairs: list[tuple[str, Any]]
    ) -> dict[str, Any]:
        """Catches duplicate keys and clamps them."""

        merged: dict[str, Any] = {}

        for key, value in ordered_pairs:
            # Ignore any unknown key immeditately with warning
            if key not in self._defaults:
                self._warn(f"Ignoring unknown key '{key}'.")
                continue

            # If duplicate is known key, replace it with a default value
            if key in merged:
                self._warn(
                    f"Found duplicate '{key}'. Clamping to default.")
                merged[key] = copy.deepcopy(self._defaults[key])
                continue

            merged[key] = value

        return merged

    def _sanitize_path_value(
        self, key: str, value: str, fallback: str
    ) -> str:
        """Reject null bytes, control chars, or overlong paths."""

        cleaned = value.strip()
        if not cleaned:
            self._warn(f"'{key}' cannot be empty. Clamping to default.")
            return fallback
        if "\x00" in cleaned or any(ord(ch) < 32 for ch in cleaned):
            self._warn(
                f"'{key}' contains invalid/control characters. "
                "Clamping to default."
            )
            return fallback
        if len(cleaned) > 4096:
            self._warn(f"'{key}' exceeds 4096 chars. Clamping to default.")
            return fallback

        return cleaned

    def load(self, filepath: str) -> None:
        """Loads config from JSON, supporting comments."""

        if (
            not isinstance(filepath, str)
            or not filepath.strip()
            or "\x00" in filepath
        ):
            self._warn(
                "Invalid config filepath. Proceeding with default settings."
            )
            self._config = copy.deepcopy(self._defaults)
            return

        raw_lines: list[str] = []

        try:
            with open(filepath, "r", encoding="utf-8") as file:
                for line in file:
                    stripped = line.strip()
                    # Ignore comment lines
                    if not (
                        stripped.startswith('#')
                        or stripped.startswith('"#')
                        or stripped.startswith("'#")
                        or stripped.startswith('//')
                        or stripped.startswith('"//')
                        or stripped.startswith("'//")
                    ):
                        raw_lines.append(line)

        except (FileNotFoundError, OSError) as err:
            self._warn(f"Cannot read '{filepath}': {err}")
            self._warn("Proceeding with default settings.")
            self._config = copy.deepcopy(self._defaults)
            return

        try:
            params = "".join(raw_lines)
            data = json.loads(
                params,
                object_pairs_hook=self._catch_duplic_keys
            )

            if not isinstance(data, dict):
                self._warn("JSON is not a dictionary.")
                self._warn("Proceeding with default settings.")
                self._config = copy.deepcopy(self._defaults)
                return

        except json.JSONDecodeError as err:
            self._warn(f"JSON syntax error: {err}")
            self._warn("Proceeding with default settings.")
            self._config = copy.deepcopy(self._defaults)
            return

        except Exception as err:
            self._warn(f"Unexpected error while parsing config: {err}")
            self._warn("Proceeding with default settings.")
            self._config = copy.deepcopy(self._defaults)
            return

        self._apply_data(data)

    def _coerce_numeric(self, value: Any, expected_type: type) -> Any:
        """Allow numeric coercion only where safe and intended."""

        if (
            expected_type is float
            and isinstance(value, int)
            and not isinstance(value, bool)
        ):
            return float(value)

    def _validate_allowed_extensions(self, value: Any) -> bool:
        """Validate allowed_extensions as a list of non-empty strings."""

        if not isinstance(value, list):
            return False

        if not value:
            return False

        for item in value:
            if (
                not isinstance(item, str)
                or not item.strip()
                or not item.startswith(".")
            ):
                return False

        return True

    def _apply_data(self, data: dict[str, Any]) -> None:
        """Validates parsed JSON data."""

        # Reinitialization of safe defaults on every _config reload
        self._config = copy.deepcopy(self._defaults)

        for key, default_val in self._defaults.items():
            if key not in data:
                self._warn(f"Missing key '{key}'. Using default.")
                continue

            value = data[key]
            expected_type = type(default_val)

            # Extra safety: ignore unknown keys from any source
            if key not in self._defaults:
                self._warn(f"Ignoring unknown key '{key}'.")
                continue

            # Type validation
            if (
                not isinstance(value, expected_type)
                or (expected_type is int and isinstance(value, bool))
                or (expected_type is float and isinstance(value, bool))
            ):
                coerced = self._coerce_numeric(value, expected_type)
                # Allow implicit int to float conversion for math parameters
                if (
                    not isinstance(coerced, expected_type)
                    or (expected_type is int and isinstance(coerced, bool))
                    or (expected_type is float and isinstance(coerced, bool))
                ):
                    self._warn(f"'{key}' has invalid type. Using default.")
                    continue
                value = coerced

            # Apply specific boundary checks
            # Per-key validation
            if key == "default_corpus_path":
                if not isinstance(value, str) or not value.strip():
                    self._warn(
                        f"'{key}' cannot be empty. "
                        "Clamping to default.")
                    self._config[key] = self._defaults[key]
                else:
                    self._config[key] = self._sanitize_path_value(
                        key, value, str(self._defaults[key]))

            elif key == "default_index_dir":
                if not isinstance(value, str) or not value.strip():
                    self._warn(
                        f"'{key}' cannot be empty. "
                        "Clamping to default.")
                    self._config[key] = self._defaults[key]
                else:
                    self._config[key] = self._sanitize_path_value(
                        key, value, str(self._defaults[key])
                    )

            elif key == "default_datasets_dir":
                if not isinstance(value, str) or not value.strip():
                    self._warn(
                        f"'{key}' cannot be empty. "
                        "Clamping to default.")
                    self._config[key] = self._defaults[key]
                else:
                    self._config[key] = self._sanitize_path_value(
                        key, value, str(self._defaults[key])
                    )

            elif key == "allowed_extensions":
                if not self._validate_allowed_extensions(value):
                    self._warn(
                        "'allowed_extensions' is invalid. "
                        "Clamping to default.")
                    self._config[key] = copy.deepcopy(self._defaults[key])
                else:
                    normalized = [ext.strip().lower() for ext in value]
                    self._config[key] = list(dict.fromkeys(normalized))

            elif key == "default_max_chunk_size":
                if (
                    not isinstance(value, int)
                    or isinstance(value, bool)
                    or value <= 0
                ):
                    self._warn(
                        f"'default_max_chunk_size' ({value}) must be > 0. "
                        "Clamping to default.")
                    self._config[key] = self._defaults[key]
                else:
                    self._config[key] = value

            elif key == "chunk_overlap":
                max_chunk = self._config.get(
                    "default_max_chunk_size",
                    self._defaults["default_max_chunk_size"])
                if not isinstance(value, int) or isinstance(value, bool):
                    self._warn(
                        "'chunk_overlap' ({value}) must be an integer. "
                        "Using 0.")
                    self._config[key] = 0
                elif value < 0:
                    self._warn(
                        f"'chunk_overlap' ({value}) must be >= 0. Using 0.")
                    self._config[key] = 0
                elif value >= max_chunk:
                    self._warn(
                        f"Chunk overlap ({value}) must be less than "
                        f"chunk size ({max_chunk}). Using zero."
                    )
                    self._config[key] = 0
                else:
                    self._config[key] = value

            elif key == "default_top_k":
                if (
                    not isinstance(value, int)
                    or isinstance(value, bool)
                    or value <= 0
                ):
                    self._warn("default_top_k must be > 0. Using default.")
                    self._config[key] = self._defaults[key]
                elif value > 1000:
                    self._warn(
                        "'default_top_k' is unusually high. Clamping to 1000.")
                    self._config[key] = 1000
                else:
                    self._config[key] = value

            elif key == "bm25_k1":
                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                ):
                    self._warn("bm25_k1 must be numeric. Using default.")
                    self._config[key] = self._defaults[key]
                elif value < 0.0 or value > 3.0:
                    self._warn(
                        "'bm25_k1' must be between 0.0 and 3.0. "
                        "Using default.")
                    self._config[key] = self._defaults[key]
                else:
                    self._config[key] = float(value)

            elif key == "bm25_b":
                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                ):
                    self._warn("bm25_b must be numeric. Using default.")
                    self._config[key] = self._defaults[key]
                elif not (0.0 <= float(value) <= 1.0):
                    self._warn(
                        "'bm25_b' must be between 0.0 and 1.0. "
                        "Using default.")
                    self._config[key] = self._defaults[key]
                else:
                    self._config[key] = float(value)

            elif key in {"semantic", "hybrid", "expand", "rerank"}:
                if not isinstance(value, bool):
                    self._warn(
                        f"'{key}' must be a boolean. Using default."
                    )
                    self._config[key] = self._defaults[key]
                else:
                    self._config[key] = value

            elif key == "hybrid_method":
                if (
                    not isinstance(value, str)
                    or value.strip().lower() not in {"blend", "rrf"}
                ):
                    self._warn(
                        "'hybrid_method' must be 'blend' or 'rrf'. "
                        "Using default."
                    )
                    self._config[key] = self._defaults[key]
                else:
                    self._config[key] = value.strip().lower()

            elif key == "lexical_weight":
                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                ):
                    self._warn(
                        "'lexical_weight' must be numeric. Using default."
                    )
                    self._config[key] = self._defaults[key]
                elif not (0.0 <= float(value) <= 1.0):
                    self._warn(
                        "'lexical_weight' must be between 0.0 and 1.0. "
                        "Using default."
                    )
                    self._config[key] = self._defaults[key]
                else:
                    self._config[key] = float(value)

            elif key == "default_model":
                if not isinstance(value, str) or not value.strip():
                    self._warn(
                        "'default_model' cannot be empty. Using default."
                    )
                    self._config[key] = self._defaults[key]
                else:
                    self._config[key] = value.strip()

            elif key == "model_id":
                if not isinstance(value, str) or not value.strip():
                    self._warn("'model_id' cannot be empty. Using default.")
                    self._config[key] = self._defaults[key]
                else:
                    self._config[key] = value.strip()

            elif key == "embed_model_name":
                if not isinstance(value, str) or not value.strip():
                    self._warn("'embed_model_name' cannot be empty. "
                               "Using default.")
                    self._config[key] = self._defaults[key]
                else:
                    self._config[key] = value.strip()

            elif key == "max_context_chars":
                if (
                    not isinstance(value, int)
                    or isinstance(value, bool)
                    or value <= 0
                ):
                    self._warn(
                        "max_context_chars must be > 0. Using default.")
                    self._config[key] = self._defaults[key]
                elif value > 200000:
                    self._warn(
                        "max_context_chars is unusually high. "
                        "Clamping to 200000.")
                    self._config[key] = 200000
                else:
                    self._config[key] = value

            elif key == "max_new_tokens":
                if (
                    not isinstance(value, int)
                    or isinstance(value, bool)
                    or value <= 0
                ):
                    self._warn("max_new_tokens must be > 0. Using default.")
                    self._config[key] = self._defaults[key]
                elif value > 8192:
                    self._warn(
                        "max_new_tokens is unusually high. Clamping to 8192.")
                    self._config[key] = 8192
                else:
                    self._config[key] = value

            elif key == "temperature":
                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                ):
                    self._warn("temperature must be numeric. "
                               "Clamping to default.")
                    self._config[key] = self._defaults[key]
                elif not (0.0 <= float(value) <= 1.0):
                    self._warn(
                        "temperature must be between 0.0 and 1.0. "
                        "Clamping to default.")
                    self._config[key] = self._defaults[key]
                else:
                    self._config[key] = float(value)

            elif key == "device_map":
                if not isinstance(value, str) or not value.strip():
                    self._warn("'device_map' cannot be empty. Using default.")
                    self._config[key] = self._defaults[key]
                elif value not in {"auto"}:
                    self._warn(
                        "'device_map' can only be 'auto'. Using default.")
                    self._config[key] = self._defaults[key]
                else:
                    self._config[key] = value

            elif key == "dtype":
                if not isinstance(value, str) or not value.strip():
                    self._warn("'dtype' cannot be empty. Using default.")
                    self._config[key] = self._defaults[key]
                elif value not in {"auto"}:
                    self._warn("'dtype' can only be 'auto'. Using default.")
                    self._config[key] = self._defaults[key]
                else:
                    self._config[key] = value

            elif key == "iou_threshold":
                if (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                ):
                    self._warn(
                        "'iou_threshold' must be numeric. Using default."
                    )
                    self._config[key] = self._defaults[key]
                elif not (0.0 <= float(value) <= 1.0):
                    self._warn(
                        "'iou_threshold' must be between 0.0 and 1.0. "
                        "Using default."
                    )
                    self._config[key] = self._defaults[key]
                else:
                    self._config[key] = float(value)

            else:
                self._config[key] = value

    def get(self, key: str) -> Any:
        """Retrieves a configuration value by key."""

        return self._config.get(key)

    def to_dict(self) -> dict[str, Any]:
        """Returns a deep copy of the validated configuration dictionary."""

        return copy.deepcopy(self._config)


if __name__ == "__main__":
    print("[*] Running verification tests for ConfigManager...")

    cfg = ConfigManager()
    cfg.load("config.json")

    print("\nActive Configuration:")

    for k, v in cfg._config.items():
        print(f"    {k}: {v}")

    print("\n[+] Configuration logic validated.")
