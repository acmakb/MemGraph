"""Canonical filesystem paths for MemGraph backend runtime artifacts."""

from __future__ import annotations

from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = APP_DIR.parent
PROJECT_ROOT = BACKEND_DIR.parent

DEFAULT_SQLITE_PATH = BACKEND_DIR / "memgraph.db"
RUNTIME_MODEL_CONFIG_PATH = BACKEND_DIR / "runtime_model_config.json"
PROMPT_CONFIG_PATH = BACKEND_DIR / "prompt_config.json"

EVAL_DIR = APP_DIR / "evaluation"
EVAL_DATASET_PATH = EVAL_DIR / "eval_dataset.json"
EVAL_LATEST_PATH = EVAL_DIR / "eval_latest.json"
