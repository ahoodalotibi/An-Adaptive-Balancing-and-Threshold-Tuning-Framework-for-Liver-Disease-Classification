"""Configuration: ``config.yaml`` (behaviour) + ``.env`` (paths and secrets)."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _path_from_env(name: str, default: str) -> Path:
    p = Path(os.environ.get(name, default))
    return p if p.is_absolute() else PROJECT_ROOT / p


@lru_cache(maxsize=1)
def load_config() -> dict:
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    cfg_path = Path(os.environ.get("APP_CONFIG", PROJECT_ROOT / "config.yaml"))
    with open(cfg_path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def database_path() -> Path:
    load_config()
    return _path_from_env("DATABASE_PATH", "data/liver_app.db")


def database_url() -> str:
    load_config()
    return os.environ.get("DATABASE_URL") or f"sqlite:///{database_path()}"


def model_store_dir() -> Path:
    load_config()
    return _path_from_env("MODEL_STORE_DIR", "data/models")


def upload_dir() -> Path:
    load_config()
    return _path_from_env("UPLOAD_DIR", "data/uploads")


def builtin_model_dir() -> Path:
    p = Path(load_config()["models"]["builtin_dir"])
    return p if p.is_absolute() else PROJECT_ROOT / p
