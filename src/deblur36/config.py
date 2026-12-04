"""Configuration loading. The repository root is resolved so the CLI works from any directory."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "mvp.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(resolve(cfg["paths"]["fonts_config"]), encoding="utf-8") as f:
        cfg["fonts"] = yaml.safe_load(f)
    return cfg


def resolve(p: str | Path) -> Path:
    """Resolve a config path relative to the repository root."""
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def config_hash(cfg: dict[str, Any]) -> str:
    """Short, stable hash of the full configuration (used in artefact names and manifests)."""
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]
