"""Run manifests: record enough to reproduce or audit any artefact."""

from __future__ import annotations

import datetime as dt
import json
import platform
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from ..config import REPO_ROOT, config_hash

_PACKAGES = ["numpy", "scipy", "scikit-image", "scikit-learn", "pillow", "torch", "pandas", "pytesseract"]


_TESSERACT_DEFAULTS = ["C:/Program Files/Tesseract-OCR/tesseract.exe",
                       "C:/Program Files (x86)/Tesseract-OCR/tesseract.exe"]


def find_tesseract() -> str | None:
    """Tesseract binary: $TESSERACT_CMD, then PATH, then the UB-Mannheim Windows install location."""
    import os
    for cand in [os.environ.get("TESSERACT_CMD"), shutil.which("tesseract"), *_TESSERACT_DEFAULTS]:
        if cand and Path(cand).is_file():
            return cand
    return None


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", *args], cwd=REPO_ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment() -> dict:
    versions = {}
    for p in _PACKAGES:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = None
    tess = None
    if cmd := find_tesseract():
        try:
            tess = subprocess.check_output([cmd, "--version"], text=True,
                                           stderr=subprocess.STDOUT).splitlines()[0]
        except (OSError, subprocess.CalledProcessError):
            pass
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions,
        "tesseract": tess,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
    }


def write_manifest(path: str | Path, cfg: dict, **extra) -> dict:
    manifest = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "config_hash": config_hash(cfg),
        "seed": cfg.get("seed"),
        "environment": environment(),
        **extra,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, default=str))
    return manifest
