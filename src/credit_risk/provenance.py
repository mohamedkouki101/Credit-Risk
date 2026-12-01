"""Provenance fields for every logged run (PLAN §7): git SHA, config hash, data hash.

``git_sha`` uses read-only ``git rev-parse``. ``config_hash`` covers every file in
``configs/`` with line endings normalised to LF, so Windows and Linux agree. ``data_hash``
is the verified SHA-256 of the raw file the pipeline was built from.
"""

from __future__ import annotations

import hashlib
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from credit_risk.config import CONFIG_DIR, REPO_ROOT, load_base_config

PREREG_TAG = "prereg-v1"


def git_sha(root: Path = REPO_ROOT) -> str:
    """Short SHA of HEAD, or ``"unknown"`` outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip() or "unknown"


def config_hash(config_dir: Path = CONFIG_DIR) -> str:
    """``sha256:<hex>`` over all ``*.yaml`` (name + LF-normalised bytes, sorted by name)."""
    digest = hashlib.sha256()
    for path in sorted(config_dir.glob("*.yaml")):
        digest.update(path.name.encode("utf-8") + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return f"sha256:{digest.hexdigest()}"


def data_hash() -> str:
    """``sha256:<hex>`` of the raw data file recorded in ``configs/base.yaml``."""
    return f"sha256:{load_base_config().data.kaggle.sha256}"


def run_id(model: str, label: str) -> str:
    """``2026-11-29T10:15:00Z_m1_baseline``: UTC time, model, label."""
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"{stamp}_{model.lower()}_{label}"
