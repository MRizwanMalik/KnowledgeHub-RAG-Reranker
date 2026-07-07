"""
Windows-safe Hugging Face cache bootstrap.

Fixes PermissionError when `refs/main` under ~/.cache/huggingface/hub has the
Hidden/System attribute (common after interrupted downloads on Windows).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def _default_hf_home() -> Path:
    return Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")


def ensure_hf_cache_writable(hf_home: Path | None = None) -> None:
    """Clear read-only/hidden flags on HF hub refs so downloads can resume."""
    if sys.platform != "win32":
        return
    hub = (hf_home or _default_hf_home()) / "hub"
    if not hub.is_dir():
        return
    for refs_main in hub.glob("models--*/refs/main"):
        try:
            subprocess.run(
                ["attrib", "-R", "-H", "-S", str(refs_main)],
                check=False,
                capture_output=True,
            )
        except Exception:
            pass


def configure_portfolio_hf_cache(project_root: Path | None = None) -> Path:
    """
    Optional project-local HF cache (set HF_HOME once per process).
    Call before any transformers/sentence-transformers import.
    """
    ensure_hf_cache_writable()
    if project_root is None:
        project_root = Path(__file__).resolve().parent
    local = project_root / ".hf_cache"
    if "HF_HOME" not in os.environ:
        local.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(local)
        ensure_hf_cache_writable(local)
    return Path(os.environ["HF_HOME"])
