from __future__ import annotations

import re
from pathlib import Path

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    base = Path(filename).name.strip()
    cleaned = _SAFE_NAME_RE.sub("_", base).lstrip(".")
    if not cleaned:
        raise ValueError("Invalid filename")
    return cleaned


def ensure_within_dir(target: Path, parent: Path) -> Path:
    """Prevent path traversal by ensuring target resolves inside parent."""
    resolved_parent = parent.resolve()
    resolved_target = target.resolve()
    if resolved_parent not in resolved_target.parents and resolved_target != resolved_parent:
        raise ValueError(f"Path traversal blocked: {target}")
    return resolved_target
