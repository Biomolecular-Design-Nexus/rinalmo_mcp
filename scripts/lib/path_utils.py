"""Path containment and job identifier validation."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable


# Default containment root: the MCP installation directory this file lives in
# (<mcp_root>/scripts/lib/path_utils.py -> <mcp_root>). Portable across hosts;
# override with RINALMO_ALLOWED_ROOTS (os.pathsep-separated) to widen it.
DEFAULT_ALLOWED_ROOT = Path(__file__).resolve().parents[2]


def _default_roots() -> list[Path]:
    """Install root plus the pretrained-weight cache, which lives under $HOME."""
    roots = [DEFAULT_ALLOWED_ROOT]
    cache = os.environ.get("RINALMO_MODEL_CACHE_DIR")
    roots.append(Path(cache) if cache else Path.home() / ".cache" / "rinalmo_pretrained")
    return roots


JOB_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


def allowed_roots(roots: Iterable[str | Path] | None = None) -> list[Path]:
    if roots is None:
        raw = os.environ.get("RINALMO_ALLOWED_ROOTS")
        roots = raw.split(os.pathsep) if raw else _default_roots()
    resolved = []
    for root in roots:
        resolved.append(Path(root).expanduser().resolve())
    if not resolved:
        raise ValueError("At least one allowed root is required")
    return resolved


def validate_job_id(job_id: str) -> str:
    if not isinstance(job_id, str) or not JOB_ID_PATTERN.fullmatch(job_id):
        raise ValueError(f"Invalid job id: {job_id!r}")
    return job_id


def resolve_allowed_path(
    path: str | Path,
    *,
    roots: Iterable[str | Path] | None = None,
    must_exist: bool = True,
) -> Path:
    """Resolve a path and require its real location to be inside an allowed root."""
    candidate = Path(path).expanduser()
    if must_exist and not candidate.exists():
        raise FileNotFoundError(f"Path not found: {candidate}")
    resolved = candidate.resolve(strict=must_exist)
    if not any(resolved == root or resolved.is_relative_to(root) for root in allowed_roots(roots)):
        raise ValueError(f"Path is outside allowed roots: {candidate}")
    return resolved


def resolve_allowed_directory(
    path: str | Path,
    *,
    roots: Iterable[str | Path] | None = None,
    create: bool = False,
) -> Path:
    candidate = Path(path).expanduser()
    # Check the resolved target before mkdir so a symlink cannot redirect it.
    preflight = candidate.resolve(strict=False)
    if not any(
        preflight == root or preflight.is_relative_to(root)
        for root in allowed_roots(roots)
    ):
        raise ValueError(f"Path is outside allowed roots: {candidate}")
    if create:
        candidate.mkdir(parents=True, exist_ok=True)
    return resolve_allowed_path(candidate, roots=roots, must_exist=candidate.exists())
