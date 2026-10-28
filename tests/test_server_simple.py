#!/usr/bin/env python3
"""Verify server and job manager imports."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def main() -> int:
    from jobs.manager import job_manager
    from server import mcp

    print(f"PASS server={mcp.name} jobs_dir={job_manager.jobs_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
