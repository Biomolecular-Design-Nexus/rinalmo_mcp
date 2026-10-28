#!/usr/bin/env python3
"""Verify public tool discovery and job listing."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


async def main() -> int:
    from jobs.manager import job_manager
    from server import mcp

    tools = await mcp.get_tools()
    if len(tools) != 12:
        print(f"FAIL expected 12 tools, found {len(tools)}")
        return 1
    listed = job_manager.list_jobs()
    if listed.get("status") != "success":
        print(f"FAIL list_jobs: {listed}")
        return 1
    print(f"PASS tools={len(tools)} jobs={listed['total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
