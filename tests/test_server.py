#!/usr/bin/env python3
"""Verify the server imports and registers all 12 tools."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def main() -> int:
    from server import mcp

    tools = mcp._tool_manager._tools
    if len(tools) != 12:
        print(f"FAIL expected 12 tools, found {len(tools)}")
        return 1
    print(f"PASS {mcp.name}: {len(tools)} tools")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
