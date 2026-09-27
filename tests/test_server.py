#!/usr/bin/env python3
"""Test script to verify MCP server tools are properly defined."""

import sys
from pathlib import Path

# Add src to path
SCRIPT_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(SCRIPT_DIR / "src"))
sys.path.insert(0, str(SCRIPT_DIR / "scripts"))

try:
    from src.server import mcp

    print("✅ MCP Server imported successfully")
    print(f"📋 Server name: {mcp.name}")

    # Get tools list
    tools = mcp._tools
    print(f"🔧 Total tools: {len(tools)}")

    print("\n📚 Available tools:")
    for name, func in tools.items():
        print(f"   • {name}")
        if hasattr(func, '__doc__') and func.__doc__:
            # Get first line of docstring
            first_line = func.__doc__.strip().split('\n')[0]
            print(f"     {first_line}")
        print()

    print("✅ All tools loaded successfully")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()