#!/usr/bin/env python3
"""Test script to verify MCP server tools."""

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
    tools = mcp.get_tools()
    print(f"🔧 Total tools: {len(tools)}")

    print("\n📚 Available tools:")
    for tool in tools:
        print(f"   • {tool.name}")
        if hasattr(tool, 'description') and tool.description:
            print(f"     {tool.description}")
        print()

    print("✅ All tools loaded successfully")

    # Test job manager functionality
    print("\n🧪 Testing job manager...")
    from jobs.manager import job_manager

    # Test list_jobs functionality
    result = job_manager.list_jobs()
    print(f"📋 Jobs list result: {result}")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()