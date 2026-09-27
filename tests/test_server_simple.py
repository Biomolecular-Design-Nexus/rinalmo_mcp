#!/usr/bin/env python3
"""Simple test to verify the server can be imported without errors."""

import sys
from pathlib import Path

# Add src to path
SCRIPT_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(SCRIPT_DIR / "src"))
sys.path.insert(0, str(SCRIPT_DIR / "scripts"))

try:
    # Test importing the server module
    print("📦 Testing server import...")
    from src.server import mcp

    print("✅ MCP Server imported successfully")
    print(f"📋 Server name: {mcp.name}")

    # Test if we can access the server internals
    print(f"🔍 Server type: {type(mcp)}")
    print(f"📝 Available attributes: {[attr for attr in dir(mcp) if not attr.startswith('_')]}")

    # Test job manager import
    print("\n📦 Testing job manager...")
    from jobs.manager import job_manager

    print("✅ Job manager imported successfully")
    print(f"🗂  Jobs directory: {job_manager.jobs_dir}")

    print("\n✅ All imports successful!")

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()