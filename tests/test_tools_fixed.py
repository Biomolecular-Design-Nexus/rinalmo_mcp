#!/usr/bin/env python3
"""Compatibility wrapper for the FastMCP smoke tests."""

import asyncio

from test_tools_working import main


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
