#!/usr/bin/env python3
import sys
import asyncio
sys.path.insert(0, 'src')

async def test():
    from server import mcp

    tool = mcp._tool_manager._tools['list_jobs']
    result = await tool.run({})

    print('Type:', type(result))
    print('Dir:', [attr for attr in dir(result) if not attr.startswith('_')][:10])
    print('Result value:', result)
    print('Result repr:', repr(result))

    if hasattr(result, 'content'):
        print('Content:', result.content)

    return result

if __name__ == "__main__":
    try:
        asyncio.run(test())
    except Exception as exc:
        print(f"FAILED: {exc}")
        raise SystemExit(1)
