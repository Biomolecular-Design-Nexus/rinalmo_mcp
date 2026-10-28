#!/usr/bin/env python3
"""Smoke tests for the FastMCP tool layer."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def structured(result):
    value = getattr(result, "structured_content", None)
    if value is None:
        raise AssertionError(f"Tool returned no structured content: {result!r}")
    return value


async def main() -> int:
    from server import mcp

    demo = str(ROOT / "examples/data/demo_sequences.fasta")
    failures: list[str] = []
    checks = [
        ("extract_rna_embeddings", {"input_file": demo, "use_mock": True}, "embeddings_shape"),
        ("predict_secondary_structure", {"input_file": demo, "use_mock": True}, "total_base_pairs"),
        (
            "classify_rna_sequences",
            {"task": "ncrna", "input_file": demo, "use_mock": True},
            "probabilities",
        ),
        ("list_jobs", {}, "jobs"),
        ("get_job_log", {"job_id": "missing", "tail": 5}, "status"),
    ]
    for name, arguments, expected_key in checks:
        try:
            tool = await mcp.get_tool(name)
            payload = structured(await tool.run(arguments))
            if expected_key not in payload:
                failures.append(f"{name}: missing {expected_key}")
            print(f"PASS {name}: {payload.get('status', 'ok')}")
        except Exception as exc:
            failures.append(f"{name}: {exc}")
            print(f"FAIL {name}: {exc}")

    try:
        tool = await mcp.get_tool("extract_rna_embeddings")
        payload = structured(
            await tool.run({"input_file": "/nonexistent/file.fasta", "use_mock": True})
        )
        if payload.get("status") != "error":
            failures.append("invalid path did not return error")
    except Exception as exc:
        failures.append(f"invalid path: {exc}")

    if failures:
        print("FAILED")
        for failure in failures:
            print(f" - {failure}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
