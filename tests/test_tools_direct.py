#!/usr/bin/env python3
"""Direct-call smoke tests using the original wrapped tool functions."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def main() -> int:
    from server import extract_rna_embeddings, list_jobs

    demo = str(ROOT / "examples/data/demo_sequences.fasta")
    result = extract_rna_embeddings.fn(input_file=demo, use_mock=True)
    if result.get("status") != "success":
        print(f"FAIL extract_rna_embeddings: {result}")
        return 1
    jobs = list_jobs.fn()
    if jobs.get("status") != "success":
        print(f"FAIL list_jobs: {jobs}")
        return 1
    print("ALL DIRECT CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
