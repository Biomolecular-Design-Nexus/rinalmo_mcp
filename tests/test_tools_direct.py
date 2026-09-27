#!/usr/bin/env python3
"""Direct tool testing without MCP layer."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, 'src')

def test_sync_tools():
    """Test synchronous tools directly."""
    from server import (
        extract_rna_embeddings,
        predict_secondary_structure,
        classify_rna_sequences
    )

    demo_file = "examples/data/demo_sequences.fasta"

    print("Testing extract_rna_embeddings...")
    try:
        result = extract_rna_embeddings(input_file=demo_file, use_mock=True)
        print(f"✅ extract_rna_embeddings: {result.get('status', 'unknown')}")
    except Exception as e:
        print(f"❌ extract_rna_embeddings failed: {e}")

    print("\nTesting predict_secondary_structure...")
    try:
        result = predict_secondary_structure(input_file=demo_file, use_mock=True)
        print(f"✅ predict_secondary_structure: {result.get('status', 'unknown')}")
    except Exception as e:
        print(f"❌ predict_secondary_structure failed: {e}")

    print("\nTesting classify_rna_sequences...")
    try:
        result = classify_rna_sequences(task="ncrna", input_file=demo_file, use_mock=True)
        print(f"✅ classify_rna_sequences: {result.get('status', 'unknown')}")
    except Exception as e:
        print(f"❌ classify_rna_sequences failed: {e}")

def test_submit_tools():
    """Test submit tools directly."""
    from server import (
        submit_rna_embeddings,
        submit_secondary_structure,
        get_job_status,
        list_jobs
    )

    demo_file = "examples/data/demo_sequences.fasta"

    print("\nTesting submit_rna_embeddings...")
    try:
        result = submit_rna_embeddings(input_file=demo_file)
        print(f"✅ submit_rna_embeddings: job_id = {result.get('job_id', 'missing')}")

        # Test status check
        if 'job_id' in result:
            status_result = get_job_status(result['job_id'])
            print(f"  Status check: {status_result.get('status', 'unknown')}")

    except Exception as e:
        print(f"❌ submit_rna_embeddings failed: {e}")

    print("\nTesting list_jobs...")
    try:
        result = list_jobs()
        print(f"✅ list_jobs: Found {len(result.get('jobs', []))} jobs")
    except Exception as e:
        print(f"❌ list_jobs failed: {e}")

if __name__ == "__main__":
    print("Direct Tool Testing")
    print("=" * 40)
    test_sync_tools()
    test_submit_tools()