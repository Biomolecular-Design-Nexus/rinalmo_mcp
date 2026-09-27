#!/usr/bin/env python3
"""Proper tool testing through FastMCP."""

import sys
import asyncio
from pathlib import Path

# Add src to path
sys.path.insert(0, 'src')

async def test_sync_tools():
    """Test synchronous tools properly."""
    from server import mcp

    demo_file = "examples/data/demo_sequences.fasta"

    # Test extract_rna_embeddings
    print("Testing extract_rna_embeddings...")
    try:
        tool = mcp._tool_manager._tools['extract_rna_embeddings']
        result = await tool.run({
            'input_file': demo_file,
            'use_mock': True
        })
        print(f"✅ extract_rna_embeddings: {result.get('status', 'unknown')}")
        print(f"   Embeddings shape: {result.get('embeddings_shape', 'N/A')}")
        print(f"   Num sequences: {result.get('num_sequences', 'N/A')}")
    except Exception as e:
        print(f"❌ extract_rna_embeddings failed: {e}")

    # Test predict_secondary_structure
    print("\nTesting predict_secondary_structure...")
    try:
        tool = mcp._tool_manager._tools['predict_secondary_structure']
        result = await tool.run({
            'input_file': demo_file,
            'use_mock': True,
            'threshold': 0.5
        })
        print(f"✅ predict_secondary_structure: {result.get('status', 'unknown')}")
        print(f"   Num sequences: {result.get('num_sequences', 'N/A')}")
        print(f"   Base pairs: {result.get('total_base_pairs', 'N/A')}")
    except Exception as e:
        print(f"❌ predict_secondary_structure failed: {e}")

    # Test classify_rna_sequences
    print("\nTesting classify_rna_sequences...")
    try:
        tool = mcp._tool_manager._tools['classify_rna_sequences']
        result = await tool.run({
            'task': 'ncrna',
            'input_file': demo_file,
            'use_mock': True
        })
        print(f"✅ classify_rna_sequences: {result.get('status', 'unknown')}")
        print(f"   Predictions: {type(result.get('predictions', []))}")
        print(f"   Num sequences: {result.get('num_sequences', 'N/A')}")
    except Exception as e:
        print(f"❌ classify_rna_sequences failed: {e}")

async def test_submit_tools():
    """Test submit tools."""
    from server import mcp

    demo_file = "examples/data/demo_sequences.fasta"

    # Test submit_rna_embeddings
    print("\nTesting submit_rna_embeddings...")
    try:
        tool = mcp._tool_manager._tools['submit_rna_embeddings']
        result = await tool.run({
            'input_file': demo_file,
            'job_name': 'test_embeddings'
        })
        print(f"✅ submit_rna_embeddings: status = {result.get('status', 'unknown')}")
        print(f"   Job ID: {result.get('job_id', 'N/A')}")

        # Test job status if we got a job_id
        if 'job_id' in result:
            job_id = result['job_id']
            status_tool = mcp._tool_manager._tools['get_job_status']
            status_result = await status_tool.run({'job_id': job_id})
            print(f"   Job status: {status_result.get('status', 'unknown')}")

    except Exception as e:
        print(f"❌ submit_rna_embeddings failed: {e}")

    # Test list_jobs
    print("\nTesting list_jobs...")
    try:
        tool = mcp._tool_manager._tools['list_jobs']
        result = await tool.run({})
        print(f"✅ list_jobs: Found {len(result.get('jobs', []))} jobs")

        if result.get('jobs'):
            recent_job = result['jobs'][0]
            print(f"   Recent job: {recent_job.get('job_name', 'N/A')} - {recent_job.get('status', 'N/A')}")

    except Exception as e:
        print(f"❌ list_jobs failed: {e}")

async def test_job_management():
    """Test job management functionality."""
    print("\nTesting job management workflow...")
    from server import mcp

    demo_file = "examples/data/demo_sequences.fasta"

    try:
        # Submit a test job
        submit_tool = mcp._tool_manager._tools['submit_secondary_structure']
        submit_result = await submit_tool.run({
            'input_file': demo_file,
            'threshold': 0.6,
            'job_name': 'test_structure_mgmt'
        })

        if 'job_id' in submit_result:
            job_id = submit_result['job_id']
            print(f"✅ Submitted job: {job_id}")

            # Check status
            status_tool = mcp._tool_manager._tools['get_job_status']
            status_result = await status_tool.run({'job_id': job_id})
            print(f"   Status: {status_result.get('status', 'unknown')}")

            # Check logs
            log_tool = mcp._tool_manager._tools['get_job_log']
            log_result = await log_tool.run({'job_id': job_id, 'tail': 10})
            print(f"   Logs available: {len(log_result.get('logs', []))} lines")

        else:
            print(f"❌ No job_id in submit result: {submit_result}")

    except Exception as e:
        print(f"❌ Job management test failed: {e}")

async def main():
    """Run all tests."""
    print("RiNALMo MCP Tool Testing")
    print("=" * 40)

    await test_sync_tools()
    await test_submit_tools()
    await test_job_management()

    print("\n" + "=" * 40)
    print("Testing completed!")

if __name__ == "__main__":
    asyncio.run(main())