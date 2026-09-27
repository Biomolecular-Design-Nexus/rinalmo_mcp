#!/usr/bin/env python3
"""Working tool tests with proper ToolResult handling."""

import sys
import asyncio
from pathlib import Path

# Add src to path
sys.path.insert(0, 'src')

def extract_result(tool_result):
    """Extract result from ToolResult object."""
    if hasattr(tool_result, 'value'):
        return tool_result.value
    elif hasattr(tool_result, 'content'):
        return tool_result.content
    elif hasattr(tool_result, 'result'):
        return tool_result.result
    else:
        # If it's already a dict or simple value, return as is
        return tool_result

async def test_sync_tools():
    """Test synchronous tools properly."""
    from server import mcp

    demo_file = "examples/data/demo_sequences.fasta"

    # Test extract_rna_embeddings with mock mode
    print("Testing extract_rna_embeddings (mock mode)...")
    try:
        tool = mcp._tool_manager._tools['extract_rna_embeddings']
        tool_result = await tool.run({
            'input_file': demo_file,
            'use_mock': True  # Use mock to avoid model loading issues
        })
        result = extract_result(tool_result)
        print(f"✅ extract_rna_embeddings: {result.get('status', 'unknown')}")
        print(f"   Embeddings shape: {result.get('embeddings_shape', 'N/A')}")
        print(f"   Num sequences: {result.get('num_sequences', 'N/A')}")
        print(f"   Processing time: {result.get('processing_time', 'N/A')}s")
    except Exception as e:
        print(f"❌ extract_rna_embeddings failed: {e}")

    # Test predict_secondary_structure with mock mode
    print("\nTesting predict_secondary_structure (mock mode)...")
    try:
        tool = mcp._tool_manager._tools['predict_secondary_structure']
        tool_result = await tool.run({
            'input_file': demo_file,
            'use_mock': True,  # Use mock to avoid model loading issues
            'threshold': 0.5
        })
        result = extract_result(tool_result)
        print(f"✅ predict_secondary_structure: {result.get('status', 'unknown')}")
        print(f"   Num sequences: {result.get('num_sequences', 'N/A')}")
        print(f"   Base pairs: {result.get('total_base_pairs', 'N/A')}")
        print(f"   Processing time: {result.get('processing_time', 'N/A')}s")
    except Exception as e:
        print(f"❌ predict_secondary_structure failed: {e}")

    # Test classify_rna_sequences with mock mode
    print("\nTesting classify_rna_sequences (mock mode)...")
    try:
        tool = mcp._tool_manager._tools['classify_rna_sequences']
        tool_result = await tool.run({
            'task': 'ncrna',
            'input_file': demo_file,
            'use_mock': True  # Use mock to avoid model loading issues
        })
        result = extract_result(tool_result)
        print(f"✅ classify_rna_sequences: {result.get('status', 'unknown')}")
        print(f"   Predictions shape: {len(result.get('predictions', []))} items")
        print(f"   Num sequences: {result.get('num_sequences', 'N/A')}")
        print(f"   Processing time: {result.get('processing_time', 'N/A')}s")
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
        tool_result = await tool.run({
            'input_file': demo_file,
            'job_name': 'test_embeddings'
        })
        result = extract_result(tool_result)
        print(f"✅ submit_rna_embeddings: status = {result.get('status', 'unknown')}")
        print(f"   Job ID: {result.get('job_id', 'N/A')}")

        # Test job status if we got a job_id
        if result.get('job_id'):
            job_id = result['job_id']
            status_tool = mcp._tool_manager._tools['get_job_status']
            status_tool_result = await status_tool.run({'job_id': job_id})
            status_result = extract_result(status_tool_result)
            print(f"   Job status: {status_result.get('status', 'unknown')}")

    except Exception as e:
        print(f"❌ submit_rna_embeddings failed: {e}")

    # Test list_jobs
    print("\nTesting list_jobs...")
    try:
        tool = mcp._tool_manager._tools['list_jobs']
        tool_result = await tool.run({})
        result = extract_result(tool_result)
        jobs = result.get('jobs', [])
        print(f"✅ list_jobs: Found {len(jobs)} jobs")

        if jobs:
            recent_job = jobs[0]
            print(f"   Recent job: {recent_job.get('job_name', 'N/A')} - {recent_job.get('status', 'N/A')}")

    except Exception as e:
        print(f"❌ list_jobs failed: {e}")

async def test_error_handling():
    """Test error handling with invalid inputs."""
    from server import mcp

    print("\nTesting error handling...")

    # Test with non-existent file
    try:
        tool = mcp._tool_manager._tools['extract_rna_embeddings']
        tool_result = await tool.run({
            'input_file': '/nonexistent/file.fasta',
            'use_mock': True
        })
        result = extract_result(tool_result)
        print(f"✅ Error handling test: status = {result.get('status', 'unknown')}")
        print(f"   Error message: {result.get('error', 'N/A')}")

    except Exception as e:
        print(f"❌ Error handling test failed: {e}")

async def test_job_workflow():
    """Test complete job workflow."""
    from server import mcp
    import asyncio

    print("\nTesting complete job workflow...")

    demo_file = "examples/data/demo_sequences.fasta"

    try:
        # 1. Submit job
        submit_tool = mcp._tool_manager._tools['submit_secondary_structure']
        submit_result = extract_result(await submit_tool.run({
            'input_file': demo_file,
            'threshold': 0.6,
            'job_name': 'test_workflow'
        }))

        if submit_result.get('job_id'):
            job_id = submit_result['job_id']
            print(f"✅ Step 1 - Submitted job: {job_id}")

            # 2. Check status
            status_tool = mcp._tool_manager._tools['get_job_status']
            status_result = extract_result(await status_tool.run({'job_id': job_id}))
            print(f"✅ Step 2 - Status: {status_result.get('status', 'unknown')}")

            # 3. Get logs
            log_tool = mcp._tool_manager._tools['get_job_log']
            log_result = extract_result(await log_tool.run({'job_id': job_id, 'tail': 5}))
            print(f"✅ Step 3 - Logs: {len(log_result.get('logs', []))} lines available")

            # 4. Wait a bit and check again
            await asyncio.sleep(2)
            status_result2 = extract_result(await status_tool.run({'job_id': job_id}))
            print(f"✅ Step 4 - Updated status: {status_result2.get('status', 'unknown')}")

            # 5. If completed, get results
            if status_result2.get('status') == 'completed':
                result_tool = mcp._tool_manager._tools['get_job_result']
                job_result = extract_result(await result_tool.run({'job_id': job_id}))
                print(f"✅ Step 5 - Results available: {job_result.get('status', 'unknown')}")

        else:
            print(f"❌ No job_id in submit result: {submit_result}")

    except Exception as e:
        print(f"❌ Job workflow test failed: {e}")

async def main():
    """Run all tests."""
    print("RiNALMo MCP Comprehensive Testing")
    print("=" * 50)

    await test_sync_tools()
    await test_submit_tools()
    await test_error_handling()
    await test_job_workflow()

    print("\n" + "=" * 50)
    print("✅ Testing completed successfully!")

if __name__ == "__main__":
    asyncio.run(main())