#!/usr/bin/env python3
"""Final comprehensive MCP tool test."""

import sys
import asyncio
import json
from pathlib import Path

# Add src to path
sys.path.insert(0, 'src')

def extract_result(tool_result):
    """Extract JSON result from ToolResult object."""
    try:
        if hasattr(tool_result, 'content') and tool_result.content:
            # Get the first TextContent item
            content_item = tool_result.content[0]
            if hasattr(content_item, 'text'):
                return json.loads(content_item.text)
        return {"status": "error", "error": "Could not extract result"}
    except (json.JSONDecodeError, IndexError, AttributeError) as e:
        return {"status": "error", "error": f"Result parsing failed: {e}"}

async def test_sync_tools():
    """Test synchronous tools."""
    from server import mcp

    demo_file = "examples/data/demo_sequences.fasta"
    results = {}

    print("🧪 Testing Synchronous Tools")
    print("-" * 40)

    # Test extract_rna_embeddings with mock mode
    print("1. Testing extract_rna_embeddings (mock mode)...")
    try:
        tool = mcp._tool_manager._tools['extract_rna_embeddings']
        tool_result = await tool.run({
            'input_file': demo_file,
            'use_mock': True
        })
        result = extract_result(tool_result)

        if result.get('status') == 'success':
            print(f"   ✅ Status: {result['status']}")
            print(f"   📊 Embeddings shape: {result.get('embeddings_shape', 'N/A')}")
            print(f"   🔢 Sequences: {result.get('num_sequences', 'N/A')}")
            print(f"   ⏱️ Time: {result.get('processing_time', 'N/A')}s")
            results['extract_rna_embeddings'] = True
        else:
            print(f"   ❌ Failed: {result.get('error', 'Unknown error')}")
            results['extract_rna_embeddings'] = False

    except Exception as e:
        print(f"   ❌ Exception: {e}")
        results['extract_rna_embeddings'] = False

    # Test predict_secondary_structure
    print("\n2. Testing predict_secondary_structure (mock mode)...")
    try:
        tool = mcp._tool_manager._tools['predict_secondary_structure']
        tool_result = await tool.run({
            'input_file': demo_file,
            'use_mock': True,
            'threshold': 0.5
        })
        result = extract_result(tool_result)

        if result.get('status') == 'success':
            print(f"   ✅ Status: {result['status']}")
            print(f"   🔢 Sequences: {result.get('num_sequences', 'N/A')}")
            print(f"   🔗 Base pairs: {result.get('total_base_pairs', 'N/A')}")
            print(f"   ⏱️ Time: {result.get('processing_time', 'N/A')}s")
            results['predict_secondary_structure'] = True
        else:
            print(f"   ❌ Failed: {result.get('error', 'Unknown error')}")
            results['predict_secondary_structure'] = False

    except Exception as e:
        print(f"   ❌ Exception: {e}")
        results['predict_secondary_structure'] = False

    # Test classify_rna_sequences
    print("\n3. Testing classify_rna_sequences (mock mode)...")
    try:
        tool = mcp._tool_manager._tools['classify_rna_sequences']
        tool_result = await tool.run({
            'task': 'ncrna',
            'input_file': demo_file,
            'use_mock': True
        })
        result = extract_result(tool_result)

        if result.get('status') == 'success':
            print(f"   ✅ Status: {result['status']}")
            print(f"   🔮 Predictions: {len(result.get('predictions', []))} items")
            print(f"   🔢 Sequences: {result.get('num_sequences', 'N/A')}")
            print(f"   ⏱️ Time: {result.get('processing_time', 'N/A')}s")
            results['classify_rna_sequences'] = True
        else:
            print(f"   ❌ Failed: {result.get('error', 'Unknown error')}")
            results['classify_rna_sequences'] = False

    except Exception as e:
        print(f"   ❌ Exception: {e}")
        results['classify_rna_sequences'] = False

    return results

async def test_job_management():
    """Test job management tools."""
    from server import mcp

    print("\n🎛️ Testing Job Management")
    print("-" * 40)

    results = {}

    # Test list_jobs
    print("1. Testing list_jobs...")
    try:
        tool = mcp._tool_manager._tools['list_jobs']
        tool_result = await tool.run({})
        result = extract_result(tool_result)

        if result.get('status') == 'success':
            jobs = result.get('jobs', [])
            print(f"   ✅ Found {len(jobs)} jobs")
            if jobs:
                recent_job = jobs[0]
                print(f"   📝 Recent: {recent_job.get('job_name', 'N/A')} - {recent_job.get('status', 'N/A')}")
            results['list_jobs'] = True
        else:
            print(f"   ❌ Failed: {result.get('error', 'Unknown error')}")
            results['list_jobs'] = False

    except Exception as e:
        print(f"   ❌ Exception: {e}")
        results['list_jobs'] = False

    # Test job status check (use existing job if available)
    jobs_result = await mcp._tool_manager._tools['list_jobs'].run({})
    jobs_data = extract_result(jobs_result)

    if jobs_data.get('status') == 'success' and jobs_data.get('jobs'):
        job_id = jobs_data['jobs'][0]['job_id']

        print(f"\n2. Testing get_job_status for job {job_id}...")
        try:
            status_tool = mcp._tool_manager._tools['get_job_status']
            status_result = await status_tool.run({'job_id': job_id})
            status_data = extract_result(status_result)

            if 'status' in status_data:
                print(f"   ✅ Job status: {status_data.get('status', 'unknown')}")
                print(f"   📅 Submitted: {status_data.get('submitted_at', 'N/A')}")
                results['get_job_status'] = True
            else:
                print(f"   ❌ Failed to get status")
                results['get_job_status'] = False

        except Exception as e:
            print(f"   ❌ Exception: {e}")
            results['get_job_status'] = False

        print(f"\n3. Testing get_job_log for job {job_id}...")
        try:
            log_tool = mcp._tool_manager._tools['get_job_log']
            log_result = await log_tool.run({'job_id': job_id, 'tail': 5})
            log_data = extract_result(log_result)

            if 'logs' in log_data:
                logs = log_data.get('logs', [])
                print(f"   ✅ Retrieved {len(logs)} log lines")
                results['get_job_log'] = True
            else:
                print(f"   ❌ Failed to get logs")
                results['get_job_log'] = False

        except Exception as e:
            print(f"   ❌ Exception: {e}")
            results['get_job_log'] = False
    else:
        print("   ⏭️ No existing jobs to test status/log retrieval")
        results['get_job_status'] = None
        results['get_job_log'] = None

    return results

async def test_submit_workflow():
    """Test submit API workflow."""
    from server import mcp

    demo_file = "examples/data/demo_sequences.fasta"

    print("\n🚀 Testing Submit API Workflow")
    print("-" * 40)

    results = {}

    # Test submit_rna_embeddings
    print("1. Testing submit_rna_embeddings...")
    try:
        tool = mcp._tool_manager._tools['submit_rna_embeddings']
        tool_result = await tool.run({
            'input_file': demo_file,
            'job_name': 'integration_test_embeddings'
        })
        result = extract_result(tool_result)

        if result.get('status') == 'submitted' and result.get('job_id'):
            job_id = result['job_id']
            print(f"   ✅ Submitted: job_id = {job_id}")

            # Check status immediately
            status_tool = mcp._tool_manager._tools['get_job_status']
            status_result = await status_tool.run({'job_id': job_id})
            status_data = extract_result(status_result)
            print(f"   📊 Initial status: {status_data.get('status', 'unknown')}")

            results['submit_rna_embeddings'] = True
        else:
            print(f"   ❌ Failed: {result}")
            results['submit_rna_embeddings'] = False

    except Exception as e:
        print(f"   ❌ Exception: {e}")
        results['submit_rna_embeddings'] = False

    # Test submit_secondary_structure
    print("\n2. Testing submit_secondary_structure...")
    try:
        tool = mcp._tool_manager._tools['submit_secondary_structure']
        tool_result = await tool.run({
            'input_file': demo_file,
            'threshold': 0.6,
            'job_name': 'integration_test_structure'
        })
        result = extract_result(tool_result)

        if result.get('status') == 'submitted' and result.get('job_id'):
            job_id = result['job_id']
            print(f"   ✅ Submitted: job_id = {job_id}")
            results['submit_secondary_structure'] = True
        else:
            print(f"   ❌ Failed: {result}")
            results['submit_secondary_structure'] = False

    except Exception as e:
        print(f"   ❌ Exception: {e}")
        results['submit_secondary_structure'] = False

    return results

async def test_error_handling():
    """Test error handling."""
    from server import mcp

    print("\n🚫 Testing Error Handling")
    print("-" * 40)

    results = {}

    # Test with non-existent file
    print("1. Testing with non-existent file...")
    try:
        tool = mcp._tool_manager._tools['extract_rna_embeddings']
        tool_result = await tool.run({
            'input_file': '/nonexistent/file.fasta',
            'use_mock': True
        })
        result = extract_result(tool_result)

        if result.get('status') == 'error' and 'error' in result:
            print(f"   ✅ Proper error handling: {result['error']}")
            results['error_handling_file'] = True
        else:
            print(f"   ❌ Unexpected result: {result}")
            results['error_handling_file'] = False

    except Exception as e:
        print(f"   ❌ Exception: {e}")
        results['error_handling_file'] = False

    # Test with invalid task
    print("\n2. Testing with invalid task...")
    try:
        tool = mcp._tool_manager._tools['classify_rna_sequences']
        tool_result = await tool.run({
            'task': 'invalid_task',
            'input_file': 'examples/data/demo_sequences.fasta',
            'use_mock': True
        })
        result = extract_result(tool_result)

        if result.get('status') == 'error' and 'error' in result:
            print(f"   ✅ Proper error handling: {result['error']}")
            results['error_handling_task'] = True
        else:
            print(f"   ❌ Unexpected result: {result}")
            results['error_handling_task'] = False

    except Exception as e:
        print(f"   ❌ Exception: {e}")
        results['error_handling_task'] = False

    return results

async def main():
    """Run comprehensive integration tests."""
    print("🧬 RiNALMo MCP Integration Test Suite")
    print("=" * 50)

    # Run all test categories
    sync_results = await test_sync_tools()
    job_mgmt_results = await test_job_management()
    submit_results = await test_submit_workflow()
    error_results = await test_error_handling()

    # Combine all results
    all_results = {
        **sync_results,
        **job_mgmt_results,
        **submit_results,
        **error_results
    }

    # Generate summary
    total_tests = len([r for r in all_results.values() if r is not None])
    passed_tests = len([r for r in all_results.values() if r is True])
    failed_tests = len([r for r in all_results.values() if r is False])
    skipped_tests = len([r for r in all_results.values() if r is None])

    print("\n" + "=" * 50)
    print("📊 TEST SUMMARY")
    print("=" * 50)

    print(f"📈 Total Tests: {total_tests}")
    print(f"✅ Passed: {passed_tests}")
    print(f"❌ Failed: {failed_tests}")
    print(f"⏭️ Skipped: {skipped_tests}")
    print(f"📊 Pass Rate: {passed_tests/total_tests*100:.1f}%")

    print(f"\n📋 Detailed Results:")
    for test_name, result in all_results.items():
        if result is True:
            print(f"   ✅ {test_name}")
        elif result is False:
            print(f"   ❌ {test_name}")
        else:
            print(f"   ⏭️ {test_name} (skipped)")

    # Production readiness assessment
    critical_tests = ['extract_rna_embeddings', 'list_jobs', 'submit_rna_embeddings']
    critical_passed = all(all_results.get(test, False) for test in critical_tests)

    print(f"\n🏭 Production Ready: {'✅ YES' if critical_passed and passed_tests >= total_tests * 0.8 else '❌ NO'}")

    return all_results

if __name__ == "__main__":
    asyncio.run(main())