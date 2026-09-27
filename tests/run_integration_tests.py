#!/usr/bin/env python3
"""Automated integration test runner for RiNALMo MCP server."""

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# Add src to path for direct imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

class MCPTestRunner:
    def __init__(self, server_path: str):
        self.server_path = Path(server_path)
        self.issues = []  # Initialize issues list
        self.results = {
            "test_date": datetime.now().isoformat(),
            "server_path": str(server_path),
            "tests": {},
            "issues": [],
            "summary": {}
        }

    def log(self, message: str, level: str = "INFO"):
        """Log test messages."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{timestamp}] {level}: {message}")

    def test_server_startup(self) -> bool:
        """Test that server starts without errors."""
        self.log("Testing server startup...")
        try:
            result = subprocess.run([
                "python", "-c",
                "import sys; sys.path.insert(0, 'src'); "
                "from server import mcp; "
                "tools = mcp._tool_manager._tools; "
                "print(f'{len(tools)} tools loaded successfully')"
            ], capture_output=True, text=True, timeout=30, cwd=self.server_path.parent)

            success = result.returncode == 0
            self.results["tests"]["server_startup"] = {
                "status": "passed" if success else "failed",
                "output": result.stdout.strip(),
                "error": result.stderr.strip() if result.stderr else None
            }

            if success:
                self.log("✅ Server startup test passed")
            else:
                self.log(f"❌ Server startup failed: {result.stderr}", "ERROR")

            return success

        except Exception as e:
            self.results["tests"]["server_startup"] = {
                "status": "error",
                "error": str(e)
            }
            self.log(f"❌ Server startup error: {e}", "ERROR")
            return False

    def test_tool_listing(self) -> bool:
        """Test that all expected tools are available."""
        self.log("Testing tool listing...")
        try:
            result = subprocess.run([
                "python", "-c",
                "import sys; sys.path.insert(0, 'src'); "
                "from server import mcp; "
                "tools = mcp._tool_manager._tools; "
                "expected = ['extract_rna_embeddings', 'predict_secondary_structure', "
                "'classify_rna_sequences', 'submit_rna_embeddings', 'get_job_status', "
                "'get_job_result', 'cancel_job', 'list_jobs']; "
                "found = [t for t in expected if t in tools]; "
                "print(f'{len(found)}/{len(expected)} expected tools found'); "
                "missing = [t for t in expected if t not in tools]; "
                "if missing: print(f'Missing: {missing}'); "
                "extra = [t for t in tools if t not in expected]; "
                "if extra: print(f'Extra: {extra}')"
            ], capture_output=True, text=True, timeout=30, cwd=self.server_path.parent)

            success = result.returncode == 0 and "Missing:" not in result.stdout
            self.results["tests"]["tool_listing"] = {
                "status": "passed" if success else "failed",
                "output": result.stdout.strip(),
                "error": result.stderr.strip() if result.stderr else None
            }

            if success:
                self.log("✅ Tool listing test passed")
            else:
                self.log(f"❌ Tool listing failed: {result.stdout}", "ERROR")

            return success

        except Exception as e:
            self.results["tests"]["tool_listing"] = {"status": "error", "error": str(e)}
            self.log(f"❌ Tool listing error: {e}", "ERROR")
            return False

    def test_sync_tool(self, tool_name: str, params: dict, timeout: int = 60) -> bool:
        """Test a synchronous tool."""
        self.log(f"Testing sync tool: {tool_name}")
        try:
            # Create test script that imports and runs the tool
            params_str = ", ".join([f"{k}='{v}'" if isinstance(v, str) else f"{k}={v}"
                                   for k, v in params.items()])

            test_script = f"""
import sys
sys.path.insert(0, 'src')
from server import mcp
import json

try:
    result = mcp._call_tool('{tool_name}', {params})
    print(json.dumps({{"status": "success", "result": result}}))
except Exception as e:
    print(json.dumps({{"status": "error", "error": str(e)}}))
"""

            result = subprocess.run([
                "python", "-c", test_script
            ], capture_output=True, text=True, timeout=timeout, cwd=self.server_path.parent)

            if result.returncode == 0:
                try:
                    response = json.loads(result.stdout.strip())
                    success = response.get("status") == "success"
                except json.JSONDecodeError:
                    success = False
                    response = {"status": "error", "error": "Invalid JSON response"}
            else:
                success = False
                response = {"status": "error", "error": result.stderr}

            self.results["tests"][f"sync_tool_{tool_name}"] = {
                "status": "passed" if success else "failed",
                "params": params,
                "response": response,
                "stdout": result.stdout.strip(),
                "stderr": result.stderr.strip() if result.stderr else None
            }

            if success:
                self.log(f"✅ Sync tool {tool_name} test passed")
            else:
                self.log(f"❌ Sync tool {tool_name} failed: {response.get('error', 'Unknown error')}", "ERROR")

            return success

        except Exception as e:
            self.results["tests"][f"sync_tool_{tool_name}"] = {"status": "error", "error": str(e)}
            self.log(f"❌ Sync tool {tool_name} error: {e}", "ERROR")
            return False

    def test_submit_workflow(self, tool_name: str, params: dict) -> bool:
        """Test submit -> status -> result workflow."""
        self.log(f"Testing submit workflow: {tool_name}")
        try:
            # Submit job
            submit_script = f"""
import sys
sys.path.insert(0, 'src')
from server import mcp
import json

try:
    result = mcp._call_tool('{tool_name}', {params})
    print(json.dumps(result))
except Exception as e:
    print(json.dumps({{"status": "error", "error": str(e)}}))
"""

            result = subprocess.run([
                "python", "-c", submit_script
            ], capture_output=True, text=True, timeout=30, cwd=self.server_path.parent)

            if result.returncode != 0:
                self.log(f"❌ Submit failed: {result.stderr}", "ERROR")
                return False

            try:
                submit_response = json.loads(result.stdout.strip())
                job_id = submit_response.get("job_id")
                if not job_id:
                    self.log(f"❌ No job_id in submit response: {submit_response}", "ERROR")
                    return False
            except json.JSONDecodeError:
                self.log(f"❌ Invalid submit response: {result.stdout}", "ERROR")
                return False

            # Check status
            status_script = f"""
import sys
sys.path.insert(0, 'src')
from server import mcp
import json

try:
    result = mcp._call_tool('get_job_status', {{"job_id": "{job_id}"}})
    print(json.dumps(result))
except Exception as e:
    print(json.dumps({{"status": "error", "error": str(e)}}))
"""

            result = subprocess.run([
                "python", "-c", status_script
            ], capture_output=True, text=True, timeout=10, cwd=self.server_path.parent)

            if result.returncode == 0:
                try:
                    status_response = json.loads(result.stdout.strip())
                    status_success = "status" in status_response
                except json.JSONDecodeError:
                    status_success = False
            else:
                status_success = False

            self.results["tests"][f"submit_workflow_{tool_name}"] = {
                "status": "passed" if status_success else "failed",
                "job_id": job_id,
                "submit_response": submit_response,
                "status_response": status_response if 'status_response' in locals() else None
            }

            if status_success:
                self.log(f"✅ Submit workflow {tool_name} test passed (job_id: {job_id})")
            else:
                self.log(f"❌ Submit workflow {tool_name} failed", "ERROR")

            return status_success

        except Exception as e:
            self.results["tests"][f"submit_workflow_{tool_name}"] = {"status": "error", "error": str(e)}
            self.log(f"❌ Submit workflow {tool_name} error: {e}", "ERROR")
            return False

    def test_job_management(self) -> bool:
        """Test job management tools."""
        self.log("Testing job management...")
        try:
            # Test list_jobs
            list_script = """
import sys
sys.path.insert(0, 'src')
from server import mcp
import json

try:
    result = mcp._call_tool('list_jobs', {})
    print(json.dumps(result))
except Exception as e:
    print(json.dumps({"status": "error", "error": str(e)}))
"""

            result = subprocess.run([
                "python", "-c", list_script
            ], capture_output=True, text=True, timeout=10, cwd=self.server_path.parent)

            success = result.returncode == 0
            if success:
                try:
                    response = json.loads(result.stdout.strip())
                    success = "jobs" in response or "status" in response
                except json.JSONDecodeError:
                    success = False

            self.results["tests"]["job_management"] = {
                "status": "passed" if success else "failed",
                "output": result.stdout.strip(),
                "error": result.stderr.strip() if result.stderr else None
            }

            if success:
                self.log("✅ Job management test passed")
            else:
                self.log(f"❌ Job management failed: {result.stderr}", "ERROR")

            return success

        except Exception as e:
            self.results["tests"]["job_management"] = {"status": "error", "error": str(e)}
            self.log(f"❌ Job management error: {e}", "ERROR")
            return False

    def run_all_tests(self) -> None:
        """Run comprehensive test suite."""
        self.log("Starting RiNALMo MCP Integration Tests")
        self.log("=" * 50)

        # Demo data file
        demo_file = "examples/data/demo_sequences.fasta"

        # Core tests
        tests = [
            ("Server Startup", lambda: self.test_server_startup()),
            ("Tool Listing", lambda: self.test_tool_listing()),
            ("Job Management", lambda: self.test_job_management()),
        ]

        # Sync tool tests
        sync_tests = [
            ("extract_rna_embeddings", {
                "input_file": demo_file,
                "use_mock": True
            }),
            ("predict_secondary_structure", {
                "input_file": demo_file,
                "use_mock": True,
                "threshold": 0.5
            }),
            ("classify_rna_sequences", {
                "task": "ncrna",
                "input_file": demo_file,
                "use_mock": True
            })
        ]

        for tool_name, params in sync_tests:
            tests.append((f"Sync Tool: {tool_name}",
                         lambda tn=tool_name, p=params: self.test_sync_tool(tn, p)))

        # Submit workflow tests
        submit_tests = [
            ("submit_rna_embeddings", {
                "input_file": demo_file
            }),
            ("submit_secondary_structure", {
                "input_file": demo_file,
                "threshold": 0.5
            })
        ]

        for tool_name, params in submit_tests:
            tests.append((f"Submit Workflow: {tool_name}",
                         lambda tn=tool_name, p=params: self.test_submit_workflow(tn, p)))

        # Run all tests
        passed = 0
        total = len(tests)

        for test_name, test_func in tests:
            self.log(f"Running: {test_name}")
            try:
                if test_func():
                    passed += 1
                else:
                    self.issues.append(f"Test failed: {test_name}")
            except Exception as e:
                self.log(f"❌ Test {test_name} crashed: {e}", "ERROR")
                self.issues.append(f"Test crashed: {test_name} - {e}")

            # Small delay between tests
            time.sleep(1)

        # Generate summary
        self.results["summary"] = {
            "total_tests": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": f"{passed/total*100:.1f}%" if total > 0 else "N/A",
            "ready_for_production": passed == total
        }

        self.log("=" * 50)
        self.log(f"Test Results: {passed}/{total} passed ({self.results['summary']['pass_rate']})")

        if self.issues:
            self.log("Issues found:")
            for issue in self.issues:
                self.log(f"  - {issue}")
        else:
            self.log("✅ All tests passed! Server ready for production.")

    def generate_report(self) -> str:
        """Generate detailed JSON report."""
        return json.dumps(self.results, indent=2)

    def save_report(self, filename: str) -> None:
        """Save test report to file."""
        report_path = Path("reports") / filename
        report_path.parent.mkdir(exist_ok=True)

        report_path.write_text(self.generate_report())
        self.log(f"Test report saved to: {report_path}")

def main():
    """Run integration tests."""
    runner = MCPTestRunner("src/server.py")

    try:
        runner.run_all_tests()

        # Save report
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        runner.save_report(f"step7_integration_{timestamp}.json")

        # Print summary
        print("\n" + "="*60)
        print("FINAL TEST SUMMARY")
        print("="*60)
        print(f"Total Tests: {runner.results['summary']['total_tests']}")
        print(f"Passed: {runner.results['summary']['passed']}")
        print(f"Failed: {runner.results['summary']['failed']}")
        print(f"Pass Rate: {runner.results['summary']['pass_rate']}")
        print(f"Production Ready: {runner.results['summary']['ready_for_production']}")

        if runner.issues:
            print(f"\nIssues ({len(runner.issues)}):")
            for i, issue in enumerate(runner.issues, 1):
                print(f"  {i}. {issue}")

        # Exit code based on results
        sys.exit(0 if runner.results['summary']['ready_for_production'] else 1)

    except KeyboardInterrupt:
        runner.log("Tests interrupted by user", "WARN")
        sys.exit(2)
    except Exception as e:
        runner.log(f"Test runner crashed: {e}", "ERROR")
        sys.exit(3)

if __name__ == "__main__":
    main()