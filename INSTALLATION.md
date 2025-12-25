# RiNALMo MCP Server Installation Guide

## 🚀 Quick Start

This guide will help you install and configure the RiNALMo MCP server for use with Claude Code.

### Prerequisites

- Python 3.11+
- Claude Code CLI installed
- Git

### Step 1: Clone and Setup

```bash
# Navigate to your desired directory
cd /path/to/your/projects

# Clone the repository (if not already done)
# git clone <repository-url>
cd rinalmo_mcp

# Install Python dependencies
./env/bin/pip install fastmcp loguru torch numpy
```

### Step 2: Register with Claude Code

```bash
# Navigate to the MCP directory
cd /absolute/path/to/rinalmo_mcp

# Register the MCP server
claude mcp add RiNALMo -- $(pwd)/env/bin/python $(pwd)/src/server.py

# Verify registration
claude mcp list
```

You should see:
```
RiNALMo: /path/to/rinalmo_mcp/env/bin/python /path/to/rinalmo_mcp/src/server.py - ✓ Connected
```

### Step 3: Test Installation

```bash
# Run the integration test suite
python test_final.py
```

Expected output:
```
🧬 RiNALMo MCP Integration Test Suite
==================================================
📊 Pass Rate: 90.0%
🏭 Production Ready: ✅ YES
```

## 🛠️ Usage Examples

### In Claude Code Chat

#### 1. Discover Available Tools
```
What RiNALMo tools are available? List them with descriptions.
```

#### 2. RNA Embeddings (Quick Test)
```
Extract RNA embeddings from examples/data/demo_sequences.fasta using mock mode for testing
```

#### 3. Secondary Structure Prediction
```
Predict secondary structures for the RNA sequences in examples/data/demo_sequences.fasta with threshold=0.6 using mock mode
```

#### 4. RNA Classification
```
Classify RNA sequences for ncRNA detection using examples/data/demo_sequences.fasta with mock mode
```

#### 5. Background Job Processing
```
Submit a long-running RNA embeddings job for examples/data/demo_sequences.fasta and check its status
```

#### 6. Error Handling Test
```
Try to analyze a non-existent file: /fake/path.fasta
```

## 🎭 Mock Mode vs Real Mode

### Mock Mode (Recommended for Testing)
- **Fast execution** (< 5 seconds)
- **No model downloads** required
- **Consistent results** for testing
- **Use case**: Development, CI/CD, quick validation

```
Use extract_rna_embeddings with input_file='examples/data/demo_sequences.fasta' and use_mock=true
```

### Real Mode (Production Analysis)
- **Requires RiNALMo model** installation
- **Longer execution** times
- **Actual scientific** results
- **Use case**: Production analysis, research

```
Use extract_rna_embeddings with input_file='examples/data/demo_sequences.fasta' and use_mock=false
```

## 🔧 Available Tools

### Synchronous Tools (Fast Operations)
1. **extract_rna_embeddings** - Extract sequence embeddings
2. **predict_secondary_structure** - Predict RNA secondary structures
3. **classify_rna_sequences** - Classify RNA by function

### Asynchronous Tools (Background Jobs)
4. **submit_rna_embeddings** - Submit embedding extraction job
5. **submit_secondary_structure** - Submit structure prediction job
6. **submit_rna_classification** - Submit classification job
7. **submit_batch_rna_analysis** - Batch processing multiple files

### Job Management Tools
8. **list_jobs** - List all submitted jobs
9. **get_job_status** - Check job status
10. **get_job_result** - Get completed job results
11. **get_job_log** - View job execution logs
12. **cancel_job** - Cancel running jobs

## 🚫 Troubleshooting

### Server Won't Start
```bash
# Check Python environment
which python
$(pwd)/env/bin/python --version

# Test direct import
$(pwd)/env/bin/python -c "import sys; sys.path.insert(0, 'src'); from server import mcp; print('OK')"
```

### Tools Not Found
```bash
# Check tool registration
$(pwd)/env/bin/python -c "import sys; sys.path.insert(0, 'src'); from server import mcp; tools = mcp._tool_manager._tools; print(f'Found {len(tools)} tools')"
```

### Claude Code Connection Issues
```bash
# Remove and re-add server
claude mcp remove RiNALMo
claude mcp add RiNALMo -- $(pwd)/env/bin/python $(pwd)/src/server.py
claude mcp list
```

### Job Processing Issues
```bash
# Check job directory
ls -la jobs/

# View recent job logs
find jobs/ -name "job.log" -exec tail -10 {} \;

# Check job status directly
$(pwd)/env/bin/python -c "import sys; sys.path.insert(0, 'src'); from jobs.manager import job_manager; print(job_manager.list_jobs())"
```

## 📊 Performance Tips

### For Testing/Development
- Always use `use_mock=true` for fast execution
- Mock mode provides consistent, predictable results
- Perfect for CI/CD and automated testing

### For Production Analysis
- Use `use_mock=false` for real scientific results
- Submit long-running jobs using `submit_*` functions
- Monitor progress with `get_job_status`

### Batch Processing
- Use `submit_batch_rna_analysis` for multiple files
- Processes files in parallel for efficiency
- Monitor all jobs with `list_jobs`

## 🔒 Security Notes

- The server runs locally with your user permissions
- No external network access required for mock mode
- Job files stored in local `jobs/` directory
- All processing happens on your machine

## 📞 Support

If you encounter issues:

1. **Check test suite**: Run `python test_final.py`
2. **Verify installation**: Follow troubleshooting steps above
3. **Check logs**: Look in `jobs/*/job.log` for details
4. **Mock mode**: Use `use_mock=true` to isolate issues

## 🎯 Next Steps

Once installed successfully:

1. **Explore tools**: Ask Claude Code to list and explain each tool
2. **Test workflows**: Try the example prompts above
3. **Real analysis**: Switch to `use_mock=false` when ready
4. **Batch processing**: Process multiple files with batch tools

Enjoy analyzing RNA sequences with Claude Code! 🧬🤖