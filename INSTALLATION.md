# RiNALMo MCP Server Installation Guide

## 🚀 Quick Start

This guide will help you install and configure the RiNALMo MCP server for use with Claude Code.

### Prerequisites

- Python 3.10+
- Claude Code CLI installed
- Git

### Step 1: Clone and Setup

```bash
# Navigate to your desired directory
cd /path/to/your/projects

# Clone the repository (if not already done)
# git clone <repository-url>
cd rinalmo_mcp

# Clone upstream and install the pinned environment
bash quick_setup.sh
# Or manually:
git clone https://github.com/lbcb-sci/RiNALMo.git repo/RiNALMo
git -C repo/RiNALMo checkout 2c2c5c14a5ae609d8c560a5d9ca32e51e0288955
python3 -m venv env
./env/bin/pip install -r requirements.txt
# Optional acceleration on Ampere-or-newer GPUs:
./env/bin/pip install flash-attn==2.3.2
```

The loader automatically uses standard attention on CPU and pre-Ampere GPUs.
No manual source patch or GPU-specific model conversion is required.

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
./env/bin/python -m unittest discover -s tests -p 'test_regressions.py' -v
```

The command exits nonzero if any test fails.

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

### Real Mode (Scientific Validation)
- **Requires RiNALMo base model and a task-specific fine-tuned checkpoint**
- **Longer execution** times
- **Actual scientific** results
- **Use case**: Scientific validation when the base model and matching task checkpoint are available

```
Use extract_rna_embeddings with input_file='examples/data/demo_sequences.fasta' and use_mock=false
```

Set the corresponding fine-tuned checkpoint before using a downstream task:

```bash
export RINALMO_SS_CHECKPOINT=/data1024/macromnex/evidence/rinalmo_mcp/artifacts/model/checkpoints/rinalmo_giga_ss_bprna_ft.pt
export RINALMO_NCRNA_CHECKPOINT=/data1024/macromnex/evidence/rinalmo_mcp/artifacts/model/checkpoints/rinalmo_giga_ncrna_class_0_noise_ft.pt
export RINALMO_SPLICE_ACCEPTOR_CHECKPOINT=/data1024/macromnex/evidence/rinalmo_mcp/artifacts/model/checkpoints/rinalmo_giga_splice_acceptor_ft.pt
export RINALMO_SPLICE_DONOR_CHECKPOINT=/data1024/macromnex/evidence/rinalmo_mcp/artifacts/model/checkpoints/rinalmo_giga_splice_donor_ft.pt
export RINALMO_SPLICE_SITE_TYPE=donor
export RINALMO_RIBOSOME_LOADING_CHECKPOINT=/data1024/macromnex/evidence/rinalmo_mcp/artifacts/model/checkpoints/rinalmo_giga_mrl_ft.pt
export RINALMO_MODEL_CACHE_DIR=/data1024/macromnex/cache/rinalmo_mcp
export RINALMO_ALLOWED_ROOTS=/data1024/macromnex
```

The official Zenodo record does not publish an expression-level checkpoint.
Set `RINALMO_EXPRESSION_CHECKPOINT` only for a user-trained model.

If a checkpoint is absent, the tool returns an error instead of constructing a
random prediction head.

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
$(pwd)/env/bin/python -c "import asyncio, sys; sys.path.insert(0, 'src'); from server import mcp; print(f'Found {len(asyncio.run(mcp.get_tools()))} tools')"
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

### For Scientific Validation
- Use `use_mock=false` with the correct task checkpoint for real scientific results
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

1. **Check test suite**: Run `./env/bin/python -m unittest discover -s tests -p 'test_regressions.py' -v`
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
