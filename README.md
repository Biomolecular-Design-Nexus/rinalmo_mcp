# RiNALMo MCP

> Comprehensive RNA sequence analysis using RiNALMo (650M parameter RNA Language Model) through Model Context Protocol (MCP)

## Quick Start with Docker

### Approach 1: Pull Pre-built Image from GitHub
```bash
docker pull ghcr.io/macromnex/rinalmo_mcp:latest
claude mcp add rinalmo -- docker run -i --rm --user `id -u`:`id -g` --gpus all --ipc=host -v `pwd`:`pwd` ghcr.io/macromnex/rinalmo_mcp:latest
```

### Approach 2: Build Docker Image Locally
```bash
git clone https://github.com/MacromNex/rinalmo_mcp.git
cd rinalmo_mcp
docker build -t rinalmo_mcp:latest .
claude mcp add rinalmo -- docker run -i --rm --user `id -u`:`id -g` --gpus all --ipc=host -v `pwd`:`pwd` rinalmo_mcp:latest
```

**Note:** Run from your project directory; `` `pwd` `` is mounted so the server can read your inputs and write outputs.
Use absolute paths under that directory for input and output files.

The image bakes the RiNALMo giga-v1 base model and the five fine-tuned task heads from the official Zenodo
record 15043668 (~15.6 GB) under `/opt/rinalmo`, with the `RINALMO_*_CHECKPOINT` variables preset.
`RINALMO_ALLOWED_ROOTS=/` is set so the server accepts input paths from the mounted directory; override with
`-e RINALMO_ALLOWED_ROOTS=...` to restrict it. Without `--gpus all` the model runs on CPU (slow).

## Table of Contents
- [Overview](#overview)
- [Installation](#installation)
- [Local Usage (Scripts)](#local-usage-scripts)
- [MCP Server Installation](#mcp-server-installation)
- [Using with Claude Code](#using-with-claude-code)
- [Using with Gemini CLI](#using-with-gemini-cli)
- [Available Tools](#available-tools)
- [Examples](#examples)
- [Troubleshooting](#troubleshooting)

## Overview

RiNALMo MCP provides access to state-of-the-art RNA sequence analysis capabilities through the RiNALMo (Ribonucleic Acid Language Model) framework. This MCP server offers both synchronous (fast) and asynchronous (scalable) APIs for comprehensive RNA analysis, from basic sequence embeddings to complex regulatory predictions.

### Features
- **RNA Sequence Embeddings**: Extract 1280-dimensional dense vector representations using RiNALMo
- **Secondary Structure Prediction**: Predict RNA base-pairing patterns with contact matrices
- **Multi-task Classification**: 4 specialized prediction tasks (ncRNA classification, splice sites, expression, ribosome loading)
- **Batch Processing**: Comprehensive analysis of multiple files simultaneously
- **Job Management**: Complete async workflow with status tracking and result retrieval
- **Mock Mode**: Fast testing mode without loading heavy models

### Directory Structure
```
./
├── README.md               # This file
├── env/                    # Isolated Python venv (symlink)
├── src/
│   ├── server.py           # Main MCP server with 12 tools
│   └── jobs/               # Job management system
├── scripts/
│   ├── extract_rna_embeddings.py      # RNA sequence embedding extraction
│   ├── predict_rna_secondary_structure.py  # Secondary structure prediction
│   ├── classify_rna_sequences.py      # Multi-task RNA classification
│   ├── analyze_rna_batch.py           # Comprehensive batch analysis
│   └── lib/                # Shared utilities and model wrappers
├── examples/
│   └── data/               # Demo data (25 sequences + CSV files)
├── configs/                # Configuration templates (5 files)
├── repo/                   # Original RiNALMo repository
└── jobs/                   # Job persistence and outputs
```

---

## Installation

### Prerequisites
- Python 3.10+
- Git
- CUDA 11.8-compatible GPU for GPU inference; real CPU inference is supported
- `flash-attn==2.3.2` is optional and used automatically on Ampere-or-newer GPUs
- At least 20GB free on `/data1024` (or `RINALMO_WORK_ROOT`) for the environment and model

### Quick Setup

The easiest way to set up the environment is using the provided setup script:

```bash
cd rinalmo_mcp
bash quick_setup.sh
```

The script clones the official `lbcb-sci/RiNALMo` commit
`2c2c5c14a5ae609d8c560a5d9ca32e51e0288955`, creates an isolated venv,
and installs `requirements.txt`.

### Manual Installation (Alternative)

If you prefer manual installation:

```bash
git clone https://github.com/lbcb-sci/RiNALMo.git repo/RiNALMo
git -C repo/RiNALMo checkout 2c2c5c14a5ae609d8c560a5d9ca32e51e0288955
python3 -m venv env
./env/bin/python -m pip install -r requirements.txt
# Optional acceleration for Ampere-or-newer GPUs:
./env/bin/python -m pip install flash-attn==2.3.2
```

The shared model loader selects FlashAttention on Ampere-or-newer GPUs and
automatically falls back to the upstream standard-attention implementation on
CPU and pre-Ampere GPUs such as Tesla T4. The fallback converts the official
fused `Wqkv` weights into the equivalent `to_q`/`to_k`/`to_v` layout, so it uses
the same pretrained parameters.

Scientific downstream prediction still requires a matching fine-tuned task
checkpoint. Mock and untrained-head outputs must not be reported as scientific
validation.

---

## Local Usage (Scripts)

You can use the scripts directly without MCP for local processing.

For real-model commands, use the verified cache location and allowed root:

```bash
export RINALMO_ALLOWED_ROOTS=/data1024/macromnex
export RINALMO_MODEL_CACHE_DIR=/data1024/macromnex/cache/rinalmo_mcp/pretrained
```

Mock commands do not require model weights or task checkpoints.

### Available Scripts

| Script | Description | Example Runtime |
|--------|-------------|-----------------|
| `extract_rna_embeddings.py` | Extract 1280-dimensional RNA embeddings using RiNALMo | ~3 min (25 seq) |
| `predict_rna_secondary_structure.py` | Predict RNA secondary structures with contact matrices | ~3 min (25 seq) |
| `classify_rna_sequences.py` | Multi-task RNA classification (4 tasks available) | ~3 min (8 seq) |
| `analyze_rna_batch.py` | Comprehensive batch analysis of multiple files | ~20+ min |

### Script Examples

#### RNA Embeddings Extraction

```bash
# Extract embeddings from demo sequences
./env/bin/python scripts/extract_rna_embeddings.py \
  --input examples/data/demo_sequences.fasta \
  --output results/embeddings.npz \
  --batch-size 8

# With mock mode (faster, for testing)
./env/bin/python scripts/extract_rna_embeddings.py \
  --input examples/data/demo_sequences.fasta \
  --output results/embeddings.npz \
  --use-mock
```

**Parameters:**
- `--input, -i`: Path to FASTA file with RNA sequences (required)
- `--output, -o`: Output file, normally `.npz` or `.json`
- `--batch-size`: Processing batch size (default: 8)
- `--use-mock`: Use mock model for testing (default: false)
- `--config`: Path to config file (optional)

#### Secondary Structure Prediction

```bash
./env/bin/python scripts/predict_rna_secondary_structure.py \
  --input examples/data/demo_sequences.fasta \
  --output results/structures.npz \
  --thresholds 0.3,0.5,0.7 \
  --batch-size 2 \
  --checkpoint /data1024/macromnex/evidence/rinalmo_mcp/artifacts/model/checkpoints/rinalmo_giga_ss_bprna_ft.pt
```

#### RNA Classification

```bash
# ncRNA classification
./env/bin/python scripts/classify_rna_sequences.py \
  --task ncrna \
  --input examples/data/ncrna_demo.csv \
  --output results/classification.npz \
  --checkpoint /data1024/macromnex/evidence/rinalmo_mcp/artifacts/model/checkpoints/rinalmo_giga_ncrna_class_0_noise_ft.pt \
  --class-map /data1024/macromnex/evidence/rinalmo_mcp/artifacts/p2/ncrna-benchmark/class_mapping.json

# Other available tasks: splice_site, expression, ribosome_loading
```

#### Batch Analysis

```bash
./env/bin/python scripts/analyze_rna_batch.py \
  --input examples/data \
  --output results/batch_analysis \
  --tasks embeddings,ncrna \
  --max-sequences 5
```

The real-model batch command requires `RINALMO_NCRNA_CHECKPOINT` and
`RINALMO_CLASS_MAP_FILE` for the ncRNA task. Add `--use-mock` for a
model-free smoke test.

---

## MCP Server Installation

### Option 1: Install with fastmcp (requires `uv`)

```bash
# Install MCP server for Claude Code
command -v uv
fastmcp install claude-code src/server.py --name RiNALMo
```

The generated Claude launcher uses `uv run`; install `uv` first or use one of
the direct registration options below.

### Option 2: Manual Installation for Claude Code

```bash
# Add MCP server to Claude Code
claude mcp add RiNALMo -- $(pwd)/env/bin/python $(pwd)/src/server.py

# Verify installation
claude mcp list
```

### Option 3: Use an explicit MCP config file

Create `rinalmo-mcp.json`:

```json
{
  "mcpServers": {
    "RiNALMo": {
      "type": "stdio",
      "command": "<ABSOLUTE_PROJECT_PATH>/env/bin/python",
      "args": ["<ABSOLUTE_PROJECT_PATH>/src/server.py"],
      "env": {
        "RINALMO_ALLOWED_ROOTS": "/data1024/macromnex",
        "RINALMO_PYTHON": "<ABSOLUTE_PROJECT_PATH>/env/bin/python"
      }
    }
  }
}
```

Then run:

```bash
claude --mcp-config rinalmo-mcp.json --strict-mcp-config
```

---

## Using with Claude Code

After installing the MCP server, you can use it directly in Claude Code.

### Quick Start

```bash
# Start Claude Code
claude
```

### Example Prompts

#### Tool Discovery
```
What RNA-FM tools are available?
```

#### Basic Embeddings
```
Use extract_rna_embeddings with input_file @examples/data/demo_sequences.fasta and use_mock true
```

#### Structure Prediction
```
Predict secondary structure for @examples/data/demo_sequences.fasta with threshold 0.6 using mock mode
```

#### RNA Classification
```
Classify RNA sequences with task "ncrna" using @examples/data/ncrna_demo.csv in mock mode
```

#### Long-Running Tasks (Submit API)
```
Submit RNA embeddings extraction for @examples/data/demo_sequences.fasta
Then check the job status
```

#### Batch Processing
```
Submit batch RNA analysis for input files:
- @examples/data/demo_sequences.fasta
- @examples/data/ncrna_demo.csv
- @examples/data/expression_demo.csv

Use analysis type "all" and mock mode
```

### Using @ References

In Claude Code, use `@` to reference files and directories:

| Reference | Description |
|-----------|-------------|
| `@examples/data/demo_sequences.fasta` | Reference demo FASTA file |
| `@examples/data/ncrna_demo.csv` | Reference ncRNA demo file |
| `@configs/default_config.json` | Reference config file |
| `@results/` | Reference output directory |

---

## Using with Gemini CLI

### Configuration

Add to `~/.gemini/settings.json`:

```json
{
  "mcpServers": {
    "RiNALMo": {
      "command": "<ABSOLUTE_PROJECT_PATH>/env/bin/python",
      "args": ["<ABSOLUTE_PROJECT_PATH>/src/server.py"],
      "env": {
        "RINALMO_ALLOWED_ROOTS": "/data1024/macromnex",
        "RINALMO_PYTHON": "<ABSOLUTE_PROJECT_PATH>/env/bin/python"
      },
      "trust": true
    }
  }
}
```

For project-scoped configurations or headless runs, also set
`GEMINI_CLI_TRUST_WORKSPACE=true`. `--skip-trust` only handles confirmation
prompts and does not enable project MCP discovery by itself.

### Example Prompts

```bash
# Start Gemini CLI
gemini

# Example prompts (same as Claude Code)
> What tools are available?
> Use extract_rna_embeddings with file examples/data/demo_sequences.fasta
```

---

## Available Tools

### Quick Operations (Sync API)

These tools return results immediately (< 10 minutes):

| Tool | Description | Parameters |
|------|-------------|------------|
| `extract_rna_embeddings` | Extract 1280-dimensional RNA embeddings | `input_file`, `output_file`, `batch_size`, `use_mock`, `config_file` |
| `predict_secondary_structure` | Predict RNA secondary structures | `input_file`, `output_file`, `threshold`, `use_mock`, `config_file` |
| `classify_rna_sequences` | Multi-task RNA classification | `task`, `input_file`, `output_file`, `use_mock`, `config_file` |

### Long-Running Tasks (Submit API)

These tools return a job_id for tracking (> 10 minutes):

| Tool | Description | Parameters |
|------|-------------|------------|
| `submit_rna_embeddings` | Submit embeddings extraction for background processing | `input_file`, `output_dir`, `use_mock`, `config_file`, `job_name` |
| `submit_secondary_structure` | Submit structure prediction for background processing | `input_file`, `output_dir`, `threshold`, `use_mock`, `config_file`, `job_name` |
| `submit_rna_classification` | Submit classification for background processing | `task`, `input_file`, `output_dir`, `use_mock`, `config_file`, `job_name` |
| `submit_batch_rna_analysis` | Submit comprehensive batch analysis | `input_files`, `analysis_type`, `output_dir`, `use_mock`, `job_name` |

### Job Management Tools

| Tool | Description |
|------|-------------|
| `get_job_status` | Check job progress and status |
| `get_job_result` | Get results when completed |
| `get_job_log` | View execution logs |
| `cancel_job` | Cancel running job |
| `list_jobs` | List all jobs with filtering |

### Available Classification Tasks

| Task | Description | Output Type | Classes |
|------|-------------|-------------|---------|
| `ncrna` | Non-coding RNA classification | 88 Rfam classes | Official ncRNA checkpoint |
| `splice_site` | Splice site prediction | Binary | Splice site or not |
| `expression` | Gene expression prediction | Continuous | Expression level |
| `ribosome_loading` | Ribosome loading efficiency | Continuous | Loading percentage |

---

## Examples

### Example 1: Basic RNA Embedding Analysis

**Goal:** Extract dense vector representations from RNA sequences

**Using Script:**
```bash
./env/bin/python scripts/extract_rna_embeddings.py \
  --input examples/data/demo_sequences.fasta \
  --output results/example1.npz \
  --use-mock
```

**Using MCP (in Claude Code):**
```
Use extract_rna_embeddings to process @examples/data/demo_sequences.fasta and save results to results/example1.npz with use_mock true
```

**Expected Output:**
- Embeddings shape: [25, variable_length, 1280]
- Processing summary with sequence statistics
- NPZ file with embeddings and metadata

### Example 2: RNA Classification

**Goal:** Classify RNA sequences by functional family

**Using Script:**
```bash
./env/bin/python scripts/classify_rna_sequences.py \
  --task ncrna \
  --input examples/data/ncrna_demo.csv \
  --output results/example2.npz \
  --use-mock
```

**Using MCP (in Claude Code):**
```
Run classify_rna_sequences with task "ncrna" on @examples/data/ncrna_demo.csv using mock mode
```

**Expected Output:**
- Class predictions for 8 sequences (88 Rfam class indices)
- Probability matrices [8, 88]
- Classification report with accuracy metrics

### Example 3: Batch Processing

**Goal:** Process multiple files with comprehensive analysis

**Using Script:**
```bash
./env/bin/python scripts/analyze_rna_batch.py \
  --input examples/data \
  --output results/example3/ \
  --tasks embeddings,ncrna \
  --max-sequences 5 \
  --use-mock
```

**Using MCP (in Claude Code):**
```
Submit batch RNA analysis with submit_batch_rna_analysis for these sequence files:
- @examples/data/demo_sequences.fasta
- @examples/data/ncrna_demo.csv
- @examples/data/splice_sites_demo.csv
- @examples/data/expression_demo.csv
- @examples/data/ribosome_loading_demo.csv

Use analysis_type "all" and mock mode
```

**Expected Output:**
- Results from each file and task
- Diversity analysis across sequences
- Comprehensive batch processing report

---

## Demo Data

The `examples/data/` directory contains sample data for testing:

| File | Description | Sequences | Use With |
|------|-------------|-----------|----------|
| `demo_sequences.fasta` | General RNA sequences (6-73 nt) | 25 | All tools |
| `ncrna_demo.csv` | ncRNA classification data | 8 | classify_rna_sequences (ncrna) |
| `expression_demo.csv` | Gene expression data | 9 | classify_rna_sequences (expression) |
| `ribosome_loading_demo.csv` | Ribosome loading data | 8 | classify_rna_sequences (ribosome_loading) |
| `splice_sites_demo.csv` | Splice site data | 8 | classify_rna_sequences (splice_site) |

**Demo Data Characteristics:**
- **Sequence Types**: tRNA-like, rRNA-like, miRNA precursors, snRNA, basic sequences
- **Length Range**: 6-73 nucleotides
- **Formats**: FASTA for general use, CSV for specific tasks with labels
- **Quality**: Hand-curated examples representing real RNA biology

---

## Configuration Files

The `configs/` directory contains configuration templates:

| Config | Description | Parameters |
|--------|-------------|------------|
| `default_config.json` | Base configuration template | 15 parameters |
| `rna_embeddings_config.json` | Embeddings extraction settings | batch_size, device, pooling |
| `secondary_structure_config.json` | Structure prediction settings | thresholds, contact maps, output |
| `rna_classification_config.json` | Multi-task classification settings | task classes, probabilities, metrics |
| `batch_analysis_config.json` | Batch processing settings | file_types, analysis_options |

### Config Example

```json
{
  "model": {
    "name": "giga-v1",
    "device": "auto",
    "use_mock": false
  },
  "processing": {
    "batch_size": 8,
    "use_amp": true
  },
  "output": {
    "format": "npz"
  }
}
```

### Real-Model Checkpoints

Real downstream tools fail closed unless a matching fine-tuned checkpoint is
configured:

```bash
export RINALMO_MODEL_CACHE_DIR=/data1024/macromnex/cache/rinalmo_mcp/pretrained
export RINALMO_ALLOWED_ROOTS=/data1024/macromnex
export RINALMO_SS_CHECKPOINT=/data1024/macromnex/evidence/rinalmo_mcp/artifacts/model/checkpoints/rinalmo_giga_ss_bprna_ft.pt
export RINALMO_NCRNA_CHECKPOINT=/data1024/macromnex/evidence/rinalmo_mcp/artifacts/model/checkpoints/rinalmo_giga_ncrna_class_0_noise_ft.pt
export RINALMO_SPLICE_ACCEPTOR_CHECKPOINT=/data1024/macromnex/evidence/rinalmo_mcp/artifacts/model/checkpoints/rinalmo_giga_splice_acceptor_ft.pt
export RINALMO_SPLICE_DONOR_CHECKPOINT=/data1024/macromnex/evidence/rinalmo_mcp/artifacts/model/checkpoints/rinalmo_giga_splice_donor_ft.pt
export RINALMO_SPLICE_SITE_TYPE=donor
export RINALMO_RIBOSOME_LOADING_CHECKPOINT=/data1024/macromnex/evidence/rinalmo_mcp/artifacts/model/checkpoints/rinalmo_giga_mrl_ft.pt
export RINALMO_CLASS_MAP_FILE=/data1024/macromnex/evidence/rinalmo_mcp/artifacts/p2/ncrna-benchmark/class_mapping.json
```

Official fine-tuned weights are published at
`https://zenodo.org/records/15043668`. The record includes ten secondary
structure variants, donor/acceptor splice-site weights, mean ribosome loading,
and two ncRNA noise variants. It does not include an expression-level
checkpoint; set `RINALMO_EXPRESSION_CHECKPOINT` only for a user-trained model.

An explicit checkpoint can also be supplied directly:

```bash
./env/bin/python scripts/classify_rna_sequences.py \
  --task splice_site \
  --input examples/data/splice_sites_demo.csv \
  --checkpoint /data1024/macromnex/evidence/rinalmo_mcp/artifacts/model/checkpoints/rinalmo_giga_splice_donor_ft.pt \
  --splice-site-type donor \
  --output results/splice_donor.npz
```

For ncRNA, `--class-map` or `RINALMO_CLASS_MAP_FILE` converts the checkpoint's
numeric class index into the corresponding Rfam family name.

---

## Troubleshooting

### Environment Issues

**Problem:** Environment not found
```bash
# Recreate environment
bash quick_setup.sh
```

**Problem:** Import errors
```bash
# Verify RiNALMo installation
PYTHONPATH="$PWD/repo/RiNALMo" ./env/bin/python -c "from rinalmo.pretrained import get_pretrained_model; print('OK')"

# Check environment
./env/bin/python -c "import torch, numpy; print(f'PyTorch: {torch.__version__}')"
```

**Problem:** CUDA issues
```bash
# Check CUDA support
./env/bin/python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

# Use CPU mode if needed
./env/bin/python scripts/extract_rna_embeddings.py --input examples/data/demo_sequences.fasta --output results/cpu.npz --config configs/cpu_config.json --use-mock
```

### MCP Issues

**Problem:** Server not found in Claude Code
```bash
# Check MCP registration
claude mcp list

# Re-add if needed
claude mcp remove RiNALMo
claude mcp add RiNALMo -- $(pwd)/env/bin/python $(pwd)/src/server.py
```

**Problem:** Tools not working
```bash
# Test server directly
./env/bin/python -m unittest discover -s tests -p 'test_regressions.py' -v

# Check tool availability
./env/bin/python -c "
import asyncio, sys
sys.path.insert(0, 'src')
from server import mcp
print(asyncio.run(mcp.get_tools()))
"
```

### Job Issues

**Problem:** Job stuck in pending
```bash
# Check job directory
ls -la jobs/

# View job log using Claude Code
# Use get_job_log with job_id "<job_id>" to see error details
```

**Problem:** Job failed
```bash
# Use Claude Code to check job status and logs
# Use get_job_status with job_id "<job_id>"
# Use get_job_log with job_id "<job_id>" and tail 0 for complete log
```

**Problem:** Out of memory errors
```bash
# Reduce batch size
./env/bin/python scripts/extract_rna_embeddings.py --batch-size 2 --input examples/data/demo_sequences.fasta

# Use mock mode for testing
./env/bin/python scripts/extract_rna_embeddings.py --use-mock --input examples/data/demo_sequences.fasta

# Monitor GPU memory
nvidia-smi
```

### Performance Issues

**Problem:** Slow processing
```bash
# Use mock mode for development
Use extract_rna_embeddings with use_mock true for faster testing

# Reduce dataset size
head -10 examples/data/demo_sequences.fasta > small_test.fasta

# Enable GPU acceleration
export CUDA_VISIBLE_DEVICES=0
```

**Problem:** Model loading timeout
```bash
# Check network connection (models download from internet)
# Use mock mode to skip model loading
# Increase timeout in config files
```

---

## Development

### Running Tests

```bash
# Activate environment
# Test basic functionality
./env/bin/python -m unittest discover -s tests -p 'test_regressions.py' -v

# Test individual tools
./env/bin/python tests/test_tools_working.py
```

### Starting Dev Server

```bash
# Run MCP server in dev mode
fastmcp dev src/server.py

# Test server with mock data
./env/bin/python scripts/extract_rna_embeddings.py --input examples/data/demo_sequences.fasta --use-mock
```

### Mock Mode for Development

All tools support `use_mock=true` parameter for fast development/testing:
- **extract_rna_embeddings**: Returns random embeddings with correct shapes
- **predict_secondary_structure**: Returns random contact matrices
- **classify_rna_sequences**: Returns random classifications
- **All submit tools**: Support mock mode for testing job workflows

---

## Performance Characteristics

### Sync Tools Performance (with mock mode)
- **Processing Time**: < 5 seconds for all tools
- **Memory Usage**: Minimal GPU memory
- **Max Recommended**: Any size (mock data)

### Sync Tools Performance (real models)
- **extract_rna_embeddings**: ~3 minutes for 25 sequences, < 1000 sequences max
- **predict_secondary_structure**: ~3 minutes for 25 sequences, < 100 sequences max
- **classify_rna_sequences**: ~3 minutes for 8 sequences, < 100 sequences max

### Resource Requirements

**Minimum (Mock Mode):**
- 4GB RAM
- CPU only
- 1GB disk space

**Recommended (Real Models):**
- 16GB RAM
- 8GB GPU memory (RTX 3080 or better)
- 50GB disk space for model weights and job outputs

---

## License

MIT License - See original RiNALMo repository for model licensing details.

## Credits

Based on [RiNALMo](https://github.com/lbcb-sci/RiNALMo) - 650M parameter RNA Language Model by the Šikić Lab.

**Original Paper**: "RiNALMo: A General-Purpose RNA Language Model for Molecular Understanding"

---

## Support

For issues and questions:
1. **Environment Setup**: See troubleshooting section above
2. **MCP Integration**: Check Claude Code / Gemini CLI documentation
3. **Scientific Questions**: Refer to original RiNALMo paper and repository
4. **Tool Usage**: Use mock mode for testing and development

**Validation Status**: Mock/contract paths are covered by regression tests.
Real base-model inference is verified on Tesla T4 through automatic
standard-attention fallback. Official FlashAttention execution requires
Ampere-or-newer hardware, and scientific task validation still requires matching
fine-tuned checkpoints. Do not treat mock or untrained-head output as scientific
prediction.
