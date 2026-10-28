# Step 6: MCP Tools Documentation (Historical, Superseded)

> Superseded: this document predates the audit fixes and is not current
> acceptance or production-readiness evidence. See `reports/README.md`.

## Server Information
- **Server Name**: RNA-FM
- **Version**: 1.0.0
- **Created Date**: 2024-12-24
- **Server Path**: `src/server.py`
- **Framework**: FastMCP 2.14.1
- **Language**: Python 3.11+

## Architecture Overview

The RNA-FM MCP server provides a comprehensive API for RNA sequence analysis using the RiNALMo (Ribonucleic Acid Language Model) framework. It offers both synchronous (fast) and asynchronous (submit) APIs to handle different workload sizes and processing requirements.

```
RNA-FM MCP Server Architecture
├── src/
│   ├── server.py              # Main MCP server with tool definitions
│   ├── jobs/
│   │   ├── manager.py         # Job queue management for async operations
│   │   └── __init__.py
│   └── tools/
│       └── __init__.py
├── scripts/                   # Original RNA analysis scripts
│   ├── extract_rna_embeddings.py
│   ├── predict_rna_secondary_structure.py
│   ├── classify_rna_sequences.py
│   ├── analyze_rna_batch.py
│   └── lib/                   # Shared libraries
└── jobs/                      # Job persistence and outputs
    └── {job_id}/
        ├── metadata.json      # Job status and metadata
        ├── job.log           # Execution logs
        └── outputs/          # Generated results
```

---

## Job Management Tools

These tools manage asynchronous job execution for long-running RNA analysis tasks.

| Tool | Description | Parameters | Returns |
|------|-------------|------------|---------|
| `get_job_status` | Check job progress and status | `job_id: str` | Status dict with timestamps |
| `get_job_result` | Get completed job results | `job_id: str` | Results dict with output files |
| `get_job_log` | View job execution logs | `job_id: str, tail: int = 50` | Log lines dict |
| `cancel_job` | Cancel running job | `job_id: str` | Success/error message |
| `list_jobs` | List all jobs | `status: str = None` | Jobs list dict |

### Job Lifecycle

```
1. Submit Job      → Returns job_id
   ↓
2. Check Status    → "pending" → "running" → "completed"/"failed"
   ↓
3. Get Results     → Output files and metadata
   ↓
4. Get Logs        → Execution logs for debugging
```

---

## Synchronous Tools (Fast Operations < 10 min)

These tools return results immediately and are suitable for small datasets or quick analysis tasks.

### Tool Details

#### `extract_rna_embeddings`
- **Description**: Extract 1280-dimensional RNA sequence embeddings using RiNALMo
- **Source Script**: `scripts/extract_rna_embeddings.py`
- **Estimated Runtime**: ~3 minutes for 25 sequences
- **Max Recommended**: < 1000 sequences

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| `input_file` | str | Yes | - | Path to FASTA file with RNA sequences |
| `output_file` | str | No | None | Optional output directory to save embeddings |
| `batch_size` | int | No | 8 | Processing batch size |
| `use_mock` | bool | No | False | Use mock embeddings (testing) |
| `config_file` | str | No | None | Optional config file path |

**Returns:**
```json
{
  "status": "success",
  "embeddings_shape": [25, 75, 1280],
  "num_sequences": 25,
  "output_dir": "results/embeddings",
  "processing_time": "2.5 minutes",
  "metadata": {...}
}
```

**Example:**
```
Use extract_rna_embeddings with input_file "examples/data/demo_sequences.fasta"
```

---

#### `predict_secondary_structure`
- **Description**: Predict RNA secondary structures using RiNALMo + SecStructPredictionHead
- **Source Script**: `scripts/predict_rna_secondary_structure.py`
- **Estimated Runtime**: ~3 minutes for 25 sequences
- **Max Recommended**: < 100 sequences

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| `input_file` | str | Yes | - | Path to FASTA file with RNA sequences |
| `output_file` | str | No | None | Optional output directory |
| `threshold` | float | No | 0.5 | Base-pair probability threshold |
| `use_mock` | bool | No | False | Use mock predictions (testing) |
| `formats` | List[str] | No | None | Output formats: ["npy", "txt", "ct"] |
| `config_file` | str | No | None | Optional config file path |

**Returns:**
```json
{
  "status": "success",
  "num_sequences": 25,
  "total_base_pairs": 150,
  "contact_matrices": "Variable sizes per sequence",
  "base_pairs": "Thresholded predictions",
  "processing_time": "3.1 minutes"
}
```

**Example:**
```
Use predict_secondary_structure with input_file "examples/data/rna_sequences.fasta" and threshold 0.7
```

---

#### `classify_rna_sequences`
- **Description**: Multi-task RNA sequence classification with 4 different prediction heads
- **Source Script**: `scripts/classify_rna_sequences.py`
- **Estimated Runtime**: ~3 minutes for small datasets
- **Max Recommended**: < 100 sequences

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| `task` | str | Yes | - | Task: "ncrna", "splice_site", "expression", "ribosome_loading" |
| `input_file` | str | Yes | - | Path to FASTA file with RNA sequences |
| `output_file` | str | No | None | Optional output directory |
| `num_clusters` | int | No | 3 | K-means clusters for analysis |
| `use_mock` | bool | No | False | Use mock predictions (testing) |
| `pca_components` | int | No | 50 | PCA components for dimensionality reduction |
| `config_file` | str | No | None | Optional config file path |

**Available Tasks:**
| Task | Description | Output Type | Classes |
|------|-------------|-------------|---------|
| `ncrna` | Non-coding RNA classification | Classification | 5 classes |
| `splice_site` | Splice site prediction | Binary classification | 2 classes |
| `expression` | Gene expression prediction | Regression | Continuous |
| `ribosome_loading` | Ribosome loading efficiency | Regression | Continuous |

**Returns:**
```json
{
  "status": "success",
  "predictions": [0, 1, 2, 1, 0],
  "probabilities": [[0.1, 0.8, 0.05, 0.03, 0.02], ...],
  "num_sequences": 5,
  "task": "ncrna",
  "processing_time": "2.8 minutes"
}
```

**Example:**
```
Use classify_rna_sequences with task "ncrna" and input_file "examples/data/ncrna_demo.csv"
```

---

## Submit Tools (Long Operations > 10 min)

These tools return a job_id for tracking and are suitable for large datasets or comprehensive analysis.

### Tool Details

#### `submit_rna_embeddings`
- **Description**: Submit RNA embedding extraction for background processing
- **Use Case**: Large datasets (> 1000 sequences)
- **Estimated Runtime**: 10+ minutes

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| `input_file` | str | Yes | - | Path to FASTA file with RNA sequences |
| `output_dir` | str | No | None | Directory to save outputs |
| `use_mock` | bool | No | False | Use mock embeddings (testing) |
| `config_file` | str | No | None | Optional config file path |
| `job_name` | str | No | auto | Custom job name for tracking |

**Returns:**
```json
{
  "status": "submitted",
  "job_id": "abc12345",
  "message": "Job submitted. Use get_job_status('abc12345') to check progress."
}
```

---

#### `submit_secondary_structure`
- **Description**: Submit secondary structure prediction for background processing
- **Use Case**: Large datasets, high-precision predictions
- **Estimated Runtime**: 15+ minutes for large datasets

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| `input_file` | str | Yes | - | Path to FASTA file |
| `output_dir` | str | No | None | Directory to save outputs |
| `threshold` | float | No | 0.5 | Base-pair probability threshold |
| `use_mock` | bool | No | False | Use mock predictions |
| `formats` | List[str] | No | None | Output formats |
| `config_file` | str | No | None | Config file path |
| `job_name` | str | No | auto | Job name |

---

#### `submit_rna_classification`
- **Description**: Submit RNA classification for background processing
- **Use Case**: Large classification datasets
- **Estimated Runtime**: 10+ minutes

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| `task` | str | Yes | - | Classification task |
| `input_file` | str | Yes | - | Path to FASTA file |
| `output_dir` | str | No | None | Directory to save outputs |
| `use_mock` | bool | No | False | Use mock predictions |
| `config_file` | str | No | None | Config file path |
| `job_name` | str | No | auto | Job name |

---

#### `submit_batch_rna_analysis`
- **Description**: Submit comprehensive batch analysis for multiple files
- **Use Case**: Multiple files, complete analysis pipeline
- **Estimated Runtime**: 20+ minutes for multiple files

**Parameters:**
| Name | Type | Required | Default | Description |
|------|------|----------|---------|-------------|
| `input_files` | List[str] | Yes | - | List of FASTA files to analyze |
| `analysis_type` | str | No | "all" | "embeddings", "structure", "classification", or "all" |
| `output_dir` | str | No | None | Directory to save all outputs |
| `use_mock` | bool | No | True | Use mock models (recommended for testing) |
| `job_name` | str | No | auto | Batch job name |

**Returns:**
```json
{
  "status": "submitted",
  "job_id": "batch789",
  "message": "Batch job submitted for 3 files."
}
```

---

## Workflow Examples

### Quick Analysis (Synchronous)

**Single File Embedding Extraction:**
```
1. Use extract_rna_embeddings with input_file "data/sequences.fasta"
   → Returns: {"status": "success", "embeddings_shape": [50, 120, 1280], ...}
```

**Structure Prediction:**
```
1. Use predict_secondary_structure with:
   - input_file "data/rna_structures.fasta"
   - threshold 0.6
   → Returns: {"status": "success", "num_sequences": 10, "total_base_pairs": 85}
```

**Classification:**
```
1. Use classify_rna_sequences with:
   - task "ncrna"
   - input_file "data/ncrna_samples.csv"
   → Returns: {"status": "success", "predictions": [0,1,2,1,0], ...}
```

### Long-Running Analysis (Asynchronous)

**Large Dataset Processing:**
```
1. Submit: Use submit_rna_embeddings with input_file "large_dataset.fasta"
   → Returns: {"job_id": "emb_abc123", "status": "submitted"}

2. Check: Use get_job_status with job_id "emb_abc123"
   → Returns: {"status": "running", "started_at": "2024-12-24T10:30:00"}

3. Monitor: Continue checking status until "completed"

4. Results: Use get_job_result with job_id "emb_abc123"
   → Returns: {"status": "success", "output_files": {...}, "metadata": {...}}

5. Logs: Use get_job_log with job_id "emb_abc123"
   → Returns: {"log_lines": ["Processing batch 1/50...", ...]}
```

**Batch Processing:**
```
1. Submit: Use submit_batch_rna_analysis with:
   - input_files ["file1.fasta", "file2.fasta", "file3.fasta"]
   - analysis_type "all"
   → Returns: {"job_id": "batch_xyz789", "status": "submitted"}

2. Monitor: Use get_job_status with job_id "batch_xyz789"
   → Track progress through logs

3. Results: Each file gets processed with all analysis types:
   - Embeddings extraction
   - Secondary structure prediction
   - Classification (all tasks)
   - Comprehensive analysis report
```

---

## Error Handling

### Common Error Responses

**File Not Found:**
```json
{
  "status": "error",
  "error": "File not found: /path/to/missing_file.fasta"
}
```

**Invalid Task:**
```json
{
  "status": "error",
  "error": "Invalid task 'invalid_task'. Available: ncrna, splice_site, expression, ribosome_loading"
}
```

**Job Not Found:**
```json
{
  "status": "error",
  "error": "Job abc123 not found"
}
```

**Job Not Completed:**
```json
{
  "status": "error",
  "error": "Job not completed. Current status: running"
}
```

### Job Error States

**Failed Job Status:**
```json
{
  "job_id": "abc123",
  "status": "failed",
  "error": "Process exited with code 1",
  "started_at": "2024-12-24T10:30:00",
  "completed_at": "2024-12-24T10:35:00"
}
```

**Cancelled Job:**
```json
{
  "job_id": "abc123",
  "status": "cancelled",
  "completed_at": "2024-12-24T10:32:00"
}
```

---

## Installation and Setup

### Prerequisites
- Python 3.11+
- Conda/Mamba environment
- CUDA GPU (recommended)
- FastMCP 2.14.1+

### Dependencies Installation
```bash
# Activate RNA-FM environment
conda activate ./env  # or: mamba activate ./env

# Install MCP dependencies (should already be installed)
pip install fastmcp loguru
```

### Running the Server

**Development Mode:**
```bash
fastmcp dev src/server.py
```

**Production Mode:**
```bash
python src/server.py
```

**With Claude Desktop:**
Add to `~/.config/claude-desktop/claude_desktop_config.json`:
```json
{
  "mcpServers": {
    "RNA-FM": {
      "command": "conda",
      "args": ["run", "-p", "./env", "python", "src/server.py"],
      "cwd": "/path/to/rinalmo_mcp"
    }
  }
}
```

**With fastmcp CLI:**
```bash
fastmcp install claude-code src/server.py
```

---

## Performance Characteristics

### Synchronous Tools Performance

| Tool | Small Dataset | Processing Time | Memory Usage | Max Recommended |
|------|---------------|----------------|--------------|-----------------|
| `extract_rna_embeddings` | 25 sequences | ~3 minutes | 2GB GPU | < 1000 sequences |
| `predict_secondary_structure` | 25 sequences | ~3 minutes | 1.5GB GPU | < 100 sequences |
| `classify_rna_sequences` | 8 sequences | ~3 minutes | 1GB GPU | < 100 sequences |

### Asynchronous Tools Performance

| Tool | Large Dataset | Estimated Time | Use Cases |
|------|---------------|----------------|-----------|
| `submit_rna_embeddings` | 1000+ sequences | 10-60+ minutes | Large-scale embedding extraction |
| `submit_secondary_structure` | 500+ sequences | 15-90+ minutes | Comprehensive structure prediction |
| `submit_rna_classification` | 1000+ sequences | 10-45+ minutes | Batch classification |
| `submit_batch_rna_analysis` | Multiple files | 20-120+ minutes | Complete analysis pipeline |

### Resource Requirements

**Minimum:**
- 8GB RAM
- 4GB GPU memory
- 10GB disk space

**Recommended:**
- 16GB RAM
- 8GB GPU memory (RTX 3080 or better)
- 50GB disk space for job outputs

---

## Troubleshooting

### Common Issues

**1. Server Won't Start**
```bash
# Check dependencies
./env/bin/pip list | grep fastmcp

# Check Python version
./env/bin/python --version

# Check conda environment
conda info --envs
```

**2. Job Fails Immediately**
```bash
# Check job logs
Use get_job_log with job_id "failed_job_id"

# Common causes:
# - Missing input file
# - Insufficient GPU memory
# - Corrupted sequences in input
```

**3. Long Processing Times**
```bash
# Check GPU usage
nvidia-smi

# Reduce batch size in config files
# Enable mock mode for testing
```

**4. Out of Memory Errors**
```bash
# Reduce batch_size parameter
# Use submit APIs for large datasets
# Monitor GPU memory with nvidia-smi
```

### Job Debugging

**Check Job Status:**
```
Use get_job_status with job_id "your_job_id"
```

**View Complete Logs:**
```
Use get_job_log with job_id "your_job_id" and tail 0
```

**Cancel Stuck Job:**
```
Use cancel_job with job_id "stuck_job_id"
```

---

## API Summary

### Tool Count by Category

| Category | Count | Tools |
|----------|--------|--------|
| **Job Management** | 5 | get_job_status, get_job_result, get_job_log, cancel_job, list_jobs |
| **Sync Tools** | 3 | extract_rna_embeddings, predict_secondary_structure, classify_rna_sequences |
| **Submit Tools** | 4 | submit_rna_embeddings, submit_secondary_structure, submit_rna_classification, submit_batch_rna_analysis |
| **Total** | **12** | **Complete RNA analysis suite** |

### Supported File Formats

**Input:**
- `.fasta`, `.fa`, `.fas`: FASTA format sequences
- `.csv`: CSV files with sequence columns
- `.txt`: Plain text (one sequence per line)

**Output:**
- `.npz`: NumPy arrays (embeddings, contact matrices)
- `.json`: Metadata and results
- `.txt`: Human-readable predictions
- `.ct`: Connect format (secondary structures)

---

## Future Enhancements

### Planned Features
1. **Real-time Progress Updates**: WebSocket support for job progress
2. **Model Caching**: Persistent model loading across requests
3. **Custom Model Support**: Load user-provided fine-tuned models
4. **Batch Optimization**: Improved memory management for large batches
5. **Results Visualization**: Built-in plotting for structure predictions
6. **API Rate Limiting**: Request throttling for multi-user deployments

### Performance Improvements
1. **GPU Memory Optimization**: Dynamic batch sizing
2. **Parallel Processing**: Multi-GPU support
3. **Caching System**: Intelligent result caching
4. **Stream Processing**: Process sequences as they arrive

---

## Conclusion

The historical RNA-FM MCP server documented 12 tools covering synchronous and
asynchronous operations. This document does not establish current production or
scientific readiness.

**Key Achievements:**
- ✅ **Complete API Coverage**: All 4 original scripts wrapped as MCP tools
- ✅ **Dual API Design**: Both sync (fast) and async (scalable) interfaces
- ✅ **Robust Job Management**: Full job lifecycle with persistence
- ✅ **Error Handling**: Comprehensive error responses and recovery
- Historical claim, superseded: this document is not production evidence.
- ✅ **Documentation**: Complete usage examples and troubleshooting

The historical document describes a standard MCP interface. It does not prove
current integration readiness or scientific validity.
