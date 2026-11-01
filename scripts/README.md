# RiNALMo MCP Scripts

Clean, self-contained scripts extracted from use cases for MCP tool wrapping.

## Design Principles

1. **Minimal Dependencies**: Only essential packages imported (torch, numpy)
2. **Self-Contained**: Repo functions inlined or lazy-loaded where possible
3. **Configurable**: Parameters in config files, not hardcoded
4. **MCP-Ready**: Each script has a main function ready for MCP wrapping

## Scripts Overview

| Script | Description | Repo Dependent | Config |
|--------|-------------|----------------|--------|
| `extract_rna_embeddings.py` | Extract RNA sequence embeddings | Yes (model) | `configs/rna_embeddings_config.json` |
| `predict_rna_secondary_structure.py` | Predict RNA secondary structures | Yes (model+head) | `configs/secondary_structure_config.json` |
| `classify_rna_sequences.py` | Classify RNA sequences (multiple tasks) | Yes (model+heads) | `configs/rna_classification_config.json` |
| `analyze_rna_batch.py` | Comprehensive batch analysis | Yes (all models) | `configs/batch_analysis_config.json` |

## Shared Library

Common functions are in `scripts/lib/`:
- `alphabet.py`: RNA sequence tokenization (inlined from repo)
- `io_utils.py`: File loading/saving utilities
- `model_utils.py`: RiNALMo model loading with lazy imports

## Usage Examples

### 1. Extract RNA Embeddings
```bash
# Activate environment
./env/bin/python scripts/extract_rna_embeddings.py \
    --input examples/data/demo_sequences.fasta \
    --output results/embeddings.npz \
    --batch-size 8
```

### 2. Predict Secondary Structure
```bash
./env/bin/python scripts/predict_rna_secondary_structure.py \
    --input examples/data/demo_sequences.fasta \
    --output results/structures.npz \
    --thresholds 0.3,0.5,0.7
```

### 3. Classify RNA Sequences
```bash
# ncRNA classification
./env/bin/python scripts/classify_rna_sequences.py \
    --task ncrna \
    --input examples/data/ncrna_demo.csv \
    --output results/ncrna_predictions.npz

# Splice site prediction
./env/bin/python scripts/classify_rna_sequences.py \
    --task splice_site \
    --input examples/data/splice_sites_demo.csv \
    --output results/splice_predictions.npz
```

### 4. Batch Analysis
```bash
./env/bin/python scripts/analyze_rna_batch.py \
    --input examples/data \
    --output results/batch_analysis \
    --tasks embeddings,ncrna \
    --max-sequences 10
```

### With Custom Configuration
```bash
./env/bin/python scripts/extract_rna_embeddings.py \
    --input sequences.fasta \
    --output embeddings.npz \
    --config configs/rna_embeddings_config.json
```

## Script Details

### extract_rna_embeddings.py
**Function**: `run_extract_rna_embeddings(input_file, sequences=None, output_file=None, config=None, **kwargs)`

- **Input**: FASTA, CSV, TXT files with RNA sequences, or direct sequence list
- **Output**: NumPy array with embeddings [num_sequences, seq_len, embed_dim]
- **Features**: Batch processing, CLS token extraction, similarity analysis
- **Dependencies**: RiNALMo model (lazy loaded)

```python
# For MCP wrapping
from scripts.extract_rna_embeddings import run_extract_rna_embeddings

result = run_extract_rna_embeddings(input_file="input.fasta", output_file="output.npz")
embeddings = result['embeddings']  # Raw ndarray; MCP transport returns shape/stats.
```

### predict_rna_secondary_structure.py
**Function**: `run_predict_rna_secondary_structure(input_file, sequences=None, output_file=None, config=None, **kwargs)`

- **Input**: RNA sequences
- **Output**: Contact matrices and base pair predictions
- **Features**: Multiple probability thresholds, contact map visualization
- **Dependencies**: RiNALMo + SecStructPredictionHead

```python
# For MCP wrapping
from scripts.predict_rna_secondary_structure import run_predict_rna_secondary_structure

result = run_predict_rna_secondary_structure("input.fasta", config={"thresholds": [0.5]})
contact_matrices = result['contact_matrices']  # List of matrices
base_pairs = result['base_pairs']  # Dict by threshold
```

### classify_rna_sequences.py
**Function**: `run_classify_rna_sequences(task, input_file, sequences=None, labels=None, output_file=None, config=None, **kwargs)`

- **Tasks**: "ncrna", "splice_site", "expression", "ribosome_loading"
- **Input**: RNA sequences (with optional labels for evaluation)
- **Output**: Predictions and probabilities
- **Features**: Multiple classification tasks, performance metrics
- **Dependencies**: RiNALMo + task-specific heads

```python
# For MCP wrapping
from scripts.classify_rna_sequences import run_classify_rna_sequences

result = run_classify_rna_sequences("ncrna", "sequences.fasta")
predictions = result['predictions']  # List of class indices
probabilities = result['probabilities']  # Array [N, num_classes]
```

### analyze_rna_batch.py
**Function**: `run_analyze_rna_batch(input_dir, output_dir=None, config=None, **kwargs)`

- **Input**: Directory with multiple sequence files
- **Output**: Comprehensive analysis results
- **Features**: Multi-task processing, similarity analysis, diversity metrics
- **Dependencies**: All RiNALMo models and heads

## Dependencies

### Essential (Always Required)
- `torch`: Deep learning framework
- `numpy`: Numerical computing
- `pathlib`, `json`: Built-in Python modules

### Repo Dependencies (Lazy Loaded)
- `repo/RiNALMo/`: RiNALMo model and utilities
  - Used only when models are actually needed
  - Loaded via `sys.path` insertion

### Optional (for Enhanced Features)
- `pandas`: CSV handling in batch script
- `sklearn`: Performance metrics (classification scripts)

## Inlined Components

### From `repo/RiNALMo/rinalmo/data/`
- **Constants**: RNA tokens, special tokens (alphabet.py)
- **Alphabet class**: Sequence tokenization (simplified version)

### From `repo/RiNALMo/rinalmo/utils/`
- **Simple structure utilities**: Basic base-pair prediction (inlined)

### Configuration Loading
- **JSON config**: Centralized parameter management
- **CLI overrides**: Command-line argument precedence

## Error Handling

### Common Issues
1. **CUDA out of memory**: Reduce `batch_size` in config
2. **Model loading fails**: Check repo path and model cache
3. **Sequence format errors**: Validate FASTA/CSV format

### Debugging
```bash
# Enable verbose output
export RINALMO_DEBUG=1

# Check environment
./env/bin/python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

## Performance Optimization

### For Large Datasets
- Use smaller batch sizes (`batch_size: 4`)
- Enable memory efficiency in configs
- Process files separately instead of batch analysis

### For Speed
- Use GPU (`device: "cuda"`)
- Increase batch size (`batch_size: 16`)
- Cache models (`cache_model: true`)

## Testing

### Quick Test
```bash
# Test embeddings with small data
./env/bin/python scripts/extract_rna_embeddings.py \
    --sequences "ACUUUGGCCA,CCCGGU" \
    --output test_output.npz \
    --use-mock
```

### Validate Output
```bash
# Check generated files
./env/bin/python -c "
import numpy as np
data = np.load('results/embeddings.npz')
print('Keys:', list(data.keys()))
print('Embeddings shape:', data['embeddings'].shape)
"
```

## MCP Integration

Each script exports a main function suitable for MCP tool wrapping:

```python
# Example MCP tool wrapper
@mcp.tool()
def extract_rna_embeddings(
    input_file: str,
    output_file: str = None,
    batch_size: int = 8,
    device: str = "auto"
) -> dict:
    """Extract RNA sequence embeddings using RiNALMo."""
    from scripts.extract_rna_embeddings import run_extract_rna_embeddings

    return run_extract_rna_embeddings(
        input_file=input_file,
        output_file=output_file,
        batch_size=batch_size,
        device=device
    )
```

## Development Notes

### Adding New Scripts
1. Follow the template structure (imports, config, main function, CLI)
2. Use lazy loading for repo dependencies
3. Add comprehensive error handling
4. Include configuration file
5. Test with example data

### Repo Updates
If the RiNALMo repo is updated:
1. Check for API changes in model loading
2. Update downstream head initialization if needed
3. Verify tokenization compatibility
4. Test all scripts with new repo version

## Troubleshooting

### Attention Backend
The shared loader uses FlashAttention automatically on Ampere-or-newer GPUs and
falls back to upstream standard attention on CPU and pre-Ampere GPUs. A missing
`flash_attn` package is handled lazily for the standard path; calling a
FlashAttention kernel without the package still raises an explicit error.

### Fine-Tuned Checkpoints
Use `--checkpoint PATH` for an explicit checkpoint or the task-specific
environment variables documented in the main README. Splice-site inference also
requires `--splice-site-type donor` or `--splice-site-type acceptor` when using
the two official site-specific weights.

For ncRNA, use `--class-map PATH` or `RINALMO_CLASS_MAP_FILE` to add Rfam family
names alongside numeric class indices.

### Python Path Issues
```python
# If import errors occur, verify repo path
import sys
from pathlib import Path
repo_path = Path.cwd() / "repo" / "RiNALMo"
print(f"Repo exists: {repo_path.exists()}")
sys.path.insert(0, str(repo_path))
```

### Memory Issues
- Monitor GPU memory: `nvidia-smi`
- Reduce batch size in configs
- Use CPU if GPU memory insufficient
