# RiNALMo MCP Script Configurations

This directory contains configuration files for the RiNALMo MCP scripts.

## Configuration Files

| Config File | Script | Description |
|-------------|--------|-------------|
| `default_config.json` | All scripts | Base configuration with common settings |
| `rna_embeddings_config.json` | `extract_rna_embeddings.py` | RNA embeddings extraction settings |
| `secondary_structure_config.json` | `predict_rna_secondary_structure.py` | Secondary structure prediction settings |
| `rna_classification_config.json` | `classify_rna_sequences.py` | RNA classification task settings |
| `batch_analysis_config.json` | `analyze_rna_batch.py` | Batch processing settings |

## Usage

Configuration priority is: built-in defaults < JSON file < environment
variables < explicit CLI or MCP arguments. Supported environment variables are
`RINALMO_DEVICE`, `RINALMO_BATCH_SIZE`, `RINALMO_OUTPUT_FORMAT`,
`RINALMO_USE_AMP`, `RINALMO_USE_MOCK` and `RINALMO_MODEL_CACHE_DIR`.

### Using Default Configuration
Scripts will use built-in defaults if no config file is specified:
```bash
./env/bin/python scripts/extract_rna_embeddings.py --input sequences.fasta --output embeddings.npz
```

### Using Custom Configuration
```bash
./env/bin/python scripts/extract_rna_embeddings.py --input sequences.fasta --output embeddings.npz --config configs/rna_embeddings_config.json
```

### Overriding Config Parameters
You can override specific config parameters via CLI arguments:
```bash
./env/bin/python scripts/extract_rna_embeddings.py --input sequences.fasta --output embeddings.npz --config configs/rna_embeddings_config.json --batch-size 16 --device cuda
```

## Configuration Structure

### Common Parameters

#### Model Settings
```json
{
  "model": {
    "name": "giga-v1",        // RiNALMo model name
    "device": "auto",         // "auto", "cuda", "cpu"
    "cache_model": true       // Cache loaded model
  }
}
```

#### Processing Settings
```json
{
  "processing": {
    "batch_size": 8,          // Batch size for processing
    "use_amp": true,          // Automatic Mixed Precision
    "max_sequence_length": 1024
  }
}
```

#### Output Settings
```json
{
  "output": {
    "format": "npz",          // "npz" or "json"
    "save_metadata": true,    // Include metadata
    "include_sequences": true // Include original sequences
  }
}
```

### Task-Specific Parameters

#### RNA Embeddings (`rna_embeddings_config.json`)
```json
{
  "processing": {
    "include_cls_token": true,      // Include CLS token embeddings
    "include_token_embeddings": true // Include per-token embeddings
  },
  "analysis": {
    "calculate_similarity": false,   // Compute pairwise similarity
    "similarity_metric": "cosine"    // Similarity metric
  }
}
```

#### Secondary Structure (`secondary_structure_config.json`)
```json
{
  "prediction": {
    "thresholds": [0.3, 0.5, 0.7],  // Probability thresholds
    "include_contact_maps": true,    // Save contact matrices
    "contact_map_format": "full"     // Contact map format
  }
}
```

#### Classification (`rna_classification_config.json`)
```json
{
  "tasks": {
    "ncrna": {
      "enabled": true,
      "num_classes": 88
    },
    "splice_site": {
      "enabled": true,
      "num_classes": 2
    }
  }
}
```

Set `RINALMO_CLASS_MAP_FILE` to a JSON mapping with a `class_to_index` object to
add Rfam family names to ncRNA predictions.

#### Batch Analysis (`batch_analysis_config.json`)
```json
{
  "tasks": {
    "embeddings": true,
    "secondary_structure": true,
    "ncrna": true,
    "splice_site": false
  },
  "analysis": {
    "similarity_analysis": true,
    "diversity_analysis": true
  }
}
```

## Creating Custom Configurations

1. Start with `default_config.json` as a base
2. Copy and modify for your specific use case
3. Override only the parameters you need to change
4. Test with a small dataset first

### Example Custom Config
```json
{
  "_description": "Custom config for large-scale analysis",
  "model": {
    "name": "giga-v1",
    "device": "cuda"
  },
  "processing": {
    "batch_size": 16,
    "use_amp": true
  },
  "output": {
    "format": "json",
    "save_metadata": true
  }
}
```

## Environment Variables

Some settings can also be controlled via environment variables:

```bash
export RINALMO_DEVICE=cuda          # Override device setting
export RINALMO_BATCH_SIZE=16        # Override batch size
export RINALMO_MODEL_CACHE_DIR=/data1024/macromnex/cache/rinalmo_mcp
```

## Performance Tuning

### For Large Datasets
```json
{
  "processing": {
    "batch_size": 4,
    "use_amp": true,
    "memory_efficient": true
  },
  "performance": {
    "memory_limit_mb": 8192
  }
}
```

### For Speed Optimization
```json
{
  "processing": {
    "batch_size": 16,
    "use_amp": true
  },
  "model": {
    "cache_model": true
  },
  "output": {
    "save_metadata": false
  }
}
```

## Troubleshooting

### Common Issues

1. **Out of Memory**: Reduce `batch_size` or enable `memory_efficient`
2. **Slow Processing**: Increase `batch_size` or use GPU (`device: "cuda"`)
3. **Model Loading Issues**: Check `model.name` and ensure model is downloaded
4. **Config Parse Errors**: Validate JSON syntax with online validator

### Debug Mode
Add to any config to enable verbose output:
```json
{
  "debug": {
    "verbose": true,
    "log_level": "INFO",
    "save_intermediate": true
  }
}
```
