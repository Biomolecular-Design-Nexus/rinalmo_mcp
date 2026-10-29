# RiNALMo Usage Examples

This directory contains practical examples demonstrating the various capabilities of RiNALMo (650M parameter RNA Language Model) for RNA sequence analysis and prediction tasks.

## Quick Start

1. **Setup Environment**:
   ```bash
   # Use the isolated interpreter directly
   /data1024/macromnex/runtime/rinalmo_mcp/venv/bin/python --version
   # Example scripts resolve the upstream checkout at repo/RiNALMo
   # and automatically use standard attention on CPU or pre-Ampere GPUs.
   ```

2. **Run Examples**:
   ```bash
   cd examples/scripts
   /data1024/macromnex/runtime/rinalmo_mcp/venv/bin/python 1_basic_embeddings.py
   ```

## Available Examples

### 1. Basic RNA Sequence Embeddings (`1_basic_embeddings.py`)
**Core functionality for generating RNA sequence representations**

- **Purpose**: Extract embeddings from RNA sequences using the pretrained RiNALMo model
- **Input**: RNA sequences (ACGU format)
- **Output**: Dense vector representations (embedding dimension: 1280)
- **Use Cases**: Feature extraction for downstream analysis, sequence similarity, clustering

**Example sequences**:
- `"ACUUUGGCCA"` (10 nucleotides)
- `"CCCGGU"` (6 nucleotides)
- `"AUGCGCUACUUGGACCAAG"` (19 nucleotides with start codon)
- `"GGGAAACCCUUUGGACCA"` (18 nucleotides)

### 2. Secondary Structure Prediction (`2_secondary_structure.py`)
**RNA secondary structure and base-pairing prediction**

- **Purpose**: Predict RNA secondary structure from sequence
- **Input**: RNA sequences
- **Output**: Contact probability matrix, base-pair predictions
- **Metrics**: Precision, recall, F1-score for base-pair prediction

**Example structures**:
- Simple stem-loop: `GGGAAACCCUUU`
- Palindromic hairpin: `GGCCAAUUGGCC`
- Complex mRNA-like: `AUGCGCUACUUGGACCAAG`

### 3. Non-coding RNA Classification (`3_ncrna_classification.py`)
**Classification of RNA sequences into functional categories**

- **Purpose**: Classify ncRNA sequences by functional family
- **Input**: RNA sequences
- **Output**: Predicted RNA family (tRNA, rRNA, miRNA, snRNA, etc.)
- **Classes**: 5 major ncRNA families

**Example classifications**:
- tRNA (Transfer RNA)
- 5S rRNA (Ribosomal RNA)
- miRNA (MicroRNA)
- U1 snRNA (Small nuclear RNA)
- RNaseP RNA (RNase P component)

### 4. Splice Site Prediction (`4_splice_site_prediction.py`)
**Prediction of splice sites in pre-mRNA sequences**

- **Purpose**: Identify donor and acceptor splice sites
- **Input**: RNA sequences around potential splice sites
- **Output**: Binary classification (splice site or not)
- **Features**: Canonical GT/AG motif detection

**Example sites**:
- Canonical donor sites (GT dinucleotide)
- Canonical acceptor sites (AG dinucleotide)
- Non-canonical sequences for comparison

### 5. Expression Level Prediction (`5_expression_prediction.py`)
**Prediction of gene expression levels from 5' UTR sequences**

- **Purpose**: Predict mRNA expression levels from regulatory sequences
- **Input**: 5' UTR sequences
- **Output**: Expression level (log scale)
- **Applications**: Gene regulation analysis, UTR design

**Example UTRs**:
- High expression: Kozak consensus with minimal structure
- Medium expression: Moderate secondary structure
- Low expression: Heavy secondary structure

### 6. Ribosome Loading Prediction (`6_ribosome_loading.py`)
**Prediction of ribosome binding and loading efficiency**

- **Purpose**: Predict ribosome loading efficiency on mRNA
- **Input**: 5' UTR sequences with start codon regions
- **Output**: Loading percentage (0-100%)
- **Features**: Kozak sequence analysis, secondary structure impact

**Example sequences**:
- Optimal Kozak consensus
- Structured 5' UTRs
- uORF-containing sequences
- Near-cognate start codons

## File Structure

```
examples/
├── README.md                          # This file
├── scripts/                           # Python example scripts
│   ├── 1_basic_embeddings.py         # Core embedding extraction
│   ├── 2_secondary_structure.py      # Structure prediction
│   ├── 3_ncrna_classification.py     # ncRNA family classification
│   ├── 4_splice_site_prediction.py   # Splice site detection
│   ├── 5_expression_prediction.py    # Expression level prediction
│   └── 6_ribosome_loading.py         # Ribosome binding prediction
├── data/                              # Output data and demo files
│   ├── demo_sequences.fasta           # Sample RNA sequences
│   ├── basic_embeddings.npz           # Generated embeddings
│   ├── secondary_structure_results.npz
│   ├── ncrna_classification_results.npz
│   ├── splice_site_results.npz
│   ├── expression_level_results.npz
│   └── ribosome_loading_results.npz
└── repo/                              # RiNALMo repository (symlink)
    └── RiNALMo/                       # Main codebase
```

## Model Information

### RiNALMo Architecture
- **Model Size**: 650M parameters
- **Architecture**: Transformer-based language model
- **Training Data**: Large-scale RNA sequence datasets
- **Input Format**: Tokenized RNA sequences (A, C, G, U)
- **Special Tokens**: `<cls>`, `<eos>`, `<pad>`, `<mask>`, `<unk>`

### Embedding Dimensions
- **Base embeddings**: 1280-dimensional vectors
- **Sequence encoding**: Includes CLS and EOS tokens
- **Context length**: Variable (up to model maximum)

### Available Models
- **giga-v1**: Main pretrained model (650M parameters)

## Technical Requirements

### Dependencies
- Python 3.11.5+
- PyTorch 2.1.0+ with CUDA 11.8 support
- PyTorch Lightning for training frameworks
- NumPy, pandas for data processing
- Additional dependencies in `environment.yml`

### Hardware Requirements
- **GPU**: CUDA-compatible GPU recommended (8GB+ VRAM)
- **CPU**: Multi-core processor for CPU inference
- **Memory**: 16GB+ RAM recommended
- **Storage**: ~5GB for model weights and data

## Data Formats

### Input Formats
- **FASTA files**: Standard RNA sequence format
- **CSV files**: Structured data with sequence and label columns
- **Direct strings**: RNA sequences as Python strings

### RNA Sequence Format
- **Alphabet**: A, C, G, U (T converted to U automatically)
- **IUPAC codes**: Supported (R, Y, K, M, S, W, B, D, H, V, N)
- **Case insensitive**: Both uppercase and lowercase accepted
- **Length limits**: Depends on task and model capacity

### Output Formats
- **NumPy arrays**: Embeddings and predictions
- **CSV files**: Structured results with metadata
- **JSON files**: Configuration and metadata

## Usage Patterns

### Basic Workflow
1. **Load Model**: Get pretrained RiNALMo model and alphabet
2. **Tokenize**: Convert RNA sequences to tokens
3. **Generate Embeddings**: Extract representations
4. **Apply Task Head**: Use specialized prediction heads
5. **Post-process**: Convert outputs to interpretable results

### Example Code Pattern
```python
import torch
from rinalmo.pretrained import get_pretrained_model

# Load model
model, alphabet = get_pretrained_model("giga-v1")
model.eval()

# Process sequences
sequences = ["ACUUUGGCCA", "CCCGGU"]
tokens = torch.tensor(alphabet.batch_tokenize(sequences))

# Generate embeddings
with torch.no_grad():
    outputs = model(tokens)
    embeddings = outputs["representation"]
```

## Performance Considerations

### Memory Usage
- **Base model**: ~2.5GB GPU memory
- **Batch processing**: Memory scales with batch size and sequence length
- **Large sequences**: Consider sequence chunking for very long RNAs

### Speed Optimization
- **GPU acceleration**: Use CUDA for faster inference
- **Batch processing**: Process multiple sequences together
- **Mixed precision**: Use autocast for memory efficiency

### Accuracy Notes
- **Pretrained embeddings**: High quality for general RNA analysis
- **Task-specific heads**: Require training for optimal performance
- **Sequence length**: Performance may vary with very short/long sequences

## Troubleshooting

### Common Issues
1. **CUDA out of memory**: Reduce batch size or sequence length
2. **Module not found**: Ensure RiNALMo repo is in Python path
3. **Model download fails**: Check internet connection and disk space
4. **Slow inference**: Verify GPU availability and CUDA setup

### Environment Issues
```bash
# Check the isolated environment
./env/bin/python --version

# Verify PyTorch CUDA
../env/bin/python -c "import torch; print(torch.cuda.is_available())"

# Test model loading
../env/bin/python -c "from rinalmo.pretrained import get_pretrained_model; print('OK')"
```

## Citation

If you use RiNALMo in your research, please cite:

```bibtex
@article{rinalmo2024,
    title={RiNALMo: General-Purpose RNA Language Models Can Generalize Well on Structure Prediction Tasks},
    author={...},
    journal={...},
    year={2024}
}
```

## Additional Resources

- **Repository**: [RiNALMo GitHub](https://github.com/lbcb-sci/RiNALMo)
- **Documentation**: Detailed API documentation in the main repository
- **Issues**: Report bugs and feature requests on GitHub
- **Datasets**: Links to training and evaluation datasets in `rinalmo/resources/`

## License

See the main RiNALMo repository for licensing information.
