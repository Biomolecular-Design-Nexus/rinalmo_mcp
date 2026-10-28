#!/usr/bin/env python3
"""
Script: extract_rna_embeddings.py
Description: Extract RNA sequence embeddings using RiNALMo

Original Use Case: examples/scripts/1_basic_embeddings.py
Dependencies Removed: Direct repo imports (using lazy loading)

Usage:
    python scripts/extract_rna_embeddings.py --input <input_file> --output <output_file>

Example:
    python scripts/extract_rna_embeddings.py --input examples/data/sequences.fasta --output results/embeddings.npz
"""

# ==============================================================================
# Minimal Imports (only essential packages)
# ==============================================================================
import argparse
import time
from pathlib import Path
from typing import Union, Optional, Dict, Any, List
import json

# Essential scientific packages
import torch
import numpy as np

# Local shared library
from lib.alphabet import Alphabet
from lib.config_utils import build_config
from lib.io_utils import load_sequences_from_file, save_results
from lib.model_utils import get_rinalmo_model, resolve_device

# ==============================================================================
# Configuration (extracted from use case)
# ==============================================================================
DEFAULT_CONFIG = {
    "model_name": "giga-v1",
    "device": "auto",  # "auto", "cuda", or "cpu"
    "batch_size": 8,
    "use_amp": True,  # Automatic mixed precision
    "output_format": "npz"  # "npz" or "json"
}

# ==============================================================================
# Core Function (main logic extracted from use case)
# ==============================================================================
def run_extract_rna_embeddings(
    input_file: Union[str, Path] = None,
    sequences: Optional[List[str]] = None,
    output_file: Optional[Union[str, Path]] = None,
    config: Optional[Dict[str, Any]] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Extract RNA sequence embeddings using RiNALMo.

    Args:
        input_file: Path to input file with sequences (FASTA, CSV, or TXT)
        sequences: List of RNA sequences (alternative to input_file)
        output_file: Path to save embeddings (optional)
        config: Configuration dict (uses DEFAULT_CONFIG if not provided)
        **kwargs: Override specific config parameters

    Returns:
        Dict containing:
            - embeddings: Main computation result (numpy array)
            - sequences: Input sequences
            - metadata: Execution metadata
            - output_file: Path to output file (if saved)

    Example:
        >>> result = run_extract_rna_embeddings("input.fasta", "embeddings.npz")
        >>> print(result['embeddings'].shape)
    """
    started_at = time.monotonic()
    config = {**DEFAULT_CONFIG, **(config or {}), **kwargs}

    # Load sequences
    if input_file:
        input_file = Path(input_file)
        if not input_file.exists():
            raise FileNotFoundError(f"Input file not found: {input_file}")
        sequences = load_sequences_from_file(input_file)
    elif sequences is None:
        raise ValueError("Either input_file or sequences must be provided")

    if not sequences:
        raise ValueError("No sequences found in input")

    print(f"Processing {len(sequences)} RNA sequences...")
    for i, seq in enumerate(sequences[:3]):  # Show first 3
        print(f"  {i+1}. {seq} ({len(seq)} nt)")
    if len(sequences) > 3:
        print(f"  ... and {len(sequences)-3} more")

    # Set device
    use_mock = config.get("use_mock", False)
    device = resolve_device(config, use_mock=use_mock)
    print(f"Using device: {device}")

    # Load model
    print("Loading RiNALMo model...")
    model, alphabet = get_rinalmo_model(
        model_name=config["model_name"],
        device=device,
        use_mock=use_mock
    )
    print("✓ Model loaded successfully")

    # Tokenize sequences
    print("Tokenizing sequences...")
    tokens = torch.tensor(
        alphabet.batch_tokenize(sequences),
        dtype=torch.int64,
        device=device
    )
    print(f"✓ Tokenized shape: {tokens.shape}")

    # Generate embeddings
    print("Generating embeddings...")
    embeddings_list = []

    # Process in batches if needed
    batch_size = config["batch_size"]
    num_batches = (len(sequences) + batch_size - 1) // batch_size

    for i in range(num_batches):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, len(sequences))
        batch_tokens = tokens[start_idx:end_idx]

        with torch.no_grad():
            if config["use_amp"]:
                with torch.cuda.amp.autocast():
                    outputs = model(batch_tokens)
            else:
                outputs = model(batch_tokens)

        batch_embeddings = outputs["representation"]
        embeddings_list.append(batch_embeddings.cpu())

        if num_batches > 1:
            print(f"  Batch {i+1}/{num_batches} completed")

    # Concatenate all embeddings
    embeddings = torch.cat(embeddings_list, dim=0)
    embeddings_np = embeddings.numpy()

    print(f"✓ Embeddings shape: {embeddings_np.shape}")
    print(f"✓ Embedding dimension: {embeddings_np.shape[-1]}")

    # Show some statistics
    print(f"Embedding Statistics:")
    print(f"  Min value: {embeddings_np.min():.4f}")
    print(f"  Max value: {embeddings_np.max():.4f}")
    print(f"  Mean value: {embeddings_np.mean():.4f}")
    print(f"  Std value: {embeddings_np.std():.4f}")

    # Prepare results
    result_data = {
        "embeddings": embeddings_np,
        "sequences": sequences,
        "sequence_lengths": [len(sequence) for sequence in sequences],
        "token_lengths": [len(sequence) + 2 for sequence in sequences],
        "tokens": tokens.cpu().numpy(),
        "metadata": {
            "model_name": config["model_name"],
            "device": device,
            "num_sequences": len(sequences),
            "embedding_dim": embeddings_np.shape[-1],
            "use_mock": use_mock,
            "processing_time": time.monotonic() - started_at,
            "config": config
        }
    }

    # Save output if requested
    output_path = None
    if output_file:
        output_path = save_results(
            result_data,
            output_file,
            format=config["output_format"]
        )
        print(f"✓ Embeddings saved to: {output_path}")

    result = {
        "embeddings": embeddings_np,
        "sequences": sequences,
        "sequence_lengths": result_data["sequence_lengths"],
        "token_lengths": result_data["token_lengths"],
        "metadata": result_data["metadata"],
        "output_file": str(output_path) if output_path else None,
        "num_sequences": len(sequences),
        "processing_time": result_data["metadata"]["processing_time"],
    }
    return result


# ==============================================================================
# CLI Interface
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--input', '-i', help='Input file path (FASTA, CSV, TXT)')
    parser.add_argument('--output', '-o', help='Output file path')
    parser.add_argument('--config', '-c', help='Config file (JSON)')
    parser.add_argument('--sequences', help='Comma-separated RNA sequences')
    parser.add_argument('--model-name', help='RiNALMo model name')
    parser.add_argument('--device', help='Device (auto, cuda, cpu)')
    parser.add_argument('--batch-size', type=int, help='Batch size')
    parser.add_argument('--format', choices=['npz', 'json'],
                       help='Output format')
    parser.add_argument('--use-mock', action='store_true', default=None,
                       help='Use deterministic mock model')

    args = parser.parse_args()

    # Validate input
    if not args.input and not args.sequences:
        parser.error("Either --input or --sequences must be provided")

    explicit = {
        "model_name": args.model_name,
        "device": args.device,
        "batch_size": args.batch_size,
        "output_format": args.format,
        "use_mock": args.use_mock,
    }
    config = build_config(
        args.config, defaults=DEFAULT_CONFIG, explicit=explicit
    )

    # Parse sequences if provided
    sequences = None
    if args.sequences:
        sequences = [seq.strip() for seq in args.sequences.split(',')]

    try:
        # Run
        result = run_extract_rna_embeddings(
            input_file=args.input,
            sequences=sequences,
            output_file=args.output,
            config=config,
        )

        print("\n" + "="*60)
        print("✅ RNA embeddings extraction completed successfully!")
        print(f"   Processed: {len(result['sequences'])} sequences")
        print(f"   Shape: {result['embeddings'].shape}")
        if result['output_file']:
            print(f"   Output: {result['output_file']}")
        print("="*60)

        return 0

    except Exception as e:
        print(f"\n❌ Error: {e}")
        return 1


if __name__ == '__main__':
    exit(main())
