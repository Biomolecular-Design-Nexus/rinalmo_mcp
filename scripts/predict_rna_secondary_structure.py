#!/usr/bin/env python3
"""
Script: predict_rna_secondary_structure.py
Description: Predict RNA secondary structure using RiNALMo

Original Use Case: examples/scripts/2_secondary_structure.py
Dependencies Removed: Direct repo imports (using lazy loading)

Usage:
    python scripts/predict_rna_secondary_structure.py --input <input_file> --output <output_file>

Example:
    python scripts/predict_rna_secondary_structure.py --input examples/data/sequences.fasta --output results/structures.npz
"""

# ==============================================================================
# Minimal Imports (only essential packages)
# ==============================================================================
import argparse
import time
from pathlib import Path
from typing import Union, Optional, Dict, Any, List, Tuple
import json

# Essential scientific packages
import torch
import torch.nn as nn
import numpy as np

# Local shared library
from lib.alphabet import Alphabet
from lib.config_utils import build_config
from lib.io_utils import load_sequences_from_file, save_results
from lib.model_utils import (
    get_default_model_config,
    get_rinalmo_model,
    load_task_head,
    resolve_device,
)

# ==============================================================================
# Configuration (extracted from use case)
# ==============================================================================
DEFAULT_CONFIG = {
    "model_name": "giga-v1",
    "device": "auto",
    "batch_size": 4,
    "use_amp": True,
    "output_format": "npz",
    "thresholds": None,  # Use checkpoint threshold, then safe defaults
    "include_contact_maps": True
}

# ==============================================================================
# Utility Functions (inlined from repo)
# ==============================================================================
def simple_prob_mat_to_sec_struct(
    prob_mat: np.ndarray, sequence: str, threshold: float = 0.5
) -> List[Tuple[int, int]]:
    """
    Convert contact probability matrix to base pairs (simplified version).

    Args:
        prob_mat: Contact probability matrix [seq_len, seq_len]
        threshold: Probability threshold for base pairs

    Returns:
        List of base pair tuples (i, j)
    """
    sequence = sequence.upper().replace("U", "T")
    seq_len = min(prob_mat.shape[0], len(sequence))
    candidates: list[tuple[float, int, int]] = []
    canonical = {"AT", "TA", "GC", "CG", "GT", "TG"}
    for i in range(seq_len):
        for j in range(i + 5, seq_len):
            if f"{sequence[i]}{sequence[j]}" not in canonical:
                continue
            probability = float(prob_mat[i, j])
            if probability > threshold:
                candidates.append((probability, i, j))

    used: set[int] = set()
    pairs: List[Tuple[int, int]] = []
    for _, i, j in sorted(candidates, reverse=True):
        if i in used or j in used:
            continue
        used.update((i, j))
        pairs.append((i, j))
    return sorted(pairs)

# ==============================================================================
# Core Function (main logic extracted from use case)
# ==============================================================================
def run_predict_rna_secondary_structure(
    input_file: Union[str, Path] = None,
    sequences: Optional[List[str]] = None,
    output_file: Optional[Union[str, Path]] = None,
    config: Optional[Dict[str, Any]] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Predict RNA secondary structure using RiNALMo.

    Args:
        input_file: Path to input file with sequences
        sequences: List of RNA sequences (alternative to input_file)
        output_file: Path to save predictions (optional)
        config: Configuration dict (uses DEFAULT_CONFIG if not provided)
        **kwargs: Override specific config parameters

    Returns:
        Dict containing:
            - contact_matrices: Contact probability matrices
            - base_pairs: Predicted base pairs at different thresholds
            - sequences: Input sequences
            - metadata: Execution metadata
            - output_file: Path to output file (if saved)

    Example:
        >>> result = run_predict_rna_secondary_structure("input.fasta", "structures.npz")
        >>> print(len(result['contact_matrices']))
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

    print(f"Processing {len(sequences)} RNA sequences for secondary structure prediction...")
    for i, seq in enumerate(sequences[:3]):
        print(f"  {i+1}. {seq} ({len(seq)} nt)")
    if len(sequences) > 3:
        print(f"  ... and {len(sequences)-3} more")

    # Set device
    use_mock = config.get("use_mock", False)
    device = resolve_device(config, use_mock=use_mock)
    print(f"Using device: {device}")

    # Load model and prediction head
    print("Loading RiNALMo model...")
    model, alphabet = get_rinalmo_model(
        model_name=config["model_name"],
        device=device,
        use_mock=use_mock
    )
    print("✓ Base model loaded")

    print("Loading secondary structure prediction head...")
    sec_struct_head = load_task_head(
        "secondary_structure",
        "SecStructPredictionHead",
        model_config=get_default_model_config(),
        use_mock=use_mock,
        device=device,
        checkpoint_path=config.get("checkpoint_path"),
        base_model=model,
    )
    if config["thresholds"] is None:
        checkpoint_threshold = getattr(sec_struct_head, "checkpoint_threshold", None)
        config["thresholds"] = (
            [checkpoint_threshold]
            if checkpoint_threshold is not None
            else [0.3, 0.5, 0.7]
        )
    print("✓ Prediction head loaded")

    # Tokenize sequences
    print("Tokenizing sequences...")
    tokens = torch.tensor(
        alphabet.batch_tokenize(sequences),
        dtype=torch.int64,
        device=device
    )
    print(f"✓ Tokenized shape: {tokens.shape}")

    # Generate predictions
    print("Predicting secondary structures...")
    contact_matrices = []
    all_base_pairs = {threshold: [] for threshold in config["thresholds"]}

    # Process in batches
    batch_size = config["batch_size"]
    num_batches = (len(sequences) + batch_size - 1) // batch_size

    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, len(sequences))
        batch_tokens = tokens[start_idx:end_idx]
        batch_sequences = sequences[start_idx:end_idx]

        with torch.no_grad():
            if config["use_amp"]:
                with torch.cuda.amp.autocast():
                    # Get embeddings
                    outputs = model(batch_tokens)
                    embeddings = outputs["representation"][:, 1:-1, :]
                    contact_logits = sec_struct_head(embeddings)
            else:
                outputs = model(batch_tokens)
                embeddings = outputs["representation"][:, 1:-1, :]
                contact_logits = sec_struct_head(embeddings)

        # Convert to probabilities
        contact_probs = torch.sigmoid(contact_logits)  # [batch, seq_len, seq_len]

        # Process each sequence in batch
        for i, seq in enumerate(batch_sequences):
            seq_len = len(seq)
            # Extract relevant part of contact matrix (excluding CLS/EOS tokens)
            # Assuming token indices 1 to seq_len correspond to sequence
            contact_matrix = contact_probs[i, :seq_len, :seq_len].cpu().numpy()

            if config["include_contact_maps"]:
                contact_matrices.append(contact_matrix)

            # Predict base pairs at different thresholds
            for threshold in config["thresholds"]:
                pairs = simple_prob_mat_to_sec_struct(contact_matrix, seq, threshold)
                all_base_pairs[threshold].append(pairs)

        if num_batches > 1:
            print(f"  Batch {batch_idx+1}/{num_batches} completed")

    print(f"✓ Predictions completed for {len(sequences)} sequences")

    # Show statistics
    if config["include_contact_maps"]:
        avg_contacts = np.mean(
            [
                np.sum(mat > config["thresholds"][0])
                for mat in contact_matrices
            ]
        )
        print(f"Secondary Structure Statistics:")
        print(
            f"  Average contacts (p>{config['thresholds'][0]}): "
            f"{avg_contacts:.1f}"
        )
        print(f"  Contact matrix shape: {contact_matrices[0].shape}")

    # Prepare results
    result_data = {
        "sequences": sequences,
        "metadata": {
            "model_name": config["model_name"],
            "device": device,
            "num_sequences": len(sequences),
            "sequence_lengths": [len(sequence) for sequence in sequences],
            "use_mock": use_mock,
            "processing_time": time.monotonic() - started_at,
            "thresholds": config["thresholds"],
            "config": config
        }
    }

    if config["include_contact_maps"]:
        # Store as list since matrices have different sizes for different sequence lengths
        result_data["contact_matrices"] = contact_matrices

    # Add base pairs for each threshold
    for threshold in config["thresholds"]:
        key = f"base_pairs_threshold_{threshold}"
        result_data[key] = all_base_pairs[threshold]

    # Save output if requested
    output_path = None
    if output_file:
        output_path = save_results(
            result_data,
            output_file,
            format=config["output_format"]
        )
        print(f"✓ Structures saved to: {output_path}")

    result = {
        "contact_matrices": result_data.get("contact_matrices"),
        "base_pairs": all_base_pairs,
        "sequences": sequences,
        "sequence_lengths": [len(sequence) for sequence in sequences],
        "metadata": result_data["metadata"],
        "output_file": str(output_path) if output_path else None,
        "num_sequences": len(sequences),
        "total_base_pairs": sum(
            len(pairs) for threshold_pairs in all_base_pairs.values() for pairs in threshold_pairs
        ),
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
    parser.add_argument('--thresholds',
                       help='Comma-separated probability thresholds')
    parser.add_argument('--format', choices=['npz', 'json'],
                       help='Output format')
    parser.add_argument('--no-contact-maps', action='store_true',
                       help='Skip contact map generation (save memory)')
    parser.add_argument('--use-mock', action='store_true', default=None,
                       help='Use deterministic mock model')
    parser.add_argument('--checkpoint',
                       help='Explicit fine-tuned checkpoint path')

    args = parser.parse_args()

    # Validate input
    if not args.input and not args.sequences:
        parser.error("Either --input or --sequences must be provided")

    thresholds = (
        [float(t.strip()) for t in args.thresholds.split(",")]
        if args.thresholds
        else None
    )
    explicit = {
        "model_name": args.model_name,
        "device": args.device,
        "batch_size": args.batch_size,
        "output_format": args.format,
        "thresholds": thresholds,
        "include_contact_maps": False if args.no_contact_maps else None,
        "use_mock": args.use_mock,
        "checkpoint_path": args.checkpoint,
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
        result = run_predict_rna_secondary_structure(
            input_file=args.input,
            sequences=sequences,
            output_file=args.output,
            config=config,
        )

        print("\n" + "="*60)
        print("✅ RNA secondary structure prediction completed successfully!")
        print(f"   Processed: {len(result['sequences'])} sequences")
        if result['contact_matrices'] is not None:
            print(f"   Contact matrices count: {len(result['contact_matrices'])}")
        if result['output_file']:
            print(f"   Output: {result['output_file']}")
        print("="*60)

        return 0

    except Exception as e:
        print(f"\n❌ Error: {e}")
        return 1


if __name__ == '__main__':
    exit(main())
