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
from pathlib import Path
from typing import Union, Optional, Dict, Any, List, Tuple
import json

# Essential scientific packages
import torch
import torch.nn as nn
import numpy as np

# Local shared library
from lib.alphabet import Alphabet
from lib.io_utils import load_sequences_from_file, save_results, load_json
from lib.model_utils import get_rinalmo_model, lazy_load_downstream_head, load_secondary_structure_utils
from lib.serialization_utils import prepare_result_for_mcp

# ==============================================================================
# Configuration (extracted from use case)
# ==============================================================================
DEFAULT_CONFIG = {
    "model_name": "giga-v1",
    "device": "auto",
    "batch_size": 4,
    "use_amp": True,
    "output_format": "npz",
    "thresholds": [0.3, 0.5, 0.7],  # Base-pair probability thresholds
    "include_contact_maps": True
}

# ==============================================================================
# Utility Functions (inlined from repo)
# ==============================================================================
def simple_prob_mat_to_sec_struct(prob_mat: np.ndarray, threshold: float = 0.5) -> List[Tuple[int, int]]:
    """
    Convert contact probability matrix to base pairs (simplified version).

    Args:
        prob_mat: Contact probability matrix [seq_len, seq_len]
        threshold: Probability threshold for base pairs

    Returns:
        List of base pair tuples (i, j)
    """
    pairs = []
    seq_len = prob_mat.shape[0]

    # Only consider upper triangle (i < j)
    for i in range(seq_len):
        for j in range(i + 1, seq_len):
            if prob_mat[i, j] > threshold:
                pairs.append((i, j))

    return pairs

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
    # Setup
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
    device = config["device"]
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load model and prediction head
    print("Loading RiNALMo model...")
    use_mock = config.get("use_mock", False)
    model, alphabet = get_rinalmo_model(
        model_name=config["model_name"],
        device=device,
        use_mock=use_mock
    )
    print("✓ Base model loaded")

    print("Loading secondary structure prediction head...")
    sec_struct_head = lazy_load_downstream_head('SecStructPredictionHead', use_mock=use_mock)
    sec_struct_head = sec_struct_head.to(device)
    sec_struct_head.eval()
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
                    embeddings = outputs["representation"]

                    # Predict contacts
                    contact_logits = sec_struct_head(embeddings)
            else:
                outputs = model(batch_tokens)
                embeddings = outputs["representation"]
                contact_logits = sec_struct_head(embeddings)

        # Convert to probabilities
        contact_probs = torch.sigmoid(contact_logits)  # [batch, seq_len, seq_len]

        # Process each sequence in batch
        for i, seq in enumerate(batch_sequences):
            seq_len = len(seq)
            # Extract relevant part of contact matrix (excluding CLS/EOS tokens)
            # Assuming token indices 1 to seq_len correspond to sequence
            contact_matrix = contact_probs[i, 1:seq_len+1, 1:seq_len+1].cpu().numpy()

            if config["include_contact_maps"]:
                contact_matrices.append(contact_matrix)

            # Predict base pairs at different thresholds
            for threshold in config["thresholds"]:
                pairs = simple_prob_mat_to_sec_struct(contact_matrix, threshold)
                all_base_pairs[threshold].append(pairs)

        if num_batches > 1:
            print(f"  Batch {batch_idx+1}/{num_batches} completed")

    print(f"✓ Predictions completed for {len(sequences)} sequences")

    # Show statistics
    if config["include_contact_maps"]:
        avg_contacts = np.mean([np.sum(mat > 0.5) for mat in contact_matrices])
        print(f"Secondary Structure Statistics:")
        print(f"  Average contacts (p>0.5): {avg_contacts:.1f}")
        print(f"  Contact matrix shape: {contact_matrices[0].shape}")

    # Prepare results
    result_data = {
        "sequences": sequences,
        "metadata": {
            "model_name": config["model_name"],
            "device": device,
            "num_sequences": len(sequences),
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
        "metadata": result_data["metadata"],
        "output_file": str(output_path) if output_path else None,
        "num_sequences": len(sequences),
        "total_base_pairs": len(all_base_pairs),
        "processing_time": result_data["metadata"].get("processing_time", 0)
    }

    # Convert to JSON-safe format for MCP
    return prepare_result_for_mcp(result)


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
    parser.add_argument('--model-name', default='giga-v1', help='RiNALMo model name')
    parser.add_argument('--device', help='Device (auto, cuda, cpu)')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size')
    parser.add_argument('--thresholds', default='0.3,0.5,0.7',
                       help='Comma-separated probability thresholds')
    parser.add_argument('--format', default='npz', choices=['npz', 'json'],
                       help='Output format')
    parser.add_argument('--no-contact-maps', action='store_true',
                       help='Skip contact map generation (save memory)')

    args = parser.parse_args()

    # Validate input
    if not args.input and not args.sequences:
        parser.error("Either --input or --sequences must be provided")

    # Load config if provided
    config = None
    if args.config:
        config = load_json(args.config)

    # Override config with CLI args
    cli_config = {}
    if args.model_name != 'giga-v1':
        cli_config['model_name'] = args.model_name
    if args.device:
        cli_config['device'] = args.device
    if args.batch_size != 4:
        cli_config['batch_size'] = args.batch_size
    if args.format != 'npz':
        cli_config['output_format'] = args.format
    if args.thresholds != '0.3,0.5,0.7':
        cli_config['thresholds'] = [float(t.strip()) for t in args.thresholds.split(',')]
    if args.no_contact_maps:
        cli_config['include_contact_maps'] = False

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
            **cli_config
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