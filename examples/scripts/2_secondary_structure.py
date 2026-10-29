#!/usr/bin/env python3
"""
RiNALMo Secondary Structure Prediction Example

This script demonstrates how to use RiNALMo for RNA secondary structure prediction.
It shows the complete workflow from model setup to structure prediction and
evaluation metrics.

Usage:
    python 2_secondary_structure.py
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import sys

# Resolve imports from the project checkout and shared loader.
project_root = Path(__file__).resolve().parents[2]
repo_path = project_root / "repo" / "RiNALMo"
sys.path.insert(0, str(repo_path))
sys.path.insert(0, str(project_root / "scripts"))

from lib.model_utils import get_rinalmo_model
from rinalmo.model.downstream import SecStructPredictionHead
from rinalmo.utils.sec_struct import prob_mat_to_sec_struct, ss_precision, ss_recall, ss_f1
from rinalmo.data.alphabet import Alphabet
from rinalmo.config import model_config

def main():
    print("=" * 60)
    print("RiNALMo Secondary Structure Prediction Example")
    print("=" * 60)

    # Set device
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Example RNA sequences with known secondary structures
    # These are simplified examples - real use cases would have more complex structures
    examples = [
        {
            "sequence": "GGGAAACCCUUU",  # Simple stem-loop: GGG...CCC with loop UUU
            "name": "Simple stem-loop",
            "expected_pairs": [(0, 9), (1, 8), (2, 7)]  # G-C pairs
        },
        {
            "sequence": "GGCCAAUUGGCC",  # Palindromic sequence
            "name": "Palindromic hairpin",
            "expected_pairs": [(0, 11), (1, 10), (2, 9), (3, 8)]
        },
        {
            "sequence": "AUGCGCUACUUGGACCAAG",  # Longer sequence with start codon
            "name": "mRNA-like sequence",
            "expected_pairs": []  # More complex, let model predict
        }
    ]

    print(f"\nProcessing {len(examples)} RNA sequences:")
    for i, ex in enumerate(examples):
        print(f"  {i+1}. {ex['name']}: {ex['sequence']} ({len(ex['sequence'])} nt)")

    try:
        print("\nSetting up secondary structure prediction model...")

        # Load base RiNALMo model
        base_model, alphabet = get_rinalmo_model(model_name="giga-v1", device=device)
        base_model = base_model.to(device=device)
        base_model.eval()

        # Create secondary structure prediction head
        config = model_config("giga")
        embed_dim = config['model']['transformer'].embed_dim
        pred_head = SecStructPredictionHead(embed_dim, num_blocks=2)
        pred_head = pred_head.to(device=device)
        pred_head.eval()

        print(f"✓ Model setup complete (embedding dim: {embed_dim})")

        # Process each sequence
        results = []
        for i, example in enumerate(examples):
            seq = example["sequence"]
            seq_name = example["name"]

            print(f"\n--- Processing: {seq_name} ---")

            # Tokenize sequence
            tokens = torch.tensor(
                alphabet.batch_tokenize([seq]),
                dtype=torch.int64,
                device=device
            )

            with torch.no_grad():
                # Get embeddings from base model
                embeddings = base_model(tokens)["representation"]

                # Predict secondary structure (contact probability matrix)
                # Note: Remove CLS and EOS tokens for structure prediction
                seq_embeddings = embeddings[0, 1:-1, :]  # Shape: [seq_len, embed_dim]
                logits = pred_head(seq_embeddings.unsqueeze(0))  # Add batch dimension
                probs = torch.sigmoid(logits[0])  # Remove batch dimension

            seq_len = len(seq)
            print(f"  Sequence length: {seq_len}")
            print(f"  Contact matrix shape: {probs.shape}")

            # Convert probability matrix to secondary structure
            # Using multiple thresholds to show different sensitivities
            thresholds = [0.3, 0.5, 0.7]

            for threshold in thresholds:
                structure = prob_mat_to_sec_struct(
                    probs=probs.cpu().numpy(),
                    seq=seq,
                    threshold=threshold
                )

                # Count predicted base pairs
                pairs = []
                for j in range(seq_len):
                    for k in range(j + 1, seq_len):
                        if structure[j, k] > 0:
                            pairs.append((j, k))

                print(f"  Threshold {threshold}: {len(pairs)} base pairs predicted")
                if pairs:
                    print(f"    Pairs: {pairs[:5]}{'...' if len(pairs) > 5 else ''}")

            # Save results
            results.append({
                "sequence": seq,
                "name": seq_name,
                "contact_probs": probs.cpu().numpy(),
                "length": seq_len
            })

        # Save all results
        output_path = Path(__file__).parent.parent / "data" / "secondary_structure_results.npz"
        output_path.parent.mkdir(exist_ok=True)

        # Prepare data for saving
        sequences = [r["sequence"] for r in results]
        names = [r["name"] for r in results]

        np.savez(
            output_path,
            sequences=sequences,
            names=names,
            **{f"contact_probs_{i}": r["contact_probs"] for i, r in enumerate(results)}
        )
        print(f"\n✓ Results saved to: {output_path}")

        # Summary statistics
        print(f"\nSummary:")
        print(f"  Processed sequences: {len(results)}")
        total_nucleotides = sum(len(r["sequence"]) for r in results)
        print(f"  Total nucleotides analyzed: {total_nucleotides}")
        avg_length = total_nucleotides / len(results)
        print(f"  Average sequence length: {avg_length:.1f} nt")

        print("\n" + "=" * 60)
        print("✓ Secondary structure prediction example completed!")
        print("Note: This uses an untrained prediction head for demonstration.")
        print("For real applications, train the model on secondary structure data.")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Make sure the RiNALMo environment is properly set up.")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())