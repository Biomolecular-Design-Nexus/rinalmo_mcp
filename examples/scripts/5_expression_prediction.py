#!/usr/bin/env python3
"""
RiNALMo Expression Level Prediction Example

This script demonstrates how to use RiNALMo for predicting gene expression levels
from RNA sequences, particularly 5' UTR regions that influence translation
efficiency and mRNA stability.

Usage:
    python 5_expression_prediction.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import sys

# Resolve imports from the project checkout and shared loader.
project_root = Path(__file__).resolve().parents[2]
repo_path = project_root / "repo" / "RiNALMo"
sys.path.insert(0, str(repo_path))
sys.path.insert(0, str(project_root / "scripts"))

from lib.model_utils import get_rinalmo_model
from rinalmo.model.downstream import RibosomeLoadingPredictionHead
from rinalmo.data.alphabet import Alphabet
from rinalmo.config import model_config

def main():
    print("=" * 60)
    print("RiNALMo Expression Level Prediction Example")
    print("=" * 60)

    # Set device
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Example 5' UTR sequences with expected expression characteristics
    # These represent different types of regulatory elements
    examples = [
        {
            "sequence": "AUGAAACGCAUUAGGCACCGCGGGUUUUACAUAUGCG",
            "name": "High expression UTR",
            "expected_level": 3.5,  # Log scale
            "description": "Kozak consensus with minimal secondary structure"
        },
        {
            "sequence": "AGCUGGGCGCGCGCGCGCUUUGGACCAAUGAAACGCAUUAG",
            "name": "Medium expression UTR",
            "expected_level": 2.1,
            "description": "Some secondary structure, moderate accessibility"
        },
        {
            "sequence": "GCGCGCGCGGGGGGCCCCCCCUUUGGGGCCCGCGCGCGCAUGAAACGC",
            "name": "Low expression UTR",
            "expected_level": 0.8,
            "description": "Strong secondary structure, poor accessibility"
        },
        {
            "sequence": "AAAAAAAAAUGAAACGCAUUAGGCACCGC",
            "name": "Poly-A leader",
            "expected_level": 2.9,
            "description": "Poly-A tract may enhance ribosome binding"
        },
        {
            "sequence": "CCCUCCGCGGUUUUACAUAUGCGCGUUUUUCGCAGCUC",
            "name": "Structured UTR",
            "expected_level": 1.5,
            "description": "Complex folding pattern"
        },
        {
            "sequence": "GGGCCCUGGGCCCUGGGCCCAUGAAACGCAUUAG",
            "name": "Repeat element UTR",
            "expected_level": 1.2,
            "description": "Repetitive elements may inhibit translation"
        }
    ]

    print(f"\nProcessing {len(examples)} 5' UTR sequences:")
    for i, ex in enumerate(examples):
        print(f"  {i+1}. {ex['name']}: {len(ex['sequence'])} nt")
        print(f"      Expected level: {ex['expected_level']:.1f} (log scale)")

    try:
        print("\nSetting up expression level prediction model...")

        # Load base RiNALMo model
        base_model, alphabet = get_rinalmo_model(model_name="giga-v1", device=device)
        base_model = base_model.to(device=device)
        base_model.eval()

        # Create expression prediction head (same as ribosome loading head)
        config = model_config("giga")
        embed_dim = config['model']['transformer'].embed_dim
        head_embed_dim = 32
        head_num_blocks = 6

        prediction_head = RibosomeLoadingPredictionHead(
            c_in=embed_dim,
            embed_dim=head_embed_dim,
            num_blocks=head_num_blocks
        )
        prediction_head = prediction_head.to(device=device)
        prediction_head.eval()

        print(f"✓ Model setup complete")
        print(f"  Base embedding dim: {embed_dim}")
        print(f"  Prediction head dim: {head_embed_dim}")
        print(f"  Prediction head blocks: {head_num_blocks}")

        # Get padding index for masking
        pad_idx = config['model']['embedding'].padding_idx

        # Process sequences
        sequences = [ex["sequence"] for ex in examples]

        print(f"\nTokenizing sequences...")
        tokens = torch.tensor(
            alphabet.batch_tokenize(sequences),
            dtype=torch.int64,
            device=device
        )
        print(f"✓ Tokenized shape: {tokens.shape}")

        with torch.no_grad():
            print(f"\nGenerating embeddings...")
            embeddings = base_model(tokens)["representation"]

            # Mask padding tokens
            pad_mask = tokens.eq(pad_idx)
            masked_embeddings = embeddings.clone()
            masked_embeddings[pad_mask, :] = 0.0

            print(f"Predicting expression levels...")
            predictions = prediction_head(masked_embeddings, pad_mask)
            predictions = predictions.squeeze()

        # Process results
        results = []
        print(f"\nResults:")
        print(f"{'Seq':<4} {'Name':<20} {'Expected':<10} {'Predicted':<10} {'Error':<8} {'Length'}")
        print("-" * 65)

        for i, example in enumerate(examples):
            predicted_level = predictions[i].item()
            expected_level = example["expected_level"]
            error = abs(predicted_level - expected_level)

            result = {
                "sequence": example["sequence"],
                "name": example["name"],
                "expected_level": expected_level,
                "predicted_level": predicted_level,
                "error": error,
                "description": example["description"],
                "length": len(example["sequence"])
            }
            results.append(result)

            print(f"{i+1:<4} {example['name']:<20} {expected_level:<10.2f} {predicted_level:<10.2f} {error:<8.2f} {len(example['sequence'])}")

        # Analyze sequence characteristics
        print(f"\nSequence characteristic analysis:")

        for i, (example, result) in enumerate(zip(examples, results)):
            seq = example["sequence"]

            # Calculate some sequence features
            gc_content = (seq.count('G') + seq.count('C')) / len(seq)
            start_codon_pos = seq.find('AUG')
            poly_a_count = max(len(s) for s in seq.split('A') if s == '') if 'AAA' in seq else 0

            print(f"\n  Sequence {i+1} ({example['name']}):")
            print(f"    Length: {len(seq)} nt")
            print(f"    GC content: {gc_content:.1%}")
            print(f"    Start codon (AUG) at: {start_codon_pos if start_codon_pos != -1 else 'Not found'}")
            print(f"    Predicted expression: {result['predicted_level']:.2f}")
            print(f"    Expected expression: {result['expected_level']:.2f}")
            print(f"    Description: {example['description']}")

        # Calculate correlation and metrics
        expected_values = [r["expected_level"] for r in results]
        predicted_values = [r["predicted_level"] for r in results]

        # Calculate Pearson correlation
        expected_array = np.array(expected_values)
        predicted_array = np.array(predicted_values)

        correlation = np.corrcoef(expected_array, predicted_array)[0, 1]
        mae = np.mean([r["error"] for r in results])
        rmse = np.sqrt(np.mean([(r["predicted_level"] - r["expected_level"])**2 for r in results]))

        print(f"\nPrediction Performance Metrics:")
        print(f"  Mean Absolute Error (MAE): {mae:.3f}")
        print(f"  Root Mean Square Error (RMSE): {rmse:.3f}")
        print(f"  Pearson correlation: {correlation:.3f}")

        # Save results
        output_path = Path(__file__).parent.parent / "data" / "expression_level_results.npz"
        output_path.parent.mkdir(exist_ok=True)

        np.savez(
            output_path,
            sequences=[r["sequence"] for r in results],
            names=[r["name"] for r in results],
            expected_levels=expected_values,
            predicted_levels=predicted_values,
            errors=[r["error"] for r in results],
            descriptions=[r["description"] for r in results],
            lengths=[r["length"] for r in results]
        )
        print(f"\n✓ Results saved to: {output_path}")

        # Show distribution analysis
        print(f"\nExpression level distribution:")
        print(f"  Expected - Min: {min(expected_values):.2f}, Max: {max(expected_values):.2f}, Mean: {np.mean(expected_values):.2f}")
        print(f"  Predicted - Min: {min(predicted_values):.2f}, Max: {max(predicted_values):.2f}, Mean: {np.mean(predicted_values):.2f}")

        print(f"\nSequence length distribution:")
        lengths = [r["length"] for r in results]
        print(f"  Min: {min(lengths)} nt, Max: {max(lengths)} nt, Mean: {np.mean(lengths):.1f} nt")

        print("\n" + "=" * 60)
        print("✓ Expression level prediction example completed!")
        print("Note: This uses an untrained prediction head for demonstration.")
        print("For real applications, train on expression datasets (e.g., from UTR libraries).")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Make sure the RiNALMo environment is properly set up.")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())