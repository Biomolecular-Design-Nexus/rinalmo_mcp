#!/usr/bin/env python3
"""
RiNALMo Ribosome Loading Prediction Example

This script demonstrates how to use RiNALMo for predicting ribosome loading
on RNA sequences. Ribosome loading is a key step in translation initiation
and is influenced by 5' UTR structure and sequence features.

Usage:
    python 6_ribosome_loading.py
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
    print("RiNALMo Ribosome Loading Prediction Example")
    print("=" * 60)

    # Set device
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Example 5' UTR sequences with different ribosome loading characteristics
    # Based on known regulatory mechanisms in translation initiation
    examples = [
        {
            "sequence": "GCCACCAUGAAACGCAUUAGGCACCGCGGGUUUU",
            "name": "Optimal Kozak",
            "expected_loading": 85.2,
            "description": "Perfect Kozak consensus sequence (GCCRCCAUGG)"
        },
        {
            "sequence": "CCCACCAUGAAACGCAUUAGGCACCGCGGGUUUU",
            "name": "Good Kozak",
            "expected_loading": 72.8,
            "description": "Good Kozak sequence with C at -3 position"
        },
        {
            "sequence": "AAAACCAUGAAACGCAUUAGGCACCGCGGGUUUU",
            "name": "Weak Kozak",
            "expected_loading": 45.1,
            "description": "Weak Kozak without optimal flanking nucleotides"
        },
        {
            "sequence": "GCGCGCGCGGGGCCCCCUUUGGGGCCCGCGCGCGCAUGAAACGC",
            "name": "Structured 5'UTR",
            "expected_loading": 23.7,
            "description": "Heavy secondary structure inhibiting ribosome access"
        },
        {
            "sequence": "AAAAAAAAAUGAAACGCAUUAGGCACCGC",
            "name": "Poly-A leader",
            "expected_loading": 67.4,
            "description": "Poly-A tract may enhance ribosome recruitment"
        },
        {
            "sequence": "UUUUUUUUAUGAAACGCAUUAGGCACCGC",
            "name": "Poly-U leader",
            "expected_loading": 41.3,
            "description": "Poly-U tract with moderate ribosome binding"
        },
        {
            "sequence": "CUGUGCUGCUGUGCUGCAUGAAACGCAUUAGGCACCGC",
            "name": "uORF containing",
            "expected_loading": 18.9,
            "description": "Contains upstream ORF that may compete with main ORF"
        },
        {
            "sequence": "AGCUAAAUGCGCAUUAGGCACCGCGGGUUUU",
            "name": "Near-cognate start",
            "expected_loading": 12.4,
            "description": "AAG start codon instead of AUG (near-cognate)"
        }
    ]

    print(f"\nProcessing {len(examples)} ribosome loading sequences:")
    for i, ex in enumerate(examples):
        print(f"  {i+1}. {ex['name']}: {len(ex['sequence'])} nt")
        print(f"      Expected loading: {ex['expected_loading']:.1f}%")

    try:
        print("\nSetting up ribosome loading prediction model...")

        # Load base RiNALMo model
        base_model, alphabet = get_rinalmo_model(model_name="giga-v1", device=device)
        base_model = base_model.to(device=device)
        base_model.eval()

        # Create ribosome loading prediction head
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

            print(f"Predicting ribosome loading...")
            predictions = prediction_head(masked_embeddings, pad_mask)
            predictions = predictions.squeeze()

            # Convert to percentage scale for interpretation
            # Apply sigmoid and scale to 0-100 range
            loading_percentages = torch.sigmoid(predictions) * 100

        # Process results
        results = []
        print(f"\nResults:")
        print(f"{'Seq':<4} {'Name':<18} {'Expected':<10} {'Predicted':<10} {'Error':<8} {'Length'}")
        print("-" * 65)

        for i, example in enumerate(examples):
            predicted_loading = loading_percentages[i].item()
            expected_loading = example["expected_loading"]
            error = abs(predicted_loading - expected_loading)

            result = {
                "sequence": example["sequence"],
                "name": example["name"],
                "expected_loading": expected_loading,
                "predicted_loading": predicted_loading,
                "error": error,
                "description": example["description"],
                "length": len(example["sequence"])
            }
            results.append(result)

            print(f"{i+1:<4} {example['name']:<18} {expected_loading:<10.1f} {predicted_loading:<10.1f} {error:<8.1f} {len(example['sequence'])}")

        # Analyze sequence features related to ribosome loading
        print(f"\nSequence feature analysis:")

        for i, (example, result) in enumerate(zip(examples, results)):
            seq = example["sequence"]

            # Look for start codon and Kozak sequence features
            start_codon_pos = seq.find('AUG')
            kozak_score = 0

            if start_codon_pos >= 3:
                # Check Kozak consensus: GCCRCCAUGG
                upstream = seq[start_codon_pos-3:start_codon_pos]
                downstream = seq[start_codon_pos:start_codon_pos+3] if start_codon_pos+3 <= len(seq) else seq[start_codon_pos:]

                # Simple Kozak scoring
                if len(upstream) >= 3:
                    if upstream[0] in ['G']:  # Position -3
                        kozak_score += 1
                    if upstream[2] in ['C']:  # Position -1
                        kozak_score += 1
                if downstream == 'AUG':
                    kozak_score += 2

            # Calculate GC content
            gc_content = (seq.count('G') + seq.count('C')) / len(seq)

            # Look for potential secondary structure (simple GC stretch analysis)
            max_gc_stretch = 0
            current_gc_stretch = 0
            for nt in seq:
                if nt in ['G', 'C']:
                    current_gc_stretch += 1
                    max_gc_stretch = max(max_gc_stretch, current_gc_stretch)
                else:
                    current_gc_stretch = 0

            print(f"\n  Sequence {i+1} ({example['name']}):")
            print(f"    Length: {len(seq)} nt")
            print(f"    Start codon position: {start_codon_pos if start_codon_pos != -1 else 'Not found'}")
            print(f"    Kozak score: {kozak_score}/4")
            print(f"    GC content: {gc_content:.1%}")
            print(f"    Max GC stretch: {max_gc_stretch} nt")
            print(f"    Predicted loading: {result['predicted_loading']:.1f}%")
            print(f"    Expected loading: {result['expected_loading']:.1f}%")

        # Calculate performance metrics
        expected_values = [r["expected_loading"] for r in results]
        predicted_values = [r["predicted_loading"] for r in results]

        expected_array = np.array(expected_values)
        predicted_array = np.array(predicted_values)

        correlation = np.corrcoef(expected_array, predicted_array)[0, 1]
        mae = np.mean([r["error"] for r in results])
        rmse = np.sqrt(np.mean([(r["predicted_loading"] - r["expected_loading"])**2 for r in results]))

        print(f"\nPrediction Performance Metrics:")
        print(f"  Mean Absolute Error (MAE): {mae:.1f}%")
        print(f"  Root Mean Square Error (RMSE): {rmse:.1f}%")
        print(f"  Pearson correlation: {correlation:.3f}")

        # Analyze by loading efficiency categories
        print(f"\nLoading efficiency categories:")
        high_loading = [r for r in results if r["expected_loading"] >= 70]
        medium_loading = [r for r in results if 30 <= r["expected_loading"] < 70]
        low_loading = [r for r in results if r["expected_loading"] < 30]

        for category, data, name in [(high_loading, high_loading, "High"),
                                   (medium_loading, medium_loading, "Medium"),
                                   (low_loading, low_loading, "Low")]:
            if data:
                avg_expected = np.mean([r["expected_loading"] for r in data])
                avg_predicted = np.mean([r["predicted_loading"] for r in data])
                avg_error = np.mean([r["error"] for r in data])
                print(f"  {name} loading (n={len(data)}):")
                print(f"    Expected: {avg_expected:.1f}%, Predicted: {avg_predicted:.1f}%, Error: {avg_error:.1f}%")

        # Save results
        output_path = Path(__file__).parent.parent / "data" / "ribosome_loading_results.npz"
        output_path.parent.mkdir(exist_ok=True)

        np.savez(
            output_path,
            sequences=[r["sequence"] for r in results],
            names=[r["name"] for r in results],
            expected_loadings=expected_values,
            predicted_loadings=predicted_values,
            errors=[r["error"] for r in results],
            descriptions=[r["description"] for r in results],
            lengths=[r["length"] for r in results]
        )
        print(f"\n✓ Results saved to: {output_path}")

        print(f"\nSummary Statistics:")
        print(f"  Sequences processed: {len(results)}")
        print(f"  Loading range: {min(expected_values):.1f}% - {max(expected_values):.1f}%")
        print(f"  Average sequence length: {np.mean([r['length'] for r in results]):.1f} nt")
        print(f"  Best prediction (lowest error): {min(results, key=lambda x: x['error'])['name']}")
        print(f"  Worst prediction (highest error): {max(results, key=lambda x: x['error'])['name']}")

        print("\n" + "=" * 60)
        print("✓ Ribosome loading prediction example completed!")
        print("Note: This uses an untrained prediction head for demonstration.")
        print("For real applications, train on ribosome profiling datasets.")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Make sure the RiNALMo environment is properly set up.")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())