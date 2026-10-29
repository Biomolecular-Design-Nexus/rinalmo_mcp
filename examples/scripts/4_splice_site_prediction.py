#!/usr/bin/env python3
"""
RiNALMo Splice Site Prediction Example

This script demonstrates how to use RiNALMo for splice site prediction.
Splice sites are the boundaries between exons and introns in pre-mRNA,
and accurate prediction is crucial for understanding gene expression.

Usage:
    python 4_splice_site_prediction.py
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
from rinalmo.model.downstream import SpliceSitePredictionHead
from rinalmo.data.alphabet import Alphabet
from rinalmo.config import model_config

def main():
    print("=" * 60)
    print("RiNALMo Splice Site Prediction Example")
    print("=" * 60)

    # Set device
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Example sequences around splice sites
    # These follow typical splice site consensus sequences
    examples = [
        {
            "sequence": "AAGGUAAGUGCUUACUUCUACCUAACUUAAAGC",  # Donor site with GT
            "site_type": "donor",
            "is_splice_site": True,
            "description": "Canonical donor site (GT at positions 3-4)"
        },
        {
            "sequence": "UUUUUCACUUUUUUCAAAGGAAUGUUCUCUUGG",  # Acceptor site with AG
            "site_type": "acceptor",
            "is_splice_site": True,
            "description": "Canonical acceptor site (AG at positions 18-19)"
        },
        {
            "sequence": "AAGGUACUGCUUACUUCUACCUAACUUAAAGC",  # Non-canonical donor
            "site_type": "donor",
            "is_splice_site": False,
            "description": "Non-canonical sequence (no GT dinucleotide)"
        },
        {
            "sequence": "UUUUUCACUUUUUUCAAACGAAUGUUCUCUUGG",  # Non-canonical acceptor
            "site_type": "acceptor",
            "is_splice_site": False,
            "description": "Non-canonical sequence (no AG dinucleotide)"
        },
        {
            "sequence": "CAGGUAAGUGCUUACUUCUACCUAACUUAACC",  # Another donor site
            "site_type": "donor",
            "is_splice_site": True,
            "description": "Another canonical donor site"
        },
        {
            "sequence": "UUUUUCCUUUUUUUCAGAGGAAUGUUCUCUUGG",  # Another acceptor site
            "site_type": "acceptor",
            "is_splice_site": True,
            "description": "Another canonical acceptor site"
        }
    ]

    print(f"\nProcessing {len(examples)} splice site sequences:")
    for i, ex in enumerate(examples):
        status = "✓" if ex["is_splice_site"] else "✗"
        print(f"  {i+1}. {ex['site_type'].capitalize()}: {len(ex['sequence'])} nt {status}")
        print(f"      {ex['description']}")

    try:
        print("\nSetting up splice site prediction model...")

        # Load base RiNALMo model
        base_model, alphabet = get_rinalmo_model(model_name="giga-v1", device=device)
        base_model = base_model.to(device=device)
        base_model.eval()

        # Create splice site prediction head
        config = model_config("giga")
        embed_dim = config['model']['transformer'].embed_dim
        head_embed_dim = 128

        prediction_head = SpliceSitePredictionHead(
            c_in=embed_dim,
            embed_dim=head_embed_dim
        )
        prediction_head = prediction_head.to(device=device)
        prediction_head.eval()

        print(f"✓ Model setup complete")
        print(f"  Base embedding dim: {embed_dim}")
        print(f"  Prediction head dim: {head_embed_dim}")
        print(f"  Output: Binary classification (splice site or not)")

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

            # Use CLS token embeddings for classification
            cls_embeddings = embeddings[:, 0, :]  # Shape: [batch_size, embed_dim]

            print(f"Performing splice site prediction...")
            logits = prediction_head(cls_embeddings)
            probabilities = torch.sigmoid(logits).squeeze()

        # Process results
        results = []
        print(f"\nResults:")
        print(f"{'Sequence':<8} {'Type':<8} {'True':<6} {'Pred':<6} {'Prob':<8} {'Status'}")
        print("-" * 55)

        for i, example in enumerate(examples):
            prob = probabilities[i].item()
            predicted = prob > 0.5
            correct = predicted == example["is_splice_site"]

            result = {
                "sequence": example["sequence"],
                "site_type": example["site_type"],
                "true_label": example["is_splice_site"],
                "predicted_prob": prob,
                "predicted_label": predicted,
                "correct": correct,
                "description": example["description"]
            }
            results.append(result)

            # Display result
            true_str = "Yes" if example["is_splice_site"] else "No"
            pred_str = "Yes" if predicted else "No"
            status = "✓" if correct else "✗"

            print(f"{i+1:<8} {example['site_type']:<8} {true_str:<6} {pred_str:<6} {prob:<8.3f} {status}")

        # Analyze by site type
        print(f"\nAnalysis by site type:")
        site_types = set(ex["site_type"] for ex in examples)

        for site_type in site_types:
            type_results = [r for r in results if r["site_type"] == site_type]
            correct_count = sum(1 for r in type_results if r["correct"])
            total_count = len(type_results)
            accuracy = correct_count / total_count if total_count > 0 else 0

            avg_prob_true = np.mean([r["predicted_prob"] for r in type_results if r["true_label"]])
            avg_prob_false = np.mean([r["predicted_prob"] for r in type_results if not r["true_label"]])

            print(f"  {site_type.capitalize()} sites:")
            print(f"    Accuracy: {accuracy:.1%} ({correct_count}/{total_count})")
            if not np.isnan(avg_prob_true):
                print(f"    Avg prob for true sites: {avg_prob_true:.3f}")
            if not np.isnan(avg_prob_false):
                print(f"    Avg prob for false sites: {avg_prob_false:.3f}")

        # Look for splice site motifs
        print(f"\nSplice site motif analysis:")
        for i, example in enumerate(examples):
            seq = example["sequence"]
            site_type = example["site_type"]

            if site_type == "donor":
                # Look for GT dinucleotide (canonical donor)
                gt_positions = [j for j in range(len(seq)-1) if seq[j:j+2] == "GU"]  # RNA uses U instead of T
                motif_found = len(gt_positions) > 0
            else:  # acceptor
                # Look for AG dinucleotide (canonical acceptor)
                ag_positions = [j for j in range(len(seq)-1) if seq[j:j+2] == "AG"]
                motif_found = len(ag_positions) > 0

            prob = results[i]["predicted_prob"]
            print(f"  Seq {i+1}: Motif {'found' if motif_found else 'absent'}, Prob: {prob:.3f}")

        # Save results
        output_path = Path(__file__).parent.parent / "data" / "splice_site_results.npz"
        output_path.parent.mkdir(exist_ok=True)

        np.savez(
            output_path,
            sequences=[r["sequence"] for r in results],
            site_types=[r["site_type"] for r in results],
            true_labels=[r["true_label"] for r in results],
            predicted_probs=[r["predicted_prob"] for r in results],
            predicted_labels=[r["predicted_label"] for r in results],
            descriptions=[r["description"] for r in results]
        )
        print(f"\n✓ Results saved to: {output_path}")

        # Calculate overall metrics
        correct_predictions = sum(1 for r in results if r["correct"])
        overall_accuracy = correct_predictions / len(results)
        avg_confidence = np.mean([r["predicted_prob"] if r["true_label"] else 1-r["predicted_prob"] for r in results])

        print(f"\nOverall Summary:")
        print(f"  Total sequences: {len(results)}")
        print(f"  Correct predictions: {correct_predictions}/{len(results)}")
        print(f"  Overall accuracy: {overall_accuracy:.1%}")
        print(f"  Average confidence: {avg_confidence:.3f}")

        print("\n" + "=" * 60)
        print("✓ Splice site prediction example completed!")
        print("Note: This uses an untrained prediction head for demonstration.")
        print("For real applications, train the model on splice site datasets.")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Make sure the RiNALMo environment is properly set up.")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())