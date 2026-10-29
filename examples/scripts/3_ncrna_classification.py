#!/usr/bin/env python3
"""
RiNALMo ncRNA Classification Example

This script demonstrates how to use RiNALMo for non-coding RNA (ncRNA) classification.
It shows how to classify RNA sequences into different functional categories like
tRNA, rRNA, miRNA, etc.

Usage:
    python 3_ncrna_classification.py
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
from rinalmo.model.downstream import ncRNAClassificationHead
from rinalmo.data.alphabet import Alphabet
from rinalmo.config import model_config

def main():
    print("=" * 60)
    print("RiNALMo ncRNA Classification Example")
    print("=" * 60)

    # Set device
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Example ncRNA sequences from different functional classes
    # In real applications, these would come from databases like Rfam
    examples = [
        {
            "sequence": "GGGGGAUUAGCUCAGUUGGGAGAGCGCCAGACUGAAGAUCUGGAGGUCCUGUGUUCGAUCCACAGAAUUCGCA",
            "name": "tRNA-like (Ala)",
            "family": "tRNA",
            "class_id": 0,
            "description": "Transfer RNA for Alanine"
        },
        {
            "sequence": "UGGCGCCCGAACAGGGACUUAAAUCCCUGCCGAUGACCUGCUGAAGCUCGCAAAGAUUUGCCCUGGC",
            "name": "5S rRNA-like",
            "family": "5S_rRNA",
            "class_id": 1,
            "description": "5S ribosomal RNA"
        },
        {
            "sequence": "UAGCUUAUCAGACUGAUGUGAGGUUAGUGUGUACGGCGCUGGUGA",
            "name": "miRNA-like",
            "family": "microRNA",
            "class_id": 2,
            "description": "MicroRNA precursor"
        },
        {
            "sequence": "AUCCUCUGUCCCCAUGGUGACCACGCGAUGGCCCCGCGAACCUGGGCGCGGUACAACC",
            "name": "snRNA-like",
            "family": "U1_snRNA",
            "class_id": 3,
            "description": "U1 small nuclear RNA"
        },
        {
            "sequence": "GGUGGUCGCGGAGGUAGGGUGUGGGUUCCGGUGGUGGUCCCG",
            "name": "RNaseP-like",
            "family": "RNaseP_RNA",
            "class_id": 4,
            "description": "RNase P RNA component"
        }
    ]

    # Define class names for interpretation
    class_names = {
        0: "tRNA",
        1: "5S_rRNA",
        2: "microRNA",
        3: "U1_snRNA",
        4: "RNaseP_RNA"
    }

    print(f"\nProcessing {len(examples)} ncRNA sequences:")
    for i, ex in enumerate(examples):
        print(f"  {i+1}. {ex['name']}: {len(ex['sequence'])} nt ({ex['family']})")

    try:
        print("\nSetting up ncRNA classification model...")

        # Load base RiNALMo model
        base_model, alphabet = get_rinalmo_model(model_name="giga-v1", device=device)
        base_model = base_model.to(device=device)
        base_model.eval()

        # Create ncRNA classification head
        config = model_config("giga")
        embed_dim = config['model']['transformer'].embed_dim
        n_classes = len(class_names)
        head_embed_dim = 256

        classification_head = ncRNAClassificationHead(
            c_in=embed_dim,
            embed_dim=head_embed_dim,
            n_classes=n_classes
        )
        classification_head = classification_head.to(device=device)
        classification_head.eval()

        print(f"✓ Model setup complete")
        print(f"  Base embedding dim: {embed_dim}")
        print(f"  Classification head dim: {head_embed_dim}")
        print(f"  Number of classes: {n_classes}")

        # Process each sequence
        results = []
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

            print(f"Performing classification...")
            logits = classification_head(cls_embeddings)
            probabilities = torch.softmax(logits, dim=-1)

        # Process results
        for i, example in enumerate(examples):
            probs = probabilities[i].cpu().numpy()
            predicted_class = np.argmax(probs)
            confidence = probs[predicted_class]

            result = {
                "sequence": example["sequence"],
                "name": example["name"],
                "true_family": example["family"],
                "true_class_id": example["class_id"],
                "predicted_class_id": predicted_class,
                "predicted_family": class_names[predicted_class],
                "confidence": confidence,
                "probabilities": probs
            }
            results.append(result)

            print(f"\n--- {example['name']} ---")
            print(f"  Sequence length: {len(example['sequence'])} nt")
            print(f"  True family: {example['family']}")
            print(f"  Predicted family: {class_names[predicted_class]}")
            print(f"  Confidence: {confidence:.3f}")
            print(f"  Correct: {'✓' if predicted_class == example['class_id'] else '✗'}")

            # Show top 3 predictions
            top_indices = np.argsort(probs)[::-1][:3]
            print(f"  Top 3 predictions:")
            for rank, idx in enumerate(top_indices):
                print(f"    {rank+1}. {class_names[idx]}: {probs[idx]:.3f}")

        # Save results
        output_path = Path(__file__).parent.parent / "data" / "ncrna_classification_results.npz"
        output_path.parent.mkdir(exist_ok=True)

        # Prepare data for saving
        np.savez(
            output_path,
            sequences=[r["sequence"] for r in results],
            names=[r["name"] for r in results],
            true_families=[r["true_family"] for r in results],
            predicted_families=[r["predicted_family"] for r in results],
            true_class_ids=[r["true_class_id"] for r in results],
            predicted_class_ids=[r["predicted_class_id"] for r in results],
            confidences=[r["confidence"] for r in results],
            probabilities=np.array([r["probabilities"] for r in results])
        )
        print(f"\n✓ Results saved to: {output_path}")

        # Calculate accuracy
        correct = sum(1 for r in results if r["predicted_class_id"] == r["true_class_id"])
        accuracy = correct / len(results)

        print(f"\nSummary:")
        print(f"  Total sequences: {len(results)}")
        print(f"  Correct predictions: {correct}/{len(results)}")
        print(f"  Accuracy: {accuracy:.1%}")
        print(f"  Average confidence: {np.mean([r['confidence'] for r in results]):.3f}")

        # Show confusion information
        print(f"\nClass distribution:")
        for class_id, class_name in class_names.items():
            count = sum(1 for ex in examples if ex['class_id'] == class_id)
            print(f"  {class_name}: {count} sequences")

        print("\n" + "=" * 60)
        print("✓ ncRNA classification example completed!")
        print("Note: This uses an untrained classification head for demonstration.")
        print("For real applications, train the model on Rfam or similar ncRNA datasets.")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Make sure the RiNALMo environment is properly set up.")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())