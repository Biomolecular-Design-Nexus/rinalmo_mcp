#!/usr/bin/env python3
"""
RiNALMo Basic RNA Sequence Embeddings Example

This script demonstrates the core functionality of RiNALMo for generating
RNA sequence embeddings. This is the fundamental use case that most other
tasks build upon.

Usage:
    python 1_basic_embeddings.py
"""

import torch
import numpy as np
from pathlib import Path
import sys

# Resolve imports from the project checkout and shared loader.
project_root = Path(__file__).resolve().parents[2]
repo_path = project_root / "repo" / "RiNALMo"
sys.path.insert(0, str(repo_path))
sys.path.insert(0, str(project_root / "scripts"))

from lib.model_utils import get_rinalmo_model

def main():
    print("=" * 60)
    print("RiNALMo Basic RNA Sequence Embeddings Example")
    print("=" * 60)

    # Set device
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Example RNA sequences (from README)
    sequences = [
        "ACUUUGGCCA",  # 10 nucleotides
        "CCCGGU",      # 6 nucleotides
        "AUGCGCUACUUGGACCAAG",  # 19 nucleotides (start codon + sequence)
        "GGGAAACCCUUUGGACCA"    # 18 nucleotides
    ]

    print(f"\nProcessing {len(sequences)} RNA sequences:")
    for i, seq in enumerate(sequences):
        print(f"  {i+1}. {seq} ({len(seq)} nt)")

    try:
        print("\nLoading pretrained RiNALMo model...")
        model, alphabet = get_rinalmo_model(model_name="giga-v1", device=device)
        model = model.to(device=device)
        model.eval()
        print("✓ Model loaded successfully")

        print("\nTokenizing sequences...")
        tokens = torch.tensor(
            alphabet.batch_tokenize(sequences),
            dtype=torch.int64,
            device=device
        )
        print(f"✓ Tokenized shape: {tokens.shape}")

        print("\nGenerating embeddings...")
        with torch.no_grad(), torch.cuda.amp.autocast():
            outputs = model(tokens)

        embeddings = outputs["representation"]
        print(f"✓ Embeddings shape: {embeddings.shape}")
        print(f"✓ Embedding dimension: {embeddings.shape[-1]}")

        # Show some statistics
        print(f"\nEmbedding Statistics:")
        print(f"  Min value: {embeddings.min().item():.4f}")
        print(f"  Max value: {embeddings.max().item():.4f}")
        print(f"  Mean value: {embeddings.mean().item():.4f}")
        print(f"  Std value: {embeddings.std().item():.4f}")

        # Save embeddings to file
        output_path = Path(__file__).parent.parent / "data" / "basic_embeddings.npz"
        output_path.parent.mkdir(exist_ok=True)

        np.savez(
            output_path,
            embeddings=embeddings.cpu().numpy(),
            sequences=sequences,
            tokens=tokens.cpu().numpy()
        )
        print(f"✓ Embeddings saved to: {output_path}")

        # Show per-sequence information
        print(f"\nPer-sequence Information:")
        for i, seq in enumerate(sequences):
            seq_embedding = embeddings[i]  # Shape: [seq_len + 2, embed_dim] (includes CLS and EOS)
            print(f"  Sequence {i+1} ({len(seq)} nt):")
            print(f"    Token length: {seq_embedding.shape[0]} (includes CLS/EOS tokens)")
            print(f"    CLS token embedding norm: {seq_embedding[0].norm().item():.4f}")
            print(f"    Mean token embedding norm: {seq_embedding[1:-1].norm(dim=1).mean().item():.4f}")

        print("\n" + "=" * 60)
        print("✓ Basic embeddings example completed successfully!")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Make sure the RiNALMo environment is properly set up.")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())