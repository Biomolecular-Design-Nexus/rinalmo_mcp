#!/usr/bin/env python3
"""
RiNALMo Demo Data Usage Example

This script demonstrates how to use the provided demo data files
with RiNALMo for various RNA analysis tasks.

Usage:
    python 7_run_with_demo_data.py
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
import sys

# Resolve imports from the project checkout and shared loader.
project_root = Path(__file__).resolve().parents[2]
repo_path = project_root / "repo" / "RiNALMo"
sys.path.insert(0, str(repo_path))
sys.path.insert(0, str(project_root / "scripts"))

from lib.model_utils import get_rinalmo_model

def read_fasta(file_path):
    """Simple FASTA file reader"""
    sequences = {}
    current_id = None

    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                current_id = line[1:]  # Remove '>' character
                sequences[current_id] = ""
            elif current_id:
                sequences[current_id] += line

    return sequences

def main():
    print("=" * 60)
    print("RiNALMo Demo Data Usage Example")
    print("=" * 60)

    # Set device
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Paths to demo data files
    data_dir = Path(__file__).parent.parent / "data"

    demo_files = {
        "fasta": data_dir / "demo_sequences.fasta",
        "ncrna": data_dir / "ncrna_demo.csv",
        "splice_sites": data_dir / "splice_sites_demo.csv",
        "expression": data_dir / "expression_demo.csv",
        "ribosome_loading": data_dir / "ribosome_loading_demo.csv"
    }

    # Check if demo files exist
    print(f"\nChecking demo data files:")
    for name, path in demo_files.items():
        exists = "✓" if path.exists() else "✗"
        print(f"  {name}: {path.name} {exists}")

    try:
        print(f"\nLoading RiNALMo model...")
        model, alphabet = get_rinalmo_model(model_name="giga-v1", device=device)
        model = model.to(device=device)
        model.eval()
        print("✓ Model loaded successfully")

        # 1. Process FASTA sequences
        if demo_files["fasta"].exists():
            print(f"\n--- Processing FASTA Demo Data ---")
            sequences = read_fasta(demo_files["fasta"])

            print(f"Loaded {len(sequences)} sequences from FASTA:")
            for seq_id, seq in list(sequences.items())[:5]:  # Show first 5
                print(f"  {seq_id}: {len(seq)} nt - {seq[:30]}...")

            # Get embeddings for a subset
            sample_seqs = list(sequences.values())[:8]  # Process first 8 sequences
            sample_ids = list(sequences.keys())[:8]

            print(f"\nGenerating embeddings for {len(sample_seqs)} sequences...")
            tokens = torch.tensor(
                alphabet.batch_tokenize(sample_seqs),
                dtype=torch.int64,
                device=device
            )

            with torch.no_grad():
                embeddings = model(tokens)["representation"]

            print(f"✓ Generated embeddings: {embeddings.shape}")

            # Calculate pairwise similarities
            cls_embeddings = embeddings[:, 0, :]  # Use CLS tokens
            similarities = torch.cosine_similarity(
                cls_embeddings.unsqueeze(1),
                cls_embeddings.unsqueeze(0),
                dim=2
            )

            print(f"\nMost similar sequence pairs:")
            similarities_np = similarities.cpu().numpy()
            np.fill_diagonal(similarities_np, 0)  # Remove self-similarities

            for i in range(min(3, len(sample_seqs))):
                max_idx = np.unravel_index(similarities_np.argmax(), similarities_np.shape)
                sim_score = similarities_np[max_idx]
                seq1_id = sample_ids[max_idx[0]]
                seq2_id = sample_ids[max_idx[1]]
                print(f"  {seq1_id} <-> {seq2_id}: {sim_score:.3f}")
                similarities_np[max_idx] = 0  # Remove this pair for next iteration

        # 2. Process ncRNA classification data
        if demo_files["ncrna"].exists():
            print(f"\n--- Processing ncRNA Classification Demo Data ---")
            ncrna_df = pd.read_csv(demo_files["ncrna"])
            print(f"Loaded {len(ncrna_df)} ncRNA sequences")

            class_counts = ncrna_df['class_id'].value_counts().sort_index()
            print(f"Class distribution:")
            class_names = ['tRNA', '5S_rRNA', 'miRNA', 'snRNA', 'RNaseP_RNA']
            for class_id, count in class_counts.items():
                class_name = class_names[class_id] if class_id < len(class_names) else f"Class_{class_id}"
                print(f"  {class_name}: {count} sequences")

        # 3. Process splice site data
        if demo_files["splice_sites"].exists():
            print(f"\n--- Processing Splice Site Demo Data ---")
            splice_df = pd.read_csv(demo_files["splice_sites"])
            print(f"Loaded {len(splice_df)} splice site sequences")

            site_type_counts = splice_df.groupby(['site_type', 'label']).size().unstack(fill_value=0)
            print(f"Splice site distribution:")
            for site_type in site_type_counts.index:
                positive = site_type_counts.loc[site_type, 1] if 1 in site_type_counts.columns else 0
                negative = site_type_counts.loc[site_type, 0] if 0 in site_type_counts.columns else 0
                print(f"  {site_type}: {positive} positive, {negative} negative")

        # 4. Process expression level data
        if demo_files["expression"].exists():
            print(f"\n--- Processing Expression Level Demo Data ---")
            expr_df = pd.read_csv(demo_files["expression"])
            print(f"Loaded {len(expr_df)} expression level sequences")

            print(f"Expression level statistics:")
            print(f"  Mean: {expr_df['expression_level'].mean():.2f}")
            print(f"  Min: {expr_df['expression_level'].min():.2f}")
            print(f"  Max: {expr_df['expression_level'].max():.2f}")
            print(f"  Std: {expr_df['expression_level'].std():.2f}")

            if 'cell_line' in expr_df.columns:
                cell_line_counts = expr_df['cell_line'].value_counts()
                print(f"Cell line distribution: {dict(cell_line_counts)}")

        # 5. Process ribosome loading data
        if demo_files["ribosome_loading"].exists():
            print(f"\n--- Processing Ribosome Loading Demo Data ---")
            ribo_df = pd.read_csv(demo_files["ribosome_loading"])
            print(f"Loaded {len(ribo_df)} ribosome loading sequences")

            print(f"Ribosome loading statistics:")
            print(f"  Mean: {ribo_df['ribosome_loading'].mean():.1f}%")
            print(f"  Min: {ribo_df['ribosome_loading'].min():.1f}%")
            print(f"  Max: {ribo_df['ribosome_loading'].max():.1f}%")
            print(f"  Std: {ribo_df['ribosome_loading'].std():.1f}%")

            # Categorize by loading efficiency
            high_loading = len(ribo_df[ribo_df['ribosome_loading'] >= 70])
            medium_loading = len(ribo_df[(ribo_df['ribosome_loading'] >= 30) & (ribo_df['ribosome_loading'] < 70)])
            low_loading = len(ribo_df[ribo_df['ribosome_loading'] < 30])

            print(f"Loading efficiency categories:")
            print(f"  High (≥70%): {high_loading} sequences")
            print(f"  Medium (30-69%): {medium_loading} sequences")
            print(f"  Low (<30%): {low_loading} sequences")

        # 6. Demonstrate batch processing with mixed data
        print(f"\n--- Batch Processing Demo ---")

        # Combine sequences from different sources
        all_sequences = []
        all_labels = []

        if demo_files["ncrna"].exists():
            ncrna_df = pd.read_csv(demo_files["ncrna"])
            all_sequences.extend(ncrna_df['sequence'].tolist()[:3])  # Take first 3
            all_labels.extend([f"ncRNA_{i}" for i in range(3)])

        if demo_files["expression"].exists():
            expr_df = pd.read_csv(demo_files["expression"])
            all_sequences.extend(expr_df['sequence'].tolist()[:3])  # Take first 3
            all_labels.extend([f"Expression_{i}" for i in range(3)])

        if all_sequences:
            print(f"Processing {len(all_sequences)} mixed sequences...")

            tokens = torch.tensor(
                alphabet.batch_tokenize(all_sequences),
                dtype=torch.int64,
                device=device
            )

            with torch.no_grad():
                embeddings = model(tokens)["representation"]

            print(f"✓ Generated embeddings: {embeddings.shape}")

            # Show sequence info
            for i, (seq, label) in enumerate(zip(all_sequences, all_labels)):
                embedding_norm = embeddings[i].norm().item()
                print(f"  {label}: {len(seq)} nt, embedding norm: {embedding_norm:.2f}")

        print(f"\n--- Summary ---")
        print(f"✓ Successfully processed demo data files")
        print(f"✓ Generated embeddings for various RNA sequence types")
        print(f"✓ Demonstrated batch processing capabilities")

        # Save summary results
        output_path = data_dir / "demo_processing_summary.npz"
        if 'embeddings' in locals():
            np.savez(
                output_path,
                sample_sequences=sample_seqs if 'sample_seqs' in locals() else [],
                sample_ids=sample_ids if 'sample_ids' in locals() else [],
                embeddings=embeddings.cpu().numpy() if 'embeddings' in locals() else np.array([]),
                similarities=similarities.cpu().numpy() if 'similarities' in locals() else np.array([])
            )
            print(f"✓ Summary saved to: {output_path}")

        print("\n" + "=" * 60)
        print("✓ Demo data usage example completed successfully!")
        print("All demo data files processed and analyzed.")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Make sure the RiNALMo environment is properly set up.")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())