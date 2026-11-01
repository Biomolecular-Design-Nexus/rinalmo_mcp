#!/usr/bin/env python3
"""
Script: analyze_rna_batch.py
Description: Comprehensive RNA analysis with multiple RiNALMo tasks

Original Use Case: examples/scripts/7_run_with_demo_data.py
Dependencies Removed: Direct repo imports (using lazy loading)

Usage:
    python scripts/analyze_rna_batch.py --input <input_dir> --output <output_dir>

Example:
    python scripts/analyze_rna_batch.py --input examples/data --output results/batch_analysis
"""

# ==============================================================================
# Minimal Imports (only essential packages)
# ==============================================================================
import argparse
import time
from pathlib import Path
from typing import Union, Optional, Dict, Any, List
import json
import glob

# Essential scientific packages
import torch
import numpy as np
import pandas as pd

# Local shared library
from lib.alphabet import Alphabet
from lib.config_utils import build_config
from lib.io_utils import load_sequences_from_file, save_results, load_csv
from lib.path_utils import resolve_allowed_directory

# Import other scripts as modules
from extract_rna_embeddings import run_extract_rna_embeddings
from predict_rna_secondary_structure import run_predict_rna_secondary_structure
from classify_rna_sequences import run_classify_rna_sequences

# ==============================================================================
# Configuration (extracted from use case)
# ==============================================================================
DEFAULT_CONFIG = {
    "model_name": "giga-v1",
    "device": "auto",
    "batch_size": 8,
    "use_amp": True,
    "output_format": "npz",
    "tasks": ["embeddings", "secondary_structure", "ncrna", "splice_site"],
    "similarity_analysis": True,
    "max_sequences_per_file": 100  # Limit for performance
}

# ==============================================================================
# Utility Functions
# ==============================================================================
def find_sequence_files(input_dir: Path) -> Dict[str, List[Path]]:
    """Find all sequence files in input directory."""
    files = {
        "fasta": [],
        "csv": [],
        "txt": []
    }

    for pattern in ["*.fasta", "*.fa", "*.fas"]:
        files["fasta"].extend(input_dir.glob(pattern))

    for pattern in ["*.csv"]:
        files["csv"].extend(input_dir.glob(pattern))

    for pattern in ["*.txt"]:
        files["txt"].extend(input_dir.glob(pattern))

    return files

def calculate_sequence_similarity(embeddings: np.ndarray) -> Dict[str, Any]:
    """Calculate pairwise sequence similarity from embeddings."""
    # Use CLS token embeddings (first token) for similarity
    if len(embeddings.shape) == 3:
        cls_embeddings = embeddings[:, 0, :]  # [batch, embed_dim]
    else:
        cls_embeddings = embeddings

    # Normalize embeddings
    norms = np.linalg.norm(cls_embeddings, axis=1, keepdims=True)
    cls_embeddings = cls_embeddings / (norms + 1e-8)

    # Calculate cosine similarity matrix
    similarity_matrix = np.dot(cls_embeddings, cls_embeddings.T)

    # Calculate statistics
    n_seqs = similarity_matrix.shape[0]
    upper_triangle = similarity_matrix[np.triu_indices(n_seqs, k=1)]

    similarity_stats = {
        "similarity_matrix": similarity_matrix,
        "mean_similarity": float(np.mean(upper_triangle)),
        "std_similarity": float(np.std(upper_triangle)),
        "min_similarity": float(np.min(upper_triangle)),
        "max_similarity": float(np.max(upper_triangle))
    }

    return similarity_stats

def analyze_sequence_diversity(sequences: List[str]) -> Dict[str, Any]:
    """Analyze diversity of sequences."""
    # Length distribution
    lengths = [len(seq) for seq in sequences]

    # Nucleotide composition
    nucleotides = {'A': 0, 'U': 0, 'G': 0, 'C': 0, 'T': 0}
    total_nucleotides = 0

    for seq in sequences:
        for nt in seq.upper():
            if nt in nucleotides:
                nucleotides[nt] += 1
                total_nucleotides += 1

    # Normalize to percentages
    nt_composition = {nt: (count / total_nucleotides) * 100 if total_nucleotides > 0 else 0
                     for nt, count in nucleotides.items()}

    # GC content
    gc_content = (nucleotides['G'] + nucleotides['C']) / total_nucleotides * 100 if total_nucleotides > 0 else 0

    diversity_stats = {
        "num_sequences": len(sequences),
        "length_stats": {
            "min": min(lengths),
            "max": max(lengths),
            "mean": np.mean(lengths),
            "std": np.std(lengths)
        },
        "nucleotide_composition": nt_composition,
        "gc_content": gc_content,
        "unique_sequences": len(set(sequences))
    }

    return diversity_stats

# ==============================================================================
# Core Function (main logic extracted from use case)
# ==============================================================================
def run_analyze_rna_batch(
    input_dir: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    config: Optional[Dict[str, Any]] = None,
    input_files: Optional[List[Union[str, Path]]] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Comprehensive RNA analysis with multiple RiNALMo tasks.

    Args:
        input_dir: Path to directory with sequence files
        output_dir: Path to save results (optional)
        config: Configuration dict (uses DEFAULT_CONFIG if not provided)
        **kwargs: Override specific config parameters

    Returns:
        Dict containing:
            - results: Results from each task
            - file_summaries: Summary of processed files
            - diversity_analysis: Sequence diversity analysis
            - similarity_analysis: Similarity analysis (if enabled)
            - metadata: Execution metadata

    Example:
        >>> result = run_analyze_rna_batch("examples/data", "results/batch")
        >>> print(len(result['file_summaries']))
    """
    started_at = time.monotonic()
    config = {**DEFAULT_CONFIG, **(config or {}), **kwargs}
    input_dir = Path(input_dir).expanduser() if input_dir else None
    if input_files is None and (input_dir is None or not input_dir.exists()):
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    if output_dir:
        output_dir = resolve_allowed_directory(output_dir, create=True)

    print(f"Analyzing RNA sequences from: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Tasks: {config['tasks']}")

    # Find sequence files
    if input_files is not None:
        sequence_files = {"fasta": [], "csv": [], "txt": []}
        for item in input_files:
            path = Path(item).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"Input file not found: {path}")
            suffix = path.suffix.lower()
            if suffix in {".fasta", ".fa", ".fas"}:
                sequence_files["fasta"].append(path)
            elif suffix == ".csv":
                sequence_files["csv"].append(path)
            elif suffix == ".txt":
                sequence_files["txt"].append(path)
            else:
                raise ValueError(f"Unsupported input file: {path}")
    else:
        sequence_files = find_sequence_files(input_dir)
    total_files = sum(len(files) for files in sequence_files.values())

    if total_files == 0:
        raise ValueError(f"No sequence files found in: {input_dir}")

    print(f"\nFound {total_files} sequence files:")
    for file_type, files in sequence_files.items():
        if files:
            print(f"  {file_type.upper()}: {len(files)} files")

    # Process each file
    all_results = {}
    file_summaries = []
    processing_errors = []
    all_sequences = []
    all_embeddings = []

    file_counter = 0
    for file_type, files in sequence_files.items():
        for file_path in files:
            file_counter += 1
            print(f"\n--- Processing file {file_counter}/{total_files}: {file_path.name} ---")

            try:
                # Load sequences
                if file_type == "csv":
                    # Try to load as structured data
                    csv_data = load_csv(file_path)
                    sequences = []
                    labels = []
                    for row in csv_data:
                        # Look for sequence column
                        seq_cols = ['sequence', 'seq', 'rna_sequence', 'rna_seq']
                        seq = None
                        for col in seq_cols:
                            if col in row:
                                seq = row[col]
                                break
                        if seq:
                            sequences.append(seq)
                            # Store any labels
                            label_cols = ['label', 'class', 'target', 'type']
                            for col in label_cols:
                                if col in row:
                                    labels.append(row[col])
                                    break
                    if not sequences:
                        sequences = load_sequences_from_file(file_path)
                        labels = None
                else:
                    sequences = load_sequences_from_file(file_path)
                    labels = None

                # Limit sequences for performance
                max_seqs = config["max_sequences_per_file"]
                if len(sequences) > max_seqs:
                    print(f"  Limiting to {max_seqs} sequences (from {len(sequences)})")
                    sequences = sequences[:max_seqs]
                    if labels:
                        labels = labels[:max_seqs]

                print(f"  Loaded {len(sequences)} sequences")

                # Run tasks
                file_results = {}

                # 1. Extract embeddings (always needed for similarity)
                if "embeddings" in config["tasks"] or config["similarity_analysis"]:
                    print("    Running embeddings extraction...")
                    embeddings_result = run_extract_rna_embeddings(
                        sequences=sequences,
                        config=config
                    )
                    file_results["embeddings"] = embeddings_result
                    file_embeddings = embeddings_result["embeddings"]
                    if file_embeddings.ndim == 3:
                        file_embeddings = file_embeddings[:, 0, :]
                    all_embeddings.append(file_embeddings)

                # 2. Secondary structure prediction
                if "secondary_structure" in config["tasks"]:
                    print("    Running secondary structure prediction...")
                    structure_result = run_predict_rna_secondary_structure(
                        sequences=sequences,
                        config=config
                    )
                    file_results["secondary_structure"] = structure_result

                # 3. ncRNA classification
                if "ncrna" in config["tasks"]:
                    print("    Running ncRNA classification...")
                    ncrna_result = run_classify_rna_sequences(
                        task="ncrna",
                        sequences=sequences,
                        labels=labels if labels else None,
                        config=config
                    )
                    file_results["ncrna"] = ncrna_result

                # 4. Splice site prediction
                if "splice_site" in config["tasks"]:
                    print("    Running splice site prediction...")
                    splice_result = run_classify_rna_sequences(
                        task="splice_site",
                        sequences=sequences,
                        labels=labels if labels else None,
                        config=config
                    )
                    file_results["splice_site"] = splice_result

                # 5. Expression prediction
                if "expression" in config["tasks"]:
                    print("    Running expression prediction...")
                    expression_result = run_classify_rna_sequences(
                        task="expression",
                        sequences=sequences,
                        labels=labels if labels else None,
                        config=config
                    )
                    file_results["expression"] = expression_result

                if "ribosome_loading" in config["tasks"]:
                    print("    Running ribosome loading prediction...")
                    ribosome_result = run_classify_rna_sequences(
                        task="ribosome_loading",
                        sequences=sequences,
                        labels=labels if labels else None,
                        config=config
                    )
                    file_results["ribosome_loading"] = ribosome_result

                # Store results
                all_results[file_path.name] = file_results
                all_sequences.extend(sequences)

                # File summary
                file_summary = {
                    "file_name": file_path.name,
                    "file_type": file_type,
                    "num_sequences": len(sequences),
                    "avg_length": np.mean([len(seq) for seq in sequences]),
                    "tasks_completed": list(file_results.keys())
                }
                file_summaries.append(file_summary)

                print(f"  ✓ Completed processing {file_path.name}")

            except Exception as e:
                print(f"  ❌ Error processing {file_path.name}: {e}")
                processing_errors.append(
                    {"file_name": file_path.name, "error": str(e)}
                )
                continue

    # Global analysis
    print(f"\n--- Global Analysis ---")
    print(f"Total sequences processed: {len(all_sequences)}")
    if not all_sequences:
        raise ValueError("No sequences were processed successfully")

    # Diversity analysis
    diversity_analysis = analyze_sequence_diversity(all_sequences)
    print(f"Sequence diversity:")
    print(f"  Length range: {diversity_analysis['length_stats']['min']}-{diversity_analysis['length_stats']['max']} nt")
    print(f"  GC content: {diversity_analysis['gc_content']:.1f}%")
    print(f"  Unique sequences: {diversity_analysis['unique_sequences']}")

    # Similarity analysis
    similarity_analysis = None
    if config["similarity_analysis"] and all_embeddings:
        print("Calculating sequence similarity...")
        # Concatenate all embeddings
        combined_embeddings = np.concatenate(all_embeddings, axis=0)
        similarity_analysis = calculate_sequence_similarity(combined_embeddings)
        print(f"  Mean similarity: {similarity_analysis['mean_similarity']:.3f}")
        print(f"  Similarity range: {similarity_analysis['min_similarity']:.3f} - {similarity_analysis['max_similarity']:.3f}")

    # Prepare final results
    final_results = {
        "results": all_results,
        "file_summaries": file_summaries,
        "diversity_analysis": diversity_analysis,
        "similarity_analysis": similarity_analysis,
        "errors": processing_errors,
        "metadata": {
            "input_dir": str(input_dir),
            "input_files": [str(path) for path in input_files] if input_files else None,
            "total_files_processed": len(file_summaries),
            "total_sequences": len(all_sequences),
            "failed_files": len(processing_errors),
            "tasks": config["tasks"],
            "use_mock": bool(config.get("use_mock", False)),
            "processing_time": time.monotonic() - started_at,
            "config": config
        }
    }

    # Save comprehensive results if output directory provided
    if output_dir:
        summary_file = output_dir / "batch_analysis_summary.npz"
        save_results(final_results, summary_file, format="npz")
        print(f"✓ Summary saved to: {summary_file}")

        # Save individual task results
        for file_name, file_results in all_results.items():
            for task_name, task_result in file_results.items():
                task_file = output_dir / f"{Path(file_name).stem}_{task_name}.npz"
                save_results(task_result, task_file, format=config["output_format"])

        print(f"✓ Individual results saved to: {output_dir}")

    return final_results


# ==============================================================================
# CLI Interface
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--input', '-i', help='Input directory with sequence files')
    parser.add_argument('--input-files', help='Comma-separated input files')
    parser.add_argument('--output', '-o', help='Output directory')
    parser.add_argument('--config', '-c', help='Config file (JSON)')
    parser.add_argument('--tasks',
                       help='Comma-separated tasks to run')
    parser.add_argument('--analysis-type', choices=['embeddings', 'structure', 'classification', 'all'])
    parser.add_argument('--model-name', help='RiNALMo model name')
    parser.add_argument('--device', help='Device (auto, cuda, cpu)')
    parser.add_argument('--batch-size', type=int, help='Batch size')
    parser.add_argument('--max-sequences', type=int,
                       help='Max sequences per file')
    parser.add_argument('--no-similarity', action='store_true',
                       help='Skip similarity analysis')
    parser.add_argument('--format', choices=['npz', 'json'],
                       help='Output format')
    parser.add_argument('--use-mock', action='store_true', default=None,
                       help='Use deterministic mock models')

    args = parser.parse_args()
    if not args.input and not args.input_files:
        parser.error("Either --input or --input-files must be provided")

    type_to_tasks = {
        "embeddings": ["embeddings"],
        "structure": ["secondary_structure"],
        "classification": ["ncrna", "splice_site", "expression", "ribosome_loading"],
        "all": ["embeddings", "secondary_structure", "ncrna", "splice_site", "expression", "ribosome_loading"],
    }
    tasks = (
        [task.strip() for task in args.tasks.split(",")]
        if args.tasks
        else type_to_tasks.get(args.analysis_type)
    )
    explicit = {
        "tasks": tasks,
        "model_name": args.model_name,
        "device": args.device,
        "batch_size": args.batch_size,
        "max_sequences_per_file": args.max_sequences,
        "similarity_analysis": False if args.no_similarity else None,
        "output_format": args.format,
        "use_mock": args.use_mock,
    }
    config = build_config(
        args.config, defaults=DEFAULT_CONFIG, explicit=explicit
    )
    input_files = (
        [path.strip() for path in args.input_files.split(",")]
        if args.input_files
        else None
    )

    try:
        # Run
        result = run_analyze_rna_batch(
            input_dir=args.input,
            output_dir=args.output,
            config=config,
            input_files=input_files,
        )

        print("\n" + "="*60)
        print(f"   Files processed: {len(result['file_summaries'])}")
        print(f"   Total sequences: {result['metadata']['total_sequences']}")
        print(f"   Tasks completed: {result['metadata']['tasks']}")
        if result.get("errors"):
            print(f"   Failed files: {len(result['errors'])}")
            print("❌ Batch analysis completed with failures")
            return 1
        print("✅ Batch RNA analysis completed successfully!")
        print("="*60)

        return 0

    except Exception as e:
        print(f"\n❌ Batch analysis failed: {e}")
        return 1


if __name__ == '__main__':
    exit(main())
