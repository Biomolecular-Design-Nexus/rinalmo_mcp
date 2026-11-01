#!/usr/bin/env python3
"""
Script: classify_rna_sequences.py
Description: Classify RNA sequences using RiNALMo downstream prediction heads

Original Use Cases:
- examples/scripts/3_ncrna_classification.py
- examples/scripts/4_splice_site_prediction.py
- examples/scripts/5_expression_prediction.py
- examples/scripts/6_ribosome_loading.py

Dependencies Removed: Direct repo imports (using lazy loading)

Usage:
    python scripts/classify_rna_sequences.py --task <task> --input <input_file> --output <output_file>

Example:
    python scripts/classify_rna_sequences.py --task ncrna --input sequences.fasta --output results.npz
"""

# ==============================================================================
# Minimal Imports (only essential packages)
# ==============================================================================
import argparse
import time
from pathlib import Path
from typing import Union, Optional, Dict, Any, List
import json

# Essential scientific packages
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Local shared library
from lib.alphabet import Alphabet
from lib.config_utils import build_config
from lib.io_utils import load_sequences_from_file, save_results, load_csv
from lib.model_utils import (
    get_default_model_config,
    get_rinalmo_model,
    load_task_head,
    resolve_device,
)
from lib.path_utils import resolve_allowed_path

# ==============================================================================
# Configuration (extracted from use cases)
# ==============================================================================
DEFAULT_CONFIG = {
    "model_name": "giga-v1",
    "device": "auto",
    "batch_size": 8,
    "use_amp": True,
    "output_format": "npz"
}

# Task-specific configurations
TASK_CONFIGS = {
    "ncrna": {
        "head_type": "ncRNAClassificationHead",
        "task_name": "ncRNA Classification",
        "output_type": "classification",
        "num_classes": 88,  # Official Rfam classification model
        "description": "Classify non-coding RNA into functional families"
    },
    "splice_site": {
        "head_type": "SpliceSitePredictionHead",
        "task_name": "Splice Site Prediction",
        "output_type": "binary_classification",
        "num_classes": 2,  # Splice site or not
        "description": "Predict splice sites in RNA sequences"
    },
    "expression": {
        "head_type": "RibosomeLoadingPredictionHead",
        "task_name": "Expression Level Prediction",
        "output_type": "regression",
        "description": "Predict gene expression levels from 5' UTR sequences"
    },
    "ribosome_loading": {
        "head_type": "RibosomeLoadingPredictionHead",
        "task_name": "Ribosome Loading Prediction",
        "output_type": "regression",
        "description": "Predict ribosome loading efficiency"
    }
}

# ==============================================================================
# Utility Functions
# ==============================================================================
def analyze_sequence_features(sequences: List[str]) -> Dict[str, Any]:
    """Analyze basic sequence features (GC content, length, etc.)"""
    features = {
        "lengths": [len(seq) for seq in sequences],
        "gc_contents": []
    }

    for seq in sequences:
        gc_count = seq.upper().count('G') + seq.upper().count('C')
        gc_content = gc_count / len(seq) if len(seq) > 0 else 0
        features["gc_contents"].append(gc_content)

    features["avg_length"] = np.mean(features["lengths"])
    features["avg_gc_content"] = np.mean(features["gc_contents"])

    return features

def analyze_kozak_sequences(sequences: List[str]) -> List[float]:
    """Simple Kozak sequence analysis for ribosome loading"""
    kozak_scores = []
    kozak_consensus = "GCCRCCATGG"  # R = A or G

    for seq in sequences:
        seq_upper = seq.upper()
        score = 0

        # Look for AUG start codons
        aug_positions = []
        for i in range(len(seq_upper) - 2):
            if seq_upper[i:i+3] in ["AUG", "ATG"]:
                aug_positions.append(i)

        if aug_positions:
            # Score the context around the first AUG
            aug_pos = aug_positions[0]
            context_start = max(0, aug_pos - 6)
            context_end = min(len(seq_upper), aug_pos + 4)
            context = seq_upper[context_start:context_end]

            # Simple scoring based on Kozak consensus
            if len(context) >= 3:
                if context[0] in "AG":  # Position -3
                    score += 1
                if len(context) >= 6 and context[3:6] == "ATG":
                    score += 2
                if len(context) >= 7 and context[6] in "AG":  # Position +4
                    score += 1

        kozak_scores.append(score)

    return kozak_scores

# ==============================================================================
# Core Function (main logic extracted from use cases)
# ==============================================================================
def run_classify_rna_sequences(
    task: str,
    input_file: Union[str, Path] = None,
    sequences: Optional[List[str]] = None,
    labels: Optional[List] = None,
    output_file: Optional[Union[str, Path]] = None,
    config: Optional[Dict[str, Any]] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Classify RNA sequences using RiNALMo downstream prediction heads.

    Args:
        task: Task type ('ncrna', 'splice_site', 'expression', 'ribosome_loading')
        input_file: Path to input file with sequences
        sequences: List of RNA sequences (alternative to input_file)
        labels: True labels for evaluation (optional)
        output_file: Path to save predictions (optional)
        config: Configuration dict (uses DEFAULT_CONFIG if not provided)
        **kwargs: Override specific config parameters

    Returns:
        Dict containing:
            - predictions: Model predictions
            - probabilities: Prediction probabilities (if classification)
            - sequences: Input sequences
            - metadata: Execution metadata including performance metrics
            - output_file: Path to output file (if saved)

    Example:
        >>> result = run_classify_rna_sequences("ncrna", "input.fasta", "results.npz")
        >>> print(result['predictions'])
    """
    started_at = time.monotonic()
    if task not in TASK_CONFIGS:
        raise ValueError(f"Unknown task: {task}. Available: {list(TASK_CONFIGS.keys())}")

    task_config = TASK_CONFIGS[task]
    config = {**DEFAULT_CONFIG, **(config or {}), **kwargs}

    print(f"Task: {task_config['task_name']}")
    print(f"Description: {task_config['description']}")

    # Load sequences
    if input_file:
        input_file = Path(input_file)
        if not input_file.exists():
            raise FileNotFoundError(f"Input file not found: {input_file}")

        # Try to load as CSV first (might have labels)
        if input_file.suffix.lower() == '.csv':
            try:
                csv_data = load_csv(input_file)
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
                        # Look for label column
                        label_cols = ['label', 'class', 'target', 'value', 'expression', 'efficiency']
                        for col in label_cols:
                            if col in row:
                                try:
                                    if task_config["output_type"] == "regression":
                                        labels.append(float(row[col]))
                                    else:
                                        labels.append(row[col])
                                except ValueError:
                                    labels.append(row[col])
                                break
            except Exception:
                # Fall back to regular sequence loading
                sequences = load_sequences_from_file(input_file)
        else:
            sequences = load_sequences_from_file(input_file)
    elif sequences is None:
        raise ValueError("Either input_file or sequences must be provided")

    if not sequences:
        raise ValueError("No sequences found in input")

    print(f"Processing {len(sequences)} RNA sequences...")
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

    print(f"Loading {task_config['task_name']} prediction head...")
    prediction_head = load_task_head(
        task,
        task_config["head_type"],
        model_config=get_default_model_config(),
        use_mock=use_mock,
        device=device,
        num_classes=task_config.get("num_classes", 5),
        checkpoint_path=config.get("checkpoint_path"),
        splice_site_type=config.get("splice_site_type"),
        base_model=model,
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
    print(f"Running {task_config['task_name']}...")
    all_predictions = []
    all_probabilities = []
    splice_probabilities: list[float] = []

    # Process in batches
    batch_size = config["batch_size"]
    num_batches = (len(sequences) + batch_size - 1) // batch_size

    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, len(sequences))
        batch_tokens = tokens[start_idx:end_idx]

        with torch.no_grad():
            if config["use_amp"]:
                with torch.cuda.amp.autocast():
                    # Get embeddings
                    outputs = model(batch_tokens)
                    embeddings = outputs["representation"]
                    if task in {"ncrna", "splice_site"}:
                        predictions = prediction_head(embeddings[:, 0, :])
                    else:
                        padding_mask = batch_tokens.eq(alphabet.pad_idx)
                        predictions = prediction_head(embeddings, padding_mask)
            else:
                outputs = model(batch_tokens)
                embeddings = outputs["representation"]
                if task in {"ncrna", "splice_site"}:
                    predictions = prediction_head(embeddings[:, 0, :])
                else:
                    padding_mask = batch_tokens.eq(alphabet.pad_idx)
                    predictions = prediction_head(embeddings, padding_mask)

        # Process predictions based on task type
        if task_config["output_type"] == "regression":
            all_predictions.extend(predictions.detach().cpu().reshape(-1).tolist())
        elif task_config["output_type"] == "classification":
            probabilities = F.softmax(predictions, dim=-1)
            all_probabilities.extend(probabilities.detach().cpu().tolist())
            all_predictions.extend(
                torch.argmax(probabilities, dim=-1).detach().cpu().tolist()
            )
        elif task_config["output_type"] == "binary_classification":
            probabilities = torch.sigmoid(predictions).reshape(-1)
            all_predictions.extend(
                (probabilities >= 0.5).long().detach().cpu().tolist()
            )
            splice_probabilities.extend(probabilities.detach().cpu().tolist())

        if num_batches > 1:
            print(f"  Batch {batch_idx+1}/{num_batches} completed")

    print(f"✓ Predictions completed for {len(sequences)} sequences")

    # Analyze sequence features
    sequence_features = analyze_sequence_features(sequences)
    if splice_probabilities:
        sequence_features["splice_probabilities"] = splice_probabilities

    # Task-specific analysis
    if task == "ribosome_loading":
        kozak_scores = analyze_kozak_sequences(sequences)
        sequence_features["kozak_scores"] = kozak_scores

    # Calculate performance metrics if labels are provided
    performance_metrics = {}
    if labels and len(labels) == len(sequences):
        print("Calculating performance metrics...")

        if task_config["output_type"] == "regression":
            # Regression metrics
            labels_array = np.array(labels, dtype=float)
            preds_array = np.array(all_predictions, dtype=float)

            mae = np.mean(np.abs(labels_array - preds_array))
            mse = np.mean((labels_array - preds_array) ** 2)
            correlation = np.corrcoef(labels_array, preds_array)[0, 1]

            performance_metrics = {
                "mae": mae,
                "mse": mse,
                "rmse": np.sqrt(mse),
                "correlation": correlation
            }
            print(f"  MAE: {mae:.4f}")
            print(f"  Correlation: {correlation:.4f}")

        else:
            # Classification metrics
            from sklearn.metrics import accuracy_score, classification_report

            accuracy = accuracy_score(labels, all_predictions)
            performance_metrics = {
                "accuracy": accuracy,
                "num_classes": len(set(labels)),
                "predictions_distribution": {
                    str(cls): int(np.sum(np.array(all_predictions) == cls))
                    for cls in set(all_predictions)
                }
            }
            print(f"  Accuracy: {accuracy:.4f}")

    # Prepare results
    class_names = None
    class_map_path = None
    if task == "ncrna" and config.get("class_map_file"):
        class_map_path = resolve_allowed_path(
            config["class_map_file"], must_exist=True
        )
        raw_map = json.loads(class_map_path.read_text())
        class_to_index = raw_map.get("class_to_index", raw_map)
        index_to_name = {
            int(index): str(name) for name, index in class_to_index.items()
        }
        class_names = [
            index_to_name.get(int(prediction), f"class_{int(prediction)}")
            for prediction in all_predictions
        ]

    result_data = {
        "sequences": sequences,
        "predictions": all_predictions,
        "sequence_features": sequence_features,
        "metadata": {
            "task": task,
            "task_config": task_config,
            "model_name": config["model_name"],
            "device": device,
            "num_sequences": len(sequences),
            "sequence_lengths": [len(sequence) for sequence in sequences],
            "use_mock": use_mock,
            "processing_time": time.monotonic() - started_at,
            "performance_metrics": performance_metrics,
            "config": config,
            "class_map_file": str(class_map_path) if class_map_path else None,
        }
    }

    if task == "ncrna":
        result_data["probabilities"] = np.array(all_probabilities)
    if class_names is not None:
        result_data["class_names"] = class_names

    # Add labels if provided
    if labels:
        result_data["labels"] = labels

    # Save output if requested
    output_path = None
    if output_file:
        output_path = save_results(
            result_data,
            output_file,
            format=config["output_format"]
        )
        print(f"✓ Results saved to: {output_path}")

    result = {
        "predictions": all_predictions,
        **(
            {"probabilities": np.array(all_probabilities)}
            if task == "ncrna"
            else {}
        ),
        **({"class_names": class_names} if class_names is not None else {}),
        "sequences": sequences,
        "sequence_lengths": result_data["metadata"]["sequence_lengths"],
        "metadata": result_data["metadata"],
        "output_file": str(output_path) if output_path else None,
        "num_sequences": len(sequences),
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
    parser.add_argument('--task', '-t', required=True,
                       choices=list(TASK_CONFIGS.keys()),
                       help='Classification task type')
    parser.add_argument('--input', '-i', help='Input file path (FASTA, CSV, TXT)')
    parser.add_argument('--output', '-o', help='Output file path')
    parser.add_argument('--config', '-c', help='Config file (JSON)')
    parser.add_argument('--sequences', help='Comma-separated RNA sequences')
    parser.add_argument('--model-name', help='RiNALMo model name')
    parser.add_argument('--device', help='Device (auto, cuda, cpu)')
    parser.add_argument('--batch-size', type=int, help='Batch size')
    parser.add_argument('--format', choices=['npz', 'json'],
                       help='Output format')
    parser.add_argument('--use-mock', action='store_true', default=None,
                       help='Use deterministic mock model')
    parser.add_argument('--checkpoint',
                       help='Explicit fine-tuned checkpoint path')
    parser.add_argument('--splice-site-type',
                       choices=['donor', 'acceptor'],
                       help='Splice-site checkpoint branch')
    parser.add_argument('--class-map',
                       help='JSON mapping of class index to class name')

    args = parser.parse_args()

    # Show task information
    task_info = TASK_CONFIGS[args.task]
    print(f"\nTask: {task_info['task_name']}")
    print(f"Description: {task_info['description']}")
    print(f"Output type: {task_info['output_type']}")
    print()

    # Validate input
    if not args.input and not args.sequences:
        parser.error("Either --input or --sequences must be provided")

    explicit = {
        "model_name": args.model_name,
        "device": args.device,
        "batch_size": args.batch_size,
        "output_format": args.format,
        "use_mock": args.use_mock,
        "checkpoint_path": args.checkpoint,
        "splice_site_type": args.splice_site_type,
        "class_map_file": args.class_map,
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
        result = run_classify_rna_sequences(
            task=args.task,
            input_file=args.input,
            sequences=sequences,
            output_file=args.output,
            config=config,
        )

        print("\n" + "="*60)
        print(f"✅ {task_info['task_name']} completed successfully!")
        print(f"   Processed: {len(result['sequences'])} sequences")
        print(f"   Predictions shape: {len(result['predictions'])}")
        if result['output_file']:
            print(f"   Output: {result['output_file']}")
        print("="*60)

        return 0

    except Exception as e:
        print(f"\n❌ Error: {e}")
        return 1


if __name__ == '__main__':
    exit(main())
