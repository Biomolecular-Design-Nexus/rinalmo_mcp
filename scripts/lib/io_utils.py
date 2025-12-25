"""
I/O utilities for RiNALMo MCP scripts.

Simple file loading and saving functions, inlined to minimize dependencies.
"""

import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Union, Any, Optional


def load_fasta(file_path: Union[str, Path]) -> List[Dict[str, str]]:
    """
    Load sequences from FASTA file.

    Args:
        file_path: Path to FASTA file

    Returns:
        List of dicts with 'id' and 'sequence' keys
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"FASTA file not found: {file_path}")

    sequences = []
    current_id = None
    current_seq = []

    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if current_id:
                    sequences.append({
                        'id': current_id,
                        'sequence': ''.join(current_seq)
                    })
                current_id = line[1:]  # Remove '>'
                current_seq = []
            elif line:
                current_seq.append(line)

        # Add last sequence
        if current_id:
            sequences.append({
                'id': current_id,
                'sequence': ''.join(current_seq)
            })

    return sequences


def load_csv(file_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """
    Simple CSV loader (minimal, no pandas dependency).

    Args:
        file_path: Path to CSV file

    Returns:
        List of dicts with column names as keys
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"CSV file not found: {file_path}")

    rows = []
    with open(file_path, 'r') as f:
        lines = f.readlines()
        if not lines:
            return []

        # Get header
        header = [col.strip() for col in lines[0].strip().split(',')]

        # Parse rows
        for line in lines[1:]:
            if line.strip():
                values = [val.strip() for val in line.strip().split(',')]
                if len(values) == len(header):
                    row = dict(zip(header, values))
                    rows.append(row)

    return rows


def load_json(file_path: Union[str, Path]) -> Dict[str, Any]:
    """Load JSON configuration file."""
    with open(file_path, 'r') as f:
        return json.load(f)


def save_results(
    data: Dict[str, Any],
    output_file: Union[str, Path],
    format: str = 'npz'
) -> Path:
    """
    Save results to file.

    Args:
        data: Dictionary with results
        output_file: Output file path
        format: Output format ('npz', 'json')

    Returns:
        Path to saved file
    """
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    if format == 'npz':
        # Convert torch tensors to numpy if needed
        numpy_data = {}
        for key, value in data.items():
            if hasattr(value, 'cpu'):  # torch tensor
                numpy_data[key] = value.cpu().numpy()
            elif isinstance(value, np.ndarray):
                numpy_data[key] = value
            elif isinstance(value, list) and len(value) > 0 and isinstance(value[0], np.ndarray):
                # List of numpy arrays - save as object array
                numpy_data[key] = np.array(value, dtype=object)
            else:
                numpy_data[key] = value

        np.savez(output_file, **numpy_data)

    elif format == 'json':
        # Convert numpy arrays and tensors to lists for JSON serialization
        json_data = {}
        for key, value in data.items():
            if hasattr(value, 'cpu'):  # torch tensor
                json_data[key] = value.cpu().numpy().tolist()
            elif isinstance(value, np.ndarray):
                json_data[key] = value.tolist()
            elif isinstance(value, list) and len(value) > 0 and isinstance(value[0], np.ndarray):
                # List of numpy arrays - convert each to list
                json_data[key] = [arr.tolist() for arr in value]
            else:
                json_data[key] = value

        with open(output_file, 'w') as f:
            json.dump(json_data, f, indent=2)

    else:
        raise ValueError(f"Unsupported format: {format}")

    return output_file


def load_sequences_from_file(file_path: Union[str, Path]) -> List[str]:
    """
    Load sequences from various file formats.

    Args:
        file_path: Path to sequence file

    Returns:
        List of sequence strings
    """
    file_path = Path(file_path)
    suffix = file_path.suffix.lower()

    if suffix in ['.fasta', '.fa', '.fas']:
        fasta_data = load_fasta(file_path)
        return [item['sequence'] for item in fasta_data]

    elif suffix == '.txt':
        with open(file_path, 'r') as f:
            return [line.strip() for line in f if line.strip()]

    elif suffix == '.csv':
        csv_data = load_csv(file_path)
        # Look for common sequence column names
        seq_cols = ['sequence', 'seq', 'rna_sequence', 'rna_seq']
        for col in seq_cols:
            if col in csv_data[0]:
                return [row[col] for row in csv_data]
        raise ValueError(f"No sequence column found in CSV. Available columns: {list(csv_data[0].keys())}")

    else:
        raise ValueError(f"Unsupported file format: {suffix}")