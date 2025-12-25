"""
Serialization utilities for MCP integration.

Provides functions to convert numpy arrays and other non-JSON-serializable
objects to JSON-safe formats.
"""

import numpy as np
from typing import Any, Dict, List


def make_json_safe(obj: Any) -> Any:
    """
    Convert an object to JSON-safe format.

    Args:
        obj: Object to convert

    Returns:
        JSON-safe version of the object
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, dict):
        return {key: make_json_safe(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [make_json_safe(item) for item in obj]
    else:
        return obj


def prepare_result_for_mcp(result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Prepare a result dictionary for MCP serialization.

    Args:
        result: Dictionary containing results from processing

    Returns:
        JSON-safe result dictionary
    """
    # Create a copy and convert all values
    safe_result = {}

    for key, value in result.items():
        if key == "embeddings" and isinstance(value, np.ndarray):
            # For large embeddings, include shape and basic stats instead of full data
            safe_result["embeddings_shape"] = list(value.shape)
            safe_result["embeddings_dtype"] = str(value.dtype)
            safe_result["embeddings_stats"] = {
                "mean": float(np.mean(value)),
                "std": float(np.std(value)),
                "min": float(np.min(value)),
                "max": float(np.max(value))
            }
            # For small embeddings (< 10k elements), include the data
            if value.size < 10000:
                safe_result["embeddings_data"] = value.tolist()
        elif key == "contact_matrices" and isinstance(value, np.ndarray):
            # For contact matrices, include shape and stats
            safe_result["contact_matrices_shape"] = list(value.shape)
            safe_result["contact_matrices_stats"] = {
                "mean": float(np.mean(value)),
                "max_contacts": int(np.sum(value > 0.5)),
                "avg_contacts_per_seq": float(np.mean(np.sum(value > 0.5, axis=(1, 2))))
            }
        elif key == "predictions" and isinstance(value, np.ndarray):
            # For predictions, convert to list
            safe_result["predictions"] = value.tolist()
            safe_result["predictions_shape"] = list(value.shape)
        else:
            # For other values, apply general conversion
            safe_result[key] = make_json_safe(value)

    return safe_result