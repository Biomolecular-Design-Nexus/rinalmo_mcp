"""
Serialization utilities for MCP integration.

Provides functions to convert numpy arrays and other non-JSON-serializable
objects to JSON-safe formats.
"""

import numpy as np
from typing import Any, Dict


def make_json_safe(obj: Any) -> Any:
    """
    Convert an object to JSON-safe format.

    Args:
        obj: Object to convert

    Returns:
        JSON-safe version of the object
    """
    if hasattr(obj, "detach") and hasattr(obj, "cpu"):
        return make_json_safe(obj.detach().cpu().numpy())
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


def prepare_result_for_mcp(
    result: Dict[str, Any], *, include_embeddings: bool = False
) -> Dict[str, Any]:
    """
    Prepare a result dictionary for MCP serialization.

    Args:
        result: Dictionary containing results from processing

    Returns:
        JSON-safe result dictionary
    """
    safe_result: Dict[str, Any] = {}

    for key, value in result.items():
        if key == "embeddings" and isinstance(value, np.ndarray):
            safe_result["embeddings_shape"] = list(value.shape)
            safe_result["embeddings_dtype"] = str(value.dtype)
            safe_result["embeddings_stats"] = {
                "mean": float(np.mean(value)),
                "std": float(np.std(value)),
                "min": float(np.min(value)),
                "max": float(np.max(value))
            }
            if include_embeddings or value.size < 10000:
                safe_result["embeddings_data"] = value.tolist()
        elif key == "contact_matrices" and isinstance(value, (list, tuple)):
            arrays = [np.asarray(item) for item in value]
            safe_result["contact_matrices"] = [item.tolist() for item in arrays]
            safe_result["contact_matrices_shape"] = [list(item.shape) for item in arrays]
            safe_result["contact_matrices_stats"] = {
                "mean": float(np.mean([item.mean() for item in arrays])) if arrays else 0.0,
                "max_contacts": int(sum(np.sum(item > 0.5) for item in arrays)),
                "avg_contacts_per_seq": float(np.mean([np.sum(item > 0.5) for item in arrays]))
                if arrays
                else 0.0,
            }
        elif key == "predictions" and isinstance(value, np.ndarray):
            # For predictions, convert to list
            safe_result["predictions"] = value.tolist()
            safe_result["predictions_shape"] = list(value.shape)
        else:
            # For other values, apply general conversion
            safe_result[key] = make_json_safe(value)

    return safe_result
