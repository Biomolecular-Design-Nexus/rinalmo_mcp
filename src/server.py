"""MCP Server for RiNALMo

Provides both synchronous and asynchronous (submit) APIs for RNA analysis tools.
"""

from fastmcp import FastMCP
from pathlib import Path
from typing import Optional, List
import sys

# Setup paths
SCRIPT_DIR = Path(__file__).parent.resolve()
MCP_ROOT = SCRIPT_DIR.parent
SCRIPTS_DIR = MCP_ROOT / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

from jobs.manager import job_manager
from lib.config_utils import build_config
from lib.serialization_utils import prepare_result_for_mcp

# Setup logging
try:
    from loguru import logger
    logger.info(f"RiNALMo MCP Server starting")
    logger.info(f"Scripts directory: {SCRIPTS_DIR}")
except ImportError:
    import logging
    logger = logging.getLogger(__name__)

# Create MCP server
mcp = FastMCP("RiNALMo")

# ==============================================================================
# Job Management Tools (for async operations)
# ==============================================================================

@mcp.tool()
def get_job_status(job_id: str) -> dict:
    """
    Get the status of a submitted job.

    Args:
        job_id: The job ID returned from a submit_* function

    Returns:
        Dictionary with job status, timestamps, and any errors
    """
    return job_manager.get_job_status(job_id)

@mcp.tool()
def get_job_result(job_id: str) -> dict:
    """
    Get the results of a completed job.

    Args:
        job_id: The job ID of a completed job

    Returns:
        Dictionary with the job results or error if not completed
    """
    return job_manager.get_job_result(job_id)

@mcp.tool()
def get_job_log(job_id: str, tail: int = 50) -> dict:
    """
    Get log output from a running or completed job.

    Args:
        job_id: The job ID to get logs for
        tail: Number of lines from end (default: 50, use 0 for all)

    Returns:
        Dictionary with log lines and total line count
    """
    return job_manager.get_job_log(job_id, tail)

@mcp.tool()
def cancel_job(job_id: str) -> dict:
    """
    Cancel a running job.

    Args:
        job_id: The job ID to cancel

    Returns:
        Success or error message
    """
    return job_manager.cancel_job(job_id)

@mcp.tool()
def list_jobs(status: Optional[str] = None) -> dict:
    """
    List all submitted jobs.

    Args:
        status: Filter by status (pending, running, completed, failed, cancelled)

    Returns:
        List of jobs with their status
    """
    return job_manager.list_jobs(status)

# ==============================================================================
# Synchronous Tools (for fast operations < 10 min)
# ==============================================================================

@mcp.tool()
def extract_rna_embeddings(
    input_file: str,
    output_file: Optional[str] = None,
    batch_size: int = 8,
    use_mock: bool = False,
    config_file: Optional[str] = None
) -> dict:
    """
    Extract RNA sequence embeddings using RiNALMo (fast operation for <1000 sequences).

    This is suitable for extracting embeddings from small RNA sequence files.
    For large datasets or when using real RiNALMo models, consider using
    submit_rna_embeddings for background processing.

    Args:
        input_file: Path to FASTA file with RNA sequences
        output_file: Optional output file to save embeddings
        use_mock: Use mock embeddings instead of RiNALMo model (faster, for testing)
        config_file: Optional config file path

    Returns:
        Dictionary with:
        - status: "success" or "error"
        - embeddings_shape: Shape of extracted embeddings
        - num_sequences: Number of sequences processed
        - output_dir: Output directory path (if output_file provided)
        - processing_time: Time taken
        - error: Error message (if status is "error")

    Example:
        extract_rna_embeddings("examples/data/example.fasta", "results/embeddings")
    """
    try:
        # Import the script's main function
        from extract_rna_embeddings import run_extract_rna_embeddings

        config = build_config(
            config_file,
            defaults={
                "model_name": "giga-v1",
                "device": "auto",
                "batch_size": 8,
                "use_amp": True,
                "output_format": "npz",
            },
            explicit={"batch_size": batch_size},
        )
        result = run_extract_rna_embeddings(
            input_file=input_file,
            output_file=output_file,
            config={**config, "use_mock": use_mock},
        )
        return {"status": "success", **prepare_result_for_mcp(result)}

    except FileNotFoundError as e:
        return {"status": "error", "error": f"File not found: {e}"}
    except Exception as e:
        logger.error(f"RNA embeddings extraction failed: {e}")
        return {"status": "error", "error": str(e)}

@mcp.tool()
def predict_secondary_structure(
    input_file: str,
    output_file: Optional[str] = None,
    threshold: float = 0.5,
    use_mock: bool = False,
    config_file: Optional[str] = None
) -> dict:
    """
    Predict RNA secondary structure (fast operation for small datasets).

    Predicts base-pairing patterns for RNA sequences using RiNALMo + ResNet
    or mock generation for testing.

    Args:
        input_file: Path to FASTA file with RNA sequences
        output_file: Optional output file to save predictions
        threshold: Base-pair probability threshold (default: 0.5)
        use_mock: Use mock predictions instead of RiNALMo model (faster, for testing)
        config_file: Optional config file path

    Returns:
        Dictionary with:
        - status: "success" or "error"
        - num_sequences: Number of sequences processed
        - total_base_pairs: Total predicted base pairs
        - output_dir: Output directory path (if output_file provided)
        - processing_time: Time taken
        - error: Error message (if status is "error")

    Example:
        predict_secondary_structure("examples/data/example.fasta", "results/structures")
    """
    try:
        from predict_rna_secondary_structure import run_predict_rna_secondary_structure

        config = build_config(
            config_file,
            defaults={
                "model_name": "giga-v1",
                "device": "auto",
                "batch_size": 4,
                "use_amp": True,
                "output_format": "npz",
                "thresholds": [0.3, 0.5, 0.7],
                "include_contact_maps": True,
            },
            explicit={"thresholds": [threshold]},
        )
        result = run_predict_rna_secondary_structure(
            input_file=input_file,
            output_file=output_file,
            config={**config, "use_mock": use_mock},
        )
        return {"status": "success", **prepare_result_for_mcp(result)}

    except FileNotFoundError as e:
        return {"status": "error", "error": f"File not found: {e}"}
    except Exception as e:
        logger.error(f"Secondary structure prediction failed: {e}")
        return {"status": "error", "error": str(e)}

@mcp.tool()
def classify_rna_sequences(
    task: str,
    input_file: str,
    output_file: Optional[str] = None,
    use_mock: bool = False,
    config_file: Optional[str] = None
) -> dict:
    """
    Classify and cluster RNA sequences by functional families (fast operation).

    Uses RiNALMo embeddings and K-means clustering to group RNA sequences
    by functional similarity. Suitable for moderate-sized datasets.

    Args:
        task: Classification task ("ncrna", "splice_site", "expression", "ribosome_loading")
        input_file: Path to FASTA file with RNA sequences
        output_file: Optional output file to save classifications
        use_mock: Use mock embeddings instead of RiNALMo (faster, for testing)
        config_file: Optional config file path

    Returns:
        Dictionary with:
        - status: "success" or "error"
        - predictions: Model predictions
        - probabilities: Prediction probabilities (for classification tasks)
        - num_sequences: Number of sequences processed
        - processing_time: Time taken
        - error: Error message (if status is "error")

    Example:
        classify_rna_sequences("ncrna", "examples/data/RF00005.fasta", "results/classification")
    """
    try:
        from classify_rna_sequences import run_classify_rna_sequences

        config = build_config(
            config_file,
            defaults={
                "model_name": "giga-v1",
                "device": "auto",
                "batch_size": 8,
                "use_amp": True,
                "output_format": "npz",
            },
        )
        result = run_classify_rna_sequences(
            task=task,
            input_file=input_file,
            output_file=output_file,
            config={**config, "use_mock": use_mock},
        )
        return {"status": "success", **prepare_result_for_mcp(result)}

    except FileNotFoundError as e:
        return {"status": "error", "error": f"File not found: {e}"}
    except ValueError as e:
        return {"status": "error", "error": f"Invalid task or input: {e}"}
    except Exception as e:
        logger.error(f"RNA classification failed: {e}")
        return {"status": "error", "error": str(e)}

# ==============================================================================
# Submit Tools (for long-running operations > 10 min)
# ==============================================================================

@mcp.tool()
def submit_rna_embeddings(
    input_file: str,
    output_dir: Optional[str] = None,
    use_mock: bool = False,
    config_file: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit RNA embedding extraction for background processing (large datasets).

    This operation extracts embeddings for large datasets that may take time.
    Suitable for hundreds of sequences or when using real RiNALMo models.

    Args:
        input_file: Path to FASTA file with RNA sequences
        output_dir: Directory to save outputs
        use_mock: Use mock embeddings (faster, for testing)
        config_file: Optional config file path
        job_name: Optional name for the job

    Returns:
        Dictionary with job_id for tracking. Use:
        - get_job_status(job_id) to check progress
        - get_job_result(job_id) to get results when completed
        - get_job_log(job_id) to see execution logs
    """
    script_path = "extract_rna_embeddings.py"

    return job_manager.submit_job(
        script_path=script_path,
        args={
            "input_file": input_file,
            "output_dir": output_dir,
            "use_mock": use_mock,
            "config_file": config_file
        },
        job_name=job_name or f"rna_embeddings_{Path(input_file).name}"
    )

@mcp.tool()
def submit_secondary_structure(
    input_file: str,
    output_dir: Optional[str] = None,
    threshold: float = 0.5,
    use_mock: bool = False,
    config_file: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit secondary structure prediction for background processing.

    This operation predicts secondary structures for large datasets or when
    using real RiNALMo models that may take significant time.

    Args:
        input_file: Path to FASTA file with RNA sequences
        output_dir: Directory to save outputs
        threshold: Base-pair probability threshold (default: 0.5)
        use_mock: Use mock predictions (faster, for testing)
        config_file: Optional config file path
        job_name: Optional name for the job

    Returns:
        Dictionary with job_id for tracking the prediction job
    """
    script_path = "predict_rna_secondary_structure.py"

    return job_manager.submit_job(
        script_path=script_path,
        args={
            "input_file": input_file,
            "output_dir": output_dir,
            "threshold": threshold,
            "use_mock": use_mock,
            "config_file": config_file
        },
        job_name=job_name or f"rna_structure_{Path(input_file).name}"
    )

@mcp.tool()
def submit_rna_classification(
    task: str,
    input_file: str,
    output_dir: Optional[str] = None,
    use_mock: bool = False,
    config_file: Optional[str] = None,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit RNA classification for background processing (large datasets).

    This operation classifies large RNA datasets that may take significant time,
    especially when using real RiNALMo models for embedding extraction.

    Args:
        task: Classification task ("ncrna", "splice_site", "expression", "ribosome_loading")
        input_file: Path to FASTA file with RNA sequences
        output_dir: Directory to save outputs
        use_mock: Use mock embeddings (faster, for testing)
        config_file: Optional config file path
        job_name: Optional name for the job

    Returns:
        Dictionary with job_id for tracking the classification job
    """
    script_path = "classify_rna_sequences.py"

    return job_manager.submit_job(
        script_path=script_path,
        args={
            "task": task,
            "input_file": input_file,
            "output_dir": output_dir,
            "use_mock": use_mock,
            "config_file": config_file
        },
        job_name=job_name or f"rna_classify_{task}_{Path(input_file).name}"
    )

@mcp.tool()
def submit_batch_rna_analysis(
    input_files: List[str],
    analysis_type: str = "all",
    output_dir: Optional[str] = None,
    use_mock: bool = False,
    job_name: Optional[str] = None
) -> dict:
    """
    Submit batch RNA analysis (embeddings + structure + classification) for multiple files.

    Processes multiple RNA sequence files with comprehensive analysis.
    Runs embeddings extraction, structure prediction, and classification for each file.

    Args:
        input_files: List of FASTA files to analyze
        analysis_type: Type of analysis - "embeddings", "structure", "classification", or "all"
        output_dir: Directory to save all outputs
        use_mock: Use mock models for faster processing (testing only; default False runs the real model)
        job_name: Optional name for the batch job

    Returns:
        Dictionary with job_id for tracking the batch analysis
    """
    script_path = "analyze_rna_batch.py"

    return job_manager.submit_job(
        script_path=script_path,
        args={
            "input_files": input_files,
            "analysis_type": analysis_type,
            "output_dir": output_dir,
            "use_mock": use_mock,
        },
        job_name=job_name or f"batch_rna_{len(input_files)}_files"
    )

# ==============================================================================
# Entry Point
# ==============================================================================

if __name__ == "__main__":
    logger.info("Starting RiNALMo MCP Server")
    mcp.run()
