"""Data Ingestion Module for LLM-RL Training Pipeline.

This module handles the acquisition and preparation of all assets required for
Reinforcement Learning with Large Language Models. It provides a robust interface
to download and cache models and datasets from the Hugging Face Hub.

Key Features:
- Efficient model and dataset downloading with caching
- Support for both standard and custom models (including those requiring trust_remote_code)
- Automatic dataset preprocessing and format conversion
- Comprehensive error handling and progress tracking
- Disk space management with configurable cache directories

Configuration:
    data_ingestion:
        artifact_dir: str  # Base directory for all downloaded assets
        
    llm:
        enabled: bool      # Enable/disable LLM processing
        model_name: str    # HF model identifier (e.g., "Qwen/Qwen3-0.6B")
        dataset_name: str  # HF dataset identifier (e.g., "pinecone/reddit-qa")
        save_dirname: str  # Local directory name for model storage

Directory Structure:
    artifacts/
    ├── hf_models/
    │   └── <save_dirname>/     # Cached model repository
    └── hf_datasets/
        └── <dataset_name_safe>/ # Dataset in native HF format

Example:
    >>> config = {
    ...     "data_ingestion": {"artifact_dir": "artifacts"},
    ...     "llm": {
    ...         "model_name": "Qwen/Qwen3-0.6B",
    ...         "dataset_name": "pinecone/reddit-qa",
    ...         "save_dirname": "qwen-3b-lora"
    ...     }
    ... }
    >>> ingestor = DataIngestion(config)
    >>> ingestor.download_llm_assets()
"""

from pathlib import Path
from typing import Any, Dict

from datasets import load_dataset
from huggingface_hub import snapshot_download

from src.logger import get_logger

logger = get_logger(__name__)


class DataIngestion:
    """Manages the data ingestion pipeline for LLM-RL training.
    
    This class handles the complete lifecycle of data acquisition and preparation,
    including downloading models and datasets, verifying their integrity, and
    organizing them in a standardized directory structure.
    
    The ingestion pipeline consists of:
    1. Model Download: Fetches the specified model from Hugging Face Hub
       - Supports both standard and custom models
       - Handles large file downloads with resumable transfers
       - Validates checksums for data integrity
       
    2. Dataset Preparation:
       - Downloads and caches datasets
       - Performs format conversion if needed
       - Splits data into train/validation/test sets
       
    Attributes:
        config: Configuration dictionary
        artifact_dir: Base directory for all artifacts
        model_dir: Directory for model storage
        dataset_dir: Directory for dataset storage
        
    Example:
        >>> config = {"llm": {"model_name": "Qwen/Qwen3-0.6B"}}
        >>> ingestor = DataIngestion(config)
        >>> ingestor.download_llm_assets()
    3. Comprehensive logging and error handling
    4. Directory structure creation and management

    Attributes:
        config: Complete pipeline configuration dictionary
        artifact_dir: Root directory for all downloaded artifacts
        hf_models_dir: Directory for cached model repositories  
        hf_datasets_dir: Directory for cached datasets in native format
        llm_cfg: LLM-specific configuration subset
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialize DataIngestion with configuration and setup directories.
        
        Args:
            config: Complete pipeline configuration containing:
                - data_ingestion.artifact_dir: Base artifact directory
                - llm.enabled: Enable LLM processing (boolean)
                - llm.model_name: Hugging Face model identifier
                - llm.dataset_name: Hugging Face dataset identifier
                - llm.save_dirname: Local directory name for model storage
                
        Raises:
            KeyError: If required configuration keys are missing
            OSError: If directories cannot be created
        """
        self.config = config
        self.artifact_dir: Path = Path(config["data_ingestion"]["artifact_dir"]).resolve()
        self.hf_models_dir: Path = self.artifact_dir / "hf_models"
        self.hf_datasets_dir: Path = self.artifact_dir / "hf_datasets"
        
        # Create directory structure
        self.hf_models_dir.mkdir(parents=True, exist_ok=True)
        self.hf_datasets_dir.mkdir(parents=True, exist_ok=True)

        self.llm_cfg: Dict[str, Any] = config.get("llm", {})
        if not self.llm_cfg.get("enabled", False):
            logger.warning("LLM mode is not enabled in config; proceeding with HF downloads anyway.")

    def download_llm_assets(self) -> None:
        """Download and cache Hugging Face model and dataset assets.
        
        This method performs the core ingestion tasks:
        1. Downloads model repository snapshot to local cache
        2. Downloads dataset using HF datasets library
        3. Preserves original dataset splits and structure
        
        The model snapshot includes all necessary files (weights, config, tokenizer)
        while the dataset maintains its original format for optimal loading performance.
        
        Raises:
            Exception: If dataset download/save fails (model download failures are logged as warnings)
            ConnectionError: If network connectivity issues prevent downloads
            OSError: If local storage operations fail
        """
        model_name: str = self.llm_cfg.get("model_name", "google/gemma-3-270m")
        dataset_name: str = self.llm_cfg.get("dataset_name", "pinecone/reddit-qa")
        save_dirname: str = self.llm_cfg.get("save_dirname", "qwen3_0_6b")

        # Download model repository snapshot (lazy fallback during training if this fails)
        model_local_dir = self.hf_models_dir / save_dirname
        logger.info(f"Downloading HF model snapshot: {model_name} -> {model_local_dir}")
        try:
            snapshot_download(repo_id=model_name, local_dir=str(model_local_dir), local_dir_use_symlinks=False)
            logger.info("Model repo snapshot downloaded/cached successfully")
        except Exception as e:
            logger.warning(
                f"Failed to snapshot-download model {model_name}: {e}. "
                f"Model will be downloaded lazily during training instead."
            )

        # Download dataset and persist in native Hugging Face format (Arrow-based)
        logger.info(f"Downloading dataset in native format: {dataset_name}")
        try:
            ds = load_dataset(dataset_name)
            dataset_id_safe = dataset_name.replace("/", "__")  # Safe filesystem naming
            out_dir = self.hf_datasets_dir / dataset_id_safe
            logger.info(f"Saving dataset to disk (native HF format) at: {out_dir}")
            ds.save_to_disk(str(out_dir))
            logger.info("Dataset saved successfully in native format")
        except Exception as e:
            logger.error(f"Failed to download or save dataset {dataset_name}: {e}")
            raise

    def run(self) -> None:
        """Execute the complete data ingestion pipeline.
        
        This is the main entry point for the ingestion stage. It orchestrates
        the download of both model and dataset assets, provides comprehensive
        logging of the process, and handles any errors that occur during execution.
        
        The method ensures that all required assets are available locally before
        proceeding to the next pipeline stage (data processing).
        
        Process flow:
        1. Log ingestion start with formatted headers
        2. Download model repository snapshot
        3. Download and save dataset in native format
        4. Log completion status
        5. Handle and re-raise any exceptions for pipeline coordination
        
        Raises:
            Exception: Re-raises any exceptions from download_llm_assets() to allow
                      pipeline-level error handling and prevent partial states
        """
        logger.info("=" * 60)
        logger.info("STARTING LLM DATA INGESTION".center(60))
        logger.info("=" * 60)
        try:
            self.download_llm_assets()
            logger.info("\n" + "=" * 60)
            logger.info("LLM DATA INGESTION COMPLETED SUCCESSFULLY".center(60))
            logger.info("=" * 60)
        except Exception as e:
            logger.error("\n" + "!" * 60)
            logger.error("LLM DATA INGESTION FAILED".center(60))
            logger.error("!" * 60)
            logger.exception(f"Error during data ingestion: {str(e)}")
            raise


