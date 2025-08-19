"""Main entry point for the LLM-RL training pipeline.

This script orchestrates the complete training workflow, including:
1. Configuration loading and validation
2. Data ingestion and preprocessing
3. Model initialization
4. Training execution
5. Result logging and model saving

Usage:
    python -m pipeline.run [--config path/to/config.yaml]

Environment Variables:
    OPENAI_API_KEY: Required for Qwen reward model access
    WANDB_API_KEY: Optional for experiment tracking

Example:
    # Run with default config
    python -m pipeline.run
    
    # Run with custom config
    python -m pipeline.run --config config/custom_config.yaml
"""

import argparse
import logging
import os
import sys
from pathlib import Path

# Add project root to Python path for module imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Local imports
from src.config_reader import read_config
from src.data_ingestion import DataIngestion
from src.data_processing import DataProcessing
from src.training import main as training_main
from src.logger import get_logger

# Initialize logger
logger = get_logger(__name__)


def parse_arguments() -> argparse.Namespace:
    """Parse and validate command-line arguments.
    
    Returns:
        argparse.Namespace: Parsed command-line arguments with the following attributes:
            - config: Path to configuration file (default: config/config.yaml)
            
    Example:
        >>> args = parse_arguments()
        >>> print(f"Using config: {args.config}")
    """
    parser = argparse.ArgumentParser(
        description="LLM-RL Training Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="See config/config.yaml for all available parameters."
    )
    
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration YAML file"
    )
    
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging"
    )
    
    return parser.parse_args()

def setup_logging(debug: bool = False) -> None:
    """Configure logging for the application.

    Args:
        debug: If True, set log level to DEBUG

    Note:
        The main logging configuration is handled by src/logger.py which
        writes to logs/log_YYYY-MM-DD.log files. This function only
        adjusts log levels and suppresses noisy dependency logs.
    """
    # Set log level for debug mode
    if debug:
        logging.getLogger().setLevel(logging.DEBUG)
        # Also set file handler to DEBUG level if in debug mode
        for handler in logging.getLogger().handlers:
            if isinstance(handler, logging.FileHandler):
                handler.setLevel(logging.DEBUG)

    # Suppress noisy logs from dependencies
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("transformers").setLevel(logging.WARNING)
    logging.getLogger("transformers.generation.utils").setLevel(logging.ERROR)  # Suppress pad_token_id warnings


def main() -> int:
    """Main entry point for the training pipeline.
    
    Returns:
        int: Exit code (0 for success, non-zero for failure)
    """
    try:
        # Parse command-line arguments
        args = parse_arguments()
        
        # Configure logging
        setup_logging(debug=args.debug)
        logger.info("Starting LLM-RL training pipeline")
        
        # Load and validate configuration
        config_path = Path(args.config).resolve()
        logger.info(f"Loading configuration from: {config_path}")
        
        if not config_path.exists():
            logger.error(f"Configuration file not found: {config_path}")
            return 1
            
        config = read_config(config_path)
        
    except Exception as e:
        logger.error(f"Failed to initialize pipeline: {e}", exc_info=True)
        return 1

    try:
        # Stage 1: Data Ingestion
        # Downloads HF model repository and dataset, saves in native format
        print("\n" + "="*60)
        print("STAGE 1: DATA INGESTION")
        print("="*60)
        print("Downloading Hugging Face model and dataset assets...")
        data_ingestion = DataIngestion(config)
        data_ingestion.run()
        
        # Stage 2: Data Processing
        print("\n" + "="*60)
        print("STAGE 2: DATA PROCESSING")
        print("="*60)
        print("Processing datasets to filter factual claims...")
        data_processing = DataProcessing()
        if not data_processing.process():
            raise RuntimeError("Data processing failed")
            
        # Stage 3: Model Training
        print("\n" + "="*60)
        print("STAGE 3: MODEL TRAINING")
        print("="*60)
        training_main(config) # Call the main training function



    except Exception as e:
        print("\n" + "!"*60)
        print("PIPELINE EXECUTION FAILED")
        print("!"*60)
        print(f"Error: {str(e)}")
        print("Check logs for detailed error information.")
        raise


if __name__ == "__main__":
    sys.exit(main())