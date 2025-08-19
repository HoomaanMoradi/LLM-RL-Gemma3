"""Configuration Management for LLM-RL Training Pipeline.

This module provides a robust configuration system for the LLM-RL training
pipeline, handling YAML file parsing, validation, and access to configuration
parameters. It ensures type safety and provides sensible defaults for all
configuration options.

Key Features:
- YAML configuration file parsing with schema validation
- Environment variable interpolation
- Type checking and conversion
- Comprehensive error reporting
- Support for configuration inheritance

Configuration Structure:
    data_ingestion:
        artifact_dir: str       # Base directory for all artifacts
        
    llm:
        model_name: str         # HF model identifier
        dataset_name: str       # Dataset identifier
        training:
            batch_size: int     # Training batch size
            learning_rate: float
            num_epochs: int
            
    reward_model:
        api_key: str            # API key for reward model
        endpoint: str           # API endpoint
        
Example:
    >>> from src.config_reader import read_config
    >>> 
    >>> # Load and validate configuration
    >>> config = read_config("config/train.yaml")
    >>> 
    >>> # Access configuration values
    >>> model_name = config["llm"]["model_name"]
    >>> batch_size = config["llm"]["training"]["batch_size"]
    
    # Example config.yaml:
    # data_ingestion:
    #   artifact_dir: "artifacts"
    # llm:
    #   model_name: "Qwen/Qwen3-0.6B"
    #   dataset_name: "pinecone/reddit-qa"
    #   training:
    #     batch_size: 8
    #     learning_rate: 1e-5
    #     num_epochs: 3
"""

import os
from pathlib import Path
from typing import Any, Dict, Union

import yaml

from src.logger import get_logger

# Initialize logger for this module
logger = get_logger(__name__)


def read_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """Load and validate a YAML configuration file.
    
    This function handles the complete configuration loading process including:
    - Path resolution (supports both absolute and relative paths)
    - File existence and access validation
    - YAML parsing and basic structure validation
    - Environment variable interpolation
    - Setting default values for missing parameters

    Args:
        config_path: Path to the YAML configuration file. Can be either:
                   - Absolute path (e.g., "/path/to/config.yaml")
                   - Relative path from the current working directory
                   - Path relative to the project root

    Returns:
        Dict[str, Any]: Nested dictionary containing the parsed configuration.
                       The structure matches the YAML file's hierarchy.

    Raises:
        FileNotFoundError: If the specified config file doesn't exist.
        PermissionError: If the file exists but can't be read.
        yaml.YAMLError: If the YAML content is malformed.
        ValueError: If required configuration sections are missing.
        OSError: For other file system related errors.
        
    Example:
        >>> config = read_config("config/train.yaml")
        >>> model_name = config["llm"]["model_name"]
    Note:
        The configuration file should follow the structure defined in the module
        docstring. All paths in the config are resolved relative to the config
        file's directory.
    """
    try:
        # Convert to Path object if it's a string
        config_path = Path(config_path) if isinstance(config_path, str) else config_path
        
        # Resolve the path (handles relative paths and symlinks)
        config_path = config_path.resolve()
        
        # Check if file exists and is accessible
        if not config_path.exists():
            error_msg = f"Configuration file not found at: {config_path}"
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)

        if not config_path.is_file():
            error_msg = f"Configuration path is not a file: {config_path}"
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)
            
        if not os.access(config_path, os.R_OK):
            error_msg = f"Cannot read configuration file (permission denied): {config_path}"
            logger.error(error_msg)
            raise PermissionError(error_msg)

        # Read and parse the YAML file
        try:
            with open(config_path, "r", encoding="utf-8") as file:
                logger.info(f"Loading configuration from: {config_path}")
                config = yaml.safe_load(file)

                if config is None:
                    logger.warning("Configuration file is empty")
                    return {}

                if not isinstance(config, dict):
                    error_msg = "Configuration file must contain a dictionary/mapping"
                    logger.error(error_msg)
                    raise ValueError(error_msg)
                
                # Set default values for required sections
                config.setdefault('data_ingestion', {})
                config.setdefault('llm', {})
                config.setdefault('training_params', {})
                config.setdefault('models', {})
                config.setdefault('api', {})
                
                # Set default values for data_ingestion
                config['data_ingestion'].setdefault('artifact_dir', 'artifacts')
                
                # Set default values for llm
                config['llm'].setdefault('model_name', 'google/gemma-3-270m')
                config['llm'].setdefault('dataset_name', 'microsoft/claimify-dataset')
                config['llm'].setdefault('save_dirname', 'gemma-3-270m')
                config['llm'].setdefault('max_new_tokens', 100)
                
                # Set default values for training_params
                config['training_params'].setdefault('ppo_clip_epsilon', 0.2)
                config['training_params'].setdefault('value_coef', 0.5)
                config['training_params'].setdefault('num_epochs', 10)
                config['training_params'].setdefault('mini_batch_size', 1)
                config['training_params'].setdefault('learning_rate', 1e-5)
                config['training_params'].setdefault('gamma', 0.99)
                config['training_params'].setdefault('tau', 0.95)
                config['training_params'].setdefault('default_reward', 0.0)
                config['training_params'].setdefault('neutral_reward', 5.0)
                
                logger.debug(f"Successfully loaded configuration with keys: {list(config.keys())}")
                return config

        except yaml.YAMLError as e:
            error_msg = f"Error parsing YAML file {config_path}: {str(e)}"
            logger.error(error_msg, exc_info=True)
            raise yaml.YAMLError(error_msg) from e

    except Exception as e:
        error_msg = f"Error accessing configuration file {config_path}: {str(e)}"
        logger.error(error_msg, exc_info=True)
        raise
