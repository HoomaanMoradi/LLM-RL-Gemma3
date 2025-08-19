"""Data processing module for LLM-RL training pipeline.

This module handles the preprocessing and filtering of datasets for reinforcement
learning with language models. It provides functionality to load, filter, and
prepare datasets in a format suitable for training.

Key Features:
- Dataset loading from disk with error handling
- Filtering of datasets based on configurable criteria
- Support for multiple dataset formats
- Parallel processing for improved performance
- Comprehensive logging and progress tracking

Example:
    >>> processor = DataProcessing()
    >>> datasets = processor.load_datasets()
    >>> filtered = processor.filter_datasets(datasets)"""

import os
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union, Any

import pandas as pd
from datasets import Dataset, DatasetDict, load_from_disk

from .logger import get_logger

# Initialize logger
logger = get_logger(__name__)

class DataProcessing:
    """Handles dataset processing for LLM-RL training.
    
    This class provides methods to load, filter, and preprocess datasets
    for reinforcement learning with language models. It supports various
    dataset formats and includes utilities for data cleaning and validation.
    
    Attributes:
        base_dir: Project root directory
        input_dir: Directory containing input datasets
        output_dir: Directory for processed datasets
    """
    
    def __init__(self, input_dir: Optional[Union[str, Path]] = None, 
                 output_dir: Optional[Union[str, Path]] = None):
        """Initialize DataProcessing with input and output directories.
        
        Args:
            input_dir: Path to directory containing input datasets.
                     Defaults to 'artifacts/hf_datasets'.
            output_dir: Path to directory for saving processed datasets.
                      Defaults to 'artifacts/hf_datasets_processed'.
                      
        Note:
            Creates output directory if it doesn't exist.
        """
        self.base_dir = Path(__file__).parent.parent
        self.input_dir = input_dir or (self.base_dir / "artifacts" / "hf_datasets")
        self.output_dir = output_dir or (self.base_dir / "artifacts" / "hf_datasets_processed")
        
    def load_datasets(self) -> Dict[str, Dataset]:
        """Load datasets from the input directory.
        
        Scans the input directory for dataset folders and loads each dataset.
        Supports both single-file and directory-based dataset formats.
        
        Returns:
            Dict[str, Dataset]: Dictionary mapping dataset names to loaded datasets.
            
        Raises:
            FileNotFoundError: If input directory doesn't exist.
            RuntimeError: If no datasets are found or loading fails.
            
        Example:
            >>> processor = DataProcessing("data/raw")
            >>> datasets = processor.load_datasets()
            >>> print(f"Loaded {len(datasets)} datasets")
        """
        try:
            logger.info(f"Loading datasets from {self.input_dir}")
            
            if not self.input_dir.exists():
                raise FileNotFoundError(f"Input directory not found: {self.input_dir}")
                
            datasets = {}
            dataset_dirs = [d for d in self.input_dir.iterdir() if d.is_dir()]
            
            if not dataset_dirs:
                logger.warning(f"No dataset directories found in {self.input_dir}")
                return {}
            
            for dataset_dir in dataset_dirs:
                dataset_name = dataset_dir.name
                logger.debug(f"Loading dataset: {dataset_name}")
                
                try:
                    dataset = load_from_disk(str(dataset_dir))
                    datasets[dataset_name] = dataset
                    logger.info(f"Loaded dataset: {dataset_name} with {len(dataset)} splits")
                except Exception as e:
                    logger.error(f"Error loading dataset {dataset_name}: {str(e)}")
                    continue
                    
            return DatasetDict(datasets)
        except Exception as e:
            logger.error(f"Error in load_datasets: {str(e)}")
            raise
    
    def filter_factual_claims(self, datasets: DatasetDict) -> DatasetDict:
        """
        Filter datasets to keep only examples with factual claims.
        
        Args:
            datasets: Input datasets to filter.
            
        Returns:
            DatasetDict: Filtered datasets containing only examples with factual claims.
        """
        try:
            logger.info("Filtering datasets to keep only factual claims")
            filtered_datasets = {}
            
            for dataset_name, dataset in datasets.items():
                try:
                    # Check if the dataset has the required column
                    if 'train' in dataset and 'contains_factual_claim' in dataset['train'].column_names:
                        # Filter the dataset
                        filtered_train = dataset['train'].filter(
                            lambda x: x['contains_factual_claim'] is True,
                            desc=f"Filtering {dataset_name}"
                        )
                        
                        # Create a new dataset dict with the same structure
                        filtered_datasets[dataset_name] = DatasetDict({
                            'train': filtered_train
                        })
                        
                        logger.info(f"Filtered {dataset_name}: {len(dataset['train'])} -> {len(filtered_train)} examples")
                    else:
                        logger.warning(f"Dataset {dataset_name} doesn't have 'contains_factual_claim' column, skipping")
                        filtered_datasets[dataset_name] = dataset
                        
                except Exception as e:
                    logger.error(f"Error processing dataset {dataset_name}: {str(e)}")
                    filtered_datasets[dataset_name] = dataset
                    
            return DatasetDict(filtered_datasets)
        except Exception as e:
            logger.error(f"Error in filter_factual_claims: {str(e)}")
            raise
    
    def save_datasets(self, datasets: DatasetDict) -> None:
        """
        Save processed datasets to the output directory.
        
        Args:
            datasets: Datasets to save.
        """
        try:
            # Create output directory if it doesn't exist
            self.output_dir.mkdir(parents=True, exist_ok=True)
            
            for dataset_name, dataset in datasets.items():
                try:
                    dataset_output_dir = self.output_dir / dataset_name
                    dataset.save_to_disk(str(dataset_output_dir))
                    logger.info(f"Saved processed dataset to {dataset_output_dir}")
                except Exception as e:
                    logger.error(f"Error saving dataset {dataset_name}: {str(e)}")
                    continue
        except Exception as e:
            logger.error(f"Error in save_datasets: {str(e)}")
            raise
    
    def process(self) -> bool:
        """
        Process the datasets by loading, filtering, and saving them.
        
        Returns:
            bool: True if processing completed successfully, False otherwise.
        """
        try:
            logger.info("Starting data processing")
            
            # Load datasets
            datasets = self.load_datasets()
            if not datasets:
                logger.error("No datasets found to process")
                return False
                
            # Filter datasets
            filtered_datasets = self.filter_factual_claims(datasets)
            
            # Save processed datasets
            self.save_datasets(filtered_datasets)
            
            logger.info("Data processing completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error in process: {str(e)}")
            return False


def main():
    """Main function for command-line execution."""
    processor = DataProcessing()
    success = processor.process()
    return 0 if success else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
