# LLM-PPO: Fine-tuning Gemma with Reinforcement Learning

A Python framework for fine-tuning large language models (LLMs) using Proximal Policy Optimization (PPO). This project focuses on improving model performance through reinforcement learning (RL) techniques, specifically designed for the Gemma-3-270M model.

## Overview

This project implements a complete pipeline for fine-tuning the Gemma-3-270M model using PPO, with the following key components:
- **Base Model**: Gemma-3-270M as the base language model
- **Reward Model**: qwen3-235b-a22b via NVIDIA's API for reward calculation
- **Dataset**: Utilizes the Microsoft Claimify dataset for training and evaluation

### Dataset

The project uses the Microsoft Claimify dataset, which consists of:
- Claims and their corresponding evidence
- Multiple perspectives on various topics
- Annotated data for training and evaluation

The dataset is automatically downloaded and processed during the first run, with the following structure:
- Raw data is stored in `artifacts/hf_datasets/microsoft__claimify-dataset/`
- Processed data is stored in `artifacts/hf_datasets_processed/microsoft__claimify-dataset/`

### Reward Model

The project uses qwen3-235b-a22b via NVIDIA's API for reward calculation during PPO training. The reward model evaluates generated text based on various criteria defined in the configuration, including:

- Text quality and coherence
- Relevance to the input prompt
- Specific criteria defined in the configuration

The reward model can be configured with parameters like temperature, top-p sampling, and token limits to control the generation and evaluation process.

## Features

- **Reinforcement Learning**: Implements PPO for fine-tuning LLMs
- **Model Support**: Currently supports Gemma-3-270M model
- **Reward Modeling**: Uses Qwen3-235b-a22b model via NVIDIA API for reward calculation
- **Data Processing**: Tools for dataset preparation and preprocessing
- **Modular Design**: Clean separation of concerns with dedicated modules for data, training, and utilities

## Prerequisites

- Python 3.10+
- CUDA-compatible GPU (recommended for training)
- Hugging Face account (for model access)
- OpenAI API key (for reward modeling)

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/HoomaanMoradi/LLM-RL-Gemma3.git
   cd LLM-RL-Gemma3
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. Install package:
   ```bash
   pip install -e .
   ```

## Configuration

Edit the `config/config.yaml` file to set up your OpenAI API key, training parameters, model paths, and experiment settings. Key configurations include:

- Model architecture settings
- Training hyperparameters
- Dataset paths
- Logging and experiment tracking
- Hardware acceleration settings


### Training

To start training with default configuration:

```bash
python -m pipeline.run
```

## Project Structure

```
LLM-PPO/
├── artifacts/                  # Model checkpoints and datasets
│   ├── hf_datasets/           # Raw datasets (e.g., microsoft/claimify-dataset)
│   ├── hf_datasets_processed/  # Processed and tokenized datasets
│   └── hf_models/             # Pretrained models (e.g., gemma-3-270m)
├── config/                    # Configuration files
│   └── config.yaml            # Main configuration for training and evaluation
├── pipeline/                  # Main pipeline code
│   ├── __init__.py
│   └── run.py                 # Training pipeline entry point
├── logs/                      # Training logs
│   └── log_YYYY-MM-DD.log     # Log files with timestamps
├── src/                       # Source code
│   ├── __init__.py            # Package initialization
│   ├── config_reader.py       # Configuration management
│   ├── data_ingestion.py      # Data loading utilities
│   ├── data_processing.py     # Data preprocessing and tokenization
│   ├── training.py            # PPO training implementation
│   └── logger.py              # Logging utilities
├── requirements.txt           # Project dependencies
├── dev-requirements.txt       # Development dependencies
├── pyproject.toml            # Build system configuration
└── setup.py                   # Package configuration
```


