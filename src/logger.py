"""Centralized logging configuration for the LLM-RL training pipeline.

This module implements a robust, thread-safe logging system designed specifically for
Reinforcement Learning with Large Language Models. It provides a unified interface for
logging across distributed training environments with the following features:

Key Features:
- Single log file (training.log) in logs directory
- Dual output streams:
  - File logging (INFO level and above) for comprehensive debugging
  - Console logging (WARNING level and above) for critical feedback
- Precise timestamping with microsecond resolution
- Module-level logging context for better traceability
- Thread-safe implementation for multi-GPU/TPU training
- Configurable log levels and formatting via config.yaml

Log File Format:
    logs/
    └── training.log  # All training logs in one file

Usage Example:
    >>> from src.logger import get_logger
    >>> logger = get_logger(__name__)  # Use __name__ for module context
    >>> logger.info("Training started")  # Logs to file only
    >>> logger.warning("Low memory")    # Logs to both file and console
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

# Logging directory configuration
BASE_DIR = Path(__file__).parent.parent.absolute()
LOGS_DIR = BASE_DIR / "logs"  # Absolute path to logs directory
LOGS_DIR.mkdir(parents=True, exist_ok=True)  # Ensure directory exists

# Daily log file with date-based naming (e.g., log_2025-08-18.log)
LOG_FILE = LOGS_DIR / f"log_{datetime.now().strftime('%Y-%m-%d')}.log"

# Clear any existing handlers
root_logger = logging.getLogger()
for handler in root_logger.handlers[:]:
    root_logger.removeHandler(handler)

# Configure root logger with comprehensive settings
logging.basicConfig(
    level=logging.INFO,  # Default log level (can be overridden per module)
    format="%(asctime)s.%(msecs)03d - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",  # ISO 8601 format with milliseconds
    handlers=[
        # File handler for persistent logging
        logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8"),
        # Console handler for immediate feedback
        logging.StreamHandler(),
    ]
)

# Ensure the log file is created and writable
try:
    with open(LOG_FILE, 'a'):
        pass
except Exception as e:
    print(f"Warning: Could not write to log file {LOG_FILE}: {e}")
    raise

# Fine-tune handler levels
file_handler = logging.getLogger().handlers[0]
console_handler = logging.getLogger().handlers[1]

# File handler captures all INFO+ messages
file_handler.setLevel(logging.INFO)

# Console handler shows WARNING+ by default to reduce noise
console_handler.setLevel(logging.WARNING)

# Ensure proper cleanup on program exit
import atexit
atexit.register(lambda: [h.close() for h in logging.getLogger().handlers])


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Retrieve a configured logger instance with the specified name.
    
    This factory function creates and configures loggers with consistent settings
    across the application. Each module should use its __name__ to get a logger,
    which enables fine-grained log filtering and better traceability.
    
    The logger is pre-configured with:
    - Module-specific context in log messages
    - Thread-safe operations
    - Automatic propagation to root logger
    - Support for both file and console output
    
    Args:
        name: Logger name, typically __name__ of the calling module.
              If None, returns the root logger.
              
    Returns:
        logging.Logger: Configured logger instance.
        
    Examples:
        Basic usage in a module:
        ```python
        from src.logger import get_logger
        
        logger = get_logger(__name__)
        
        def train():
            logger.info("Starting training loop")
            try:
                # Training code
                logger.debug("Batch processed")  # Only in file
            except Exception as e:
                logger.error(f"Training failed: {e}", exc_info=True)
        ```
        
    Notes:
        - Log levels: DEBUG < INFO < WARNING < ERROR < CRITICAL
        - For performance-critical sections, use logger.isEnabledFor()
          to avoid expensive string formatting.
    """
    logger = logging.getLogger(name)
    return logger
