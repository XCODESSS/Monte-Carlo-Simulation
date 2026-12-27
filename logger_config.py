"""
Logging Configuration
Provides consistent logging across Monte Carlo simulator modules.
"""


# IMPORTS

import logging
import sys
from datetime import datetime
from pathlib import Path


# LOGGER SETUP FUNCTION

def setup_logger(name, log_dir="logs"):
    """
    Set up logger with file and console handlers.
    
    Args:
        name: Logger name (usually __name__ from calling module)
        log_dir: Directory to store log files
    
    Returns:
        Configured logger instance
    """
    # ── Create logs directory
    Path(log_dir).mkdir(exist_ok=True)
    
    # ── Initialize logger
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # Avoid duplicate handlers
    if logger.handlers:
        return logger
    
    # ── File handler (detailed logs)
    log_filename = f"monte_carlo_{datetime.now().strftime('%Y%m%d')}.log"
    file_handler = logging.FileHandler(Path(log_dir) / log_filename, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter(
        "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_formatter)
    
    # ── Console handler (warnings/errors only)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.WARNING)
    console_formatter = logging.Formatter("%(levelname)s: %(message)s")
    console_handler.setFormatter(console_formatter)
    
    # ── Add handlers
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger