"""Logging configuration module for PitGraph AI.

This module provides centralized logging configuration with support
for console and file output, structured formatting, and log levels.
"""

import logging
import os
from pathlib import Path
from typing import Optional

from config import settings


def setup_logging(
    level: Optional[str] = None,
    log_file: Optional[str] = None,
    force: bool = False
) -> None:
    """Configure application logging.
    
    Sets up logging with both console and file handlers (if log_file is provided).
    Uses settings from config module by default.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
               Defaults to settings.log_level
        log_file: Path to log file. Defaults to settings.log_file.
                  Set to None to disable file logging.
        force: If True, remove existing handlers before configuring
        
    Example:
        >>> setup_logging(level="DEBUG", log_file="logs/debug.log")
        >>> logger = logging.getLogger(__name__)
        >>> logger.info("Application started")
    """
    # Use settings defaults if not provided
    level = level or settings.log_level
    log_file = log_file if log_file is not None else settings.log_file
    
    # Convert level string to logging constant
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    
    # Create handlers list
    handlers = []
    
    # Console handler (always enabled)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(numeric_level)
    console_formatter = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    console_handler.setFormatter(console_formatter)
    handlers.append(console_handler)
    
    # File handler (if log_file is specified)
    if log_file:
        # Create log directory if it doesn't exist
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_formatter = logging.Formatter(
            fmt="%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        file_handler.setFormatter(file_formatter)
        handlers.append(file_handler)
    
    # Configure root logger
    logging.basicConfig(
        level=numeric_level,
        handlers=handlers,
        force=force
    )
    
    # Log configuration info
    logger = logging.getLogger(__name__)
    logger.info(f"Logging configured: level={level}, file={log_file}")
    
    # Set third-party library log levels to reduce noise
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("neo4j").setLevel(logging.WARNING)
    logging.getLogger("graphdatascience").setLevel(logging.INFO)


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance for a specific module.
    
    Args:
        name: Logger name (typically __name__ of the module)
        
    Returns:
        Logger instance
        
    Example:
        >>> logger = get_logger(__name__)
        >>> logger.info("Processing data...")
    """
    return logging.getLogger(name)


class LoggerContext:
    """Context manager for temporary logging configuration changes.
    
    Example:
        >>> with LoggerContext(level="DEBUG"):
        ...     logger.debug("This will be logged")
    """
    
    def __init__(self, level: Optional[str] = None, logger_name: Optional[str] = None):
        """Initialize logger context.
        
        Args:
            level: Temporary logging level
            logger_name: Specific logger to modify (None for root logger)
        """
        self.level = level
        self.logger_name = logger_name
        self.original_level = None
        
    def __enter__(self):
        """Enter context and set temporary log level."""
        logger = logging.getLogger(self.logger_name)
        self.original_level = logger.level
        
        if self.level:
            numeric_level = getattr(logging, self.level.upper(), logging.INFO)
            logger.setLevel(numeric_level)
        
        return logger
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context and restore original log level."""
        if self.original_level is not None:
            logger = logging.getLogger(self.logger_name)
            logger.setLevel(self.original_level)


# Initialize logging on module import
setup_logging()
