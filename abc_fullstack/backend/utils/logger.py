"""
utils/logger.py
===============
Centralized logging setup for the project.
"""
import logging
import sys
import os
from datetime import datetime
from config.settings import LOGGING, EXPERIMENT


def setup_logger(name: str = "abc_cloud") -> logging.Logger:
    """Configure and return the root project logger."""
    os.makedirs(EXPERIMENT["LOGS_DIR"], exist_ok=True)

    level = getattr(logging, LOGGING["LEVEL"], logging.INFO)
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if logger.handlers:
        return logger  # Already configured

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s",
        datefmt="%H:%M:%S"
    )

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    if LOGGING["LOG_TO_FILE"]:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = os.path.join(EXPERIMENT["LOGS_DIR"], f"abc_{timestamp}.log")
        fh = logging.FileHandler(log_path)
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger
