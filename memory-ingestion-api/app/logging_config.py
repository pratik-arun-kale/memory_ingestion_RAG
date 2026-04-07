from __future__ import annotations

import logging
import sys

from pythonjsonlogger import jsonlogger


def configure_logging(log_level: str = "INFO") -> None:
    """
    Set up structured JSON logging for the application.
    All log records will be emitted as single-line JSON objects,
    making them easy to parse by log aggregators (Datadog, CloudWatch, etc.).
    """
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level.upper())

    # Remove any pre-existing handlers (e.g. from uvicorn)
    root_logger.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    formatter = jsonlogger.JsonFormatter(
        fmt="%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        rename_fields={"asctime": "timestamp", "levelname": "level", "name": "logger"},
    )
    handler.setFormatter(formatter)
    root_logger.addHandler(handler)

    # Suppress noisy third-party loggers
    for noisy in ("uvicorn.access", "chromadb", "sentence_transformers", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
