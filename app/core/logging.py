import logging
import sys
from typing import Any

from app.config import get_settings


def setup_logging() -> None:
    settings = get_settings()
    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)

    logging.basicConfig(
        level=log_level,
        format='{"time":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","message":"%(message)s"}',
        datefmt="%Y-%m-%dT%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


class LogContext:
    """Simple structured log context helper."""

    def __init__(self, logger: logging.Logger, **context: Any):
        self.logger = logger
        self.context = context

    def info(self, message: str, **extra: Any) -> None:
        payload = {**self.context, **extra}
        suffix = " ".join(f"{k}={v}" for k, v in payload.items())
        self.logger.info(f"{message} | {suffix}" if suffix else message)

    def error(self, message: str, **extra: Any) -> None:
        payload = {**self.context, **extra}
        suffix = " ".join(f"{k}={v}" for k, v in payload.items())
        self.logger.error(f"{message} | {suffix}" if suffix else message)

    def warning(self, message: str, **extra: Any) -> None:
        payload = {**self.context, **extra}
        suffix = " ".join(f"{k}={v}" for k, v in payload.items())
        self.logger.warning(f"{message} | {suffix}" if suffix else message)
