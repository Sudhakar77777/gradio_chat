from __future__ import annotations

import functools
import json
import logging
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger("gradio_chat")


def timeit(func=None, *, log_level: int = logging.INFO):
    """Decorator that logs execution duration of the wrapped function."""

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            started = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - started
                logger.log(
                    log_level,
                    "%s completed in %.3fs",
                    fn.__qualname__,
                    elapsed,
                )

        return wrapper

    if func is None:
        return decorator

    return decorator(func)


def read_json(path: Path, default: Any) -> Any:
    """Read and parse a JSON file safely, returning `default` on missing or invalid files."""
    try:
        if not path.exists():
            logger.warning("JSON file not found: %s", path)
            return default

        return json.loads(path.read_text(encoding="utf-8"))

    except (json.JSONDecodeError, OSError):
        logger.exception("Failed to read JSON file: %s", path)
        return default


def resolve_file_path(file_data: Any) -> str | None:
    """Extract a local file path string from Gradio's file representations."""
    if isinstance(file_data, str):
        return file_data

    if isinstance(file_data, dict):
        return file_data.get("path") or file_data.get("name")

    return getattr(file_data, "path", None)
