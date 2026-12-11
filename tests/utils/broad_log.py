"""Capturing the `therapy.broad` logger without leaving it broken afterwards.

Lives here rather than in `tests/conftest.py` because nine test modules use it, and
importing a name out of a conftest gives the importer a second module object for the
same file -- pytest has already loaded it under its own name -- along with a second
copy of everything in it.
"""

from __future__ import annotations

import io
import logging
from collections.abc import Generator
from contextlib import contextmanager

__all__ = ["capture_broad_log"]


@contextmanager
def capture_broad_log(level: int = logging.INFO) -> Generator[io.StringIO]:
    """`therapy.broad` records as JSON lines, with the logger put back after.

    Restoring `propagate` is the whole point. Five suites had grown their own
    copy of this setup; every one of them set `propagate = False` and none put
    it back, so from the first such test onward `emit_event()` no longer
    reached the root logger for the rest of the process. Nothing depended on
    that until the OTLP log handler did, at which point three tests
    failed in a full run and passed in isolation.
    """
    from therapy.observability.logging import BROAD_LOGGER_NAME, BroadJsonFormatter

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(
        BroadJsonFormatter(service_version="0.1.0", environment="test")
    )
    logger = logging.getLogger(BROAD_LOGGER_NAME)
    handlers, previous_level, propagate = (
        logger.handlers,
        logger.level,
        logger.propagate,
    )
    logger.handlers = [handler]
    logger.setLevel(level)
    logger.propagate = False
    try:
        yield stream
    finally:
        logger.handlers, logger.propagate = handlers, propagate
        logger.setLevel(previous_level)
