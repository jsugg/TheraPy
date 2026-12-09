"""Accounts required, in a test process whose app was imported with them off."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

import pytest


@contextmanager
def accounts_required(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """What ``THERAPY_AUTH=required`` at process start gives, undone afterwards."""
    from therapy.server import app as app_mod

    monkeypatch.setenv("THERAPY_AUTH", "required")
    restore = app_mod.install_accounts()
    try:
        yield
    finally:
        restore()
