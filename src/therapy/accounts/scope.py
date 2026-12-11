"""The account a request acts for, and services built once per account."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from therapy.accounts.catalog import SignedIn, catalog_for
from therapy.voice.fence import DEFAULT_ACCOUNT_ID

current_account: ContextVar[SignedIn | None] = ContextVar(
    "current_account", default=None
)


def auth_required() -> bool:
    """``THERAPY_AUTH=required`` puts every route behind an account."""
    value = os.getenv("THERAPY_AUTH", "legacy")
    mode = value.strip().lower()
    if mode not in {"", "legacy", "required"}:
        raise SystemExit(
            f"Invalid THERAPY_AUTH={ascii(value)}. Use empty, legacy, or required."
        )
    return mode == "required"


def current_data_dir() -> Path | None:
    """The data root of the account in scope; ``None`` is the legacy root.

    Code outside a request (lifespan, scheduler, voice workers) has no
    account in scope and keeps reading the legacy root, as before accounts.
    """
    account = current_account.get()
    return None if account is None else account.data_dir


def voice_data_dir(account_id: str) -> Path | None:
    """The data root voice work for ``account_id`` reads and writes; ``None`` is the owner's.

    Voice knows the owner only as ``DEFAULT_ACCOUNT_ID``: any other id that the
    catalog does not place in a root of its own, or that is disabled or marked
    for erase, raises ``KeyError``.
    """
    if account_id == DEFAULT_ACCOUNT_ID:
        return None
    root = catalog_for().active_account_root(account_id)
    if root is None:
        raise KeyError(account_id)
    return root


@contextmanager
def acting_for(account_id: str, data_dir: Path | None) -> Generator[None]:
    """Background work (scheduler, catch-up) done for one account's data."""
    token = current_account.set(
        SignedIn(
            account_id=account_id,
            session_id="background",
            data_dir=data_dir,
            is_owner=data_dir is None,
        )
    )
    try:
        yield
    finally:
        current_account.reset(token)


_SERVICES: list[PerAccount[Any]] = []


class PerAccount[T]:
    """A zero-argument service accessor that builds one instance per data root."""

    def __init__(self, build: Callable[[Path | None], T]) -> None:
        self._build = build
        self._instances: dict[Path | None, T] = {}
        self._building: dict[Path | None, threading.Lock] = {}
        self._guard = threading.Lock()
        self.__doc__ = build.__doc__
        self.__name__ = build.__name__

    def __call__(self) -> T:
        root = current_data_dir()
        instance = self._instances.get(root)
        if instance is not None:
            return instance
        with self._guard:
            building = self._building.setdefault(root, threading.Lock())
        with building:
            instance = self._instances.get(root)
            if instance is None:
                instance = self._instances[root] = self._build(root)
        return instance

    def cache_clear(self) -> None:
        self._instances.clear()

    def forget(self, root: Path | None) -> None:
        self._instances.pop(root, None)


def per_account[T](build: Callable[[Path | None], T]) -> PerAccount[T]:
    service = PerAccount(build)
    _SERVICES.append(service)
    return service


def forget_root(root: Path) -> None:
    """Drop every service built for a removed account's data root."""
    for service in _SERVICES:
        service.forget(root)
