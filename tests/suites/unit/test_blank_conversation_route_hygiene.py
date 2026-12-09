"""Unit tests verifying the blank-conversation race test unregisters its route."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import pytest
from playwright.sync_api import Page

from tests.suites.e2e import (
    test_asking_for_a_blank_conversation_beats_the_one_still_arriving as mod,
)


class _FakePage:
    def __init__(self) -> None:
        self.routes: list[tuple[str, Callable[..., Any]]] = []

    def route(self, pattern: str, handler: Callable[..., Any]) -> None:
        self.routes.append((pattern, handler))

    def unroute(
        self, pattern: str, handler: Callable[..., Any] | None = None
    ) -> None:
        self.routes = [
            (p, h)
            for p, h in self.routes
            if not (p == pattern and (handler is None or h is handler))
        ]


def test_hold_resumable_probe_unroutes_after_release() -> None:
    page = _FakePage()
    with mod._hold_resumable_probe(cast(Page, page)) as held:  # pyright: ignore[reportPrivateUsage]
        assert len(page.routes) == 1
        pattern, handler = page.routes[0]
        assert pattern == "**/api/resumable"
        handler("first-route")
        assert held == ["first-route"]

    assert page.routes == [], "stale **/api/resumable route leaked past the hold window"


def test_hold_resumable_probe_unroutes_on_exception() -> None:
    page = _FakePage()

    def _enter_and_fail() -> None:
        with mod._hold_resumable_probe(cast(Page, page)):  # pyright: ignore[reportPrivateUsage]
            assert len(page.routes) == 1
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        _enter_and_fail()

    assert page.routes == [], "stale **/api/resumable route leaked on exception"
