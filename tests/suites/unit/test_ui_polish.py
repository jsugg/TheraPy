"""Run browser-free regressions against the shipped UI modules."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.utils.node_contract import check_node_tests

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("suite", ["sessions", "offline-shell"])
def test_ui_polish(suite: str) -> None:
    runner = Path(__file__).with_name(f"ui-{suite}.test.cjs")
    if suite == "sessions":
        check_node_tests(
            runner, 9, cwd=runner.parents[3],
            required=(
                *(f"{locale}: one intake is a voice message" for locale in ("en", "es", "pt")),
                *(f"{locale}: multiple intakes are counted" for locale in ("en", "es", "pt")),
                "older response without intake counts",
                "empty session",
                "settled transcript",
            ),
        )
    else:
        check_node_tests(
            runner, 61, cwd=runner.parents[3],
            required=(
                "a phone can install the whole shell over a 384 kbit/s link without expiring queued assets",
                "a failed update drops its partial cache without touching the installed release",
                "the voice outbox stays pending from an upload through retry backoff",
                "an installed launch paints from its verified styles before the network responds",
                "a cold check-in opens before either reporting request finishes",
                "a legacy home tab needs a new document for the startup-only Memories route",
            ),
        )
