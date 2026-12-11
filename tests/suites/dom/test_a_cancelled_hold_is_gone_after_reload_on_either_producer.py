"""Cancel is durable across reload on both capture producers (owner, 2026-11-23).

`test_voice_hold_survives_being_killed.py` checks an abandoned hold on the default producer
only. A hold that reached device storage and is then cancelled must leave nothing on the
device and nothing to send after a restart, whichever producer recorded it.
"""

from __future__ import annotations

import pytest

from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness, use_capture_kind
from tests.suites.dom.test_voice_hold_survives_being_killed import (
    _CARDS,  # pyright: ignore[reportPrivateUsage]
    _audio_turns,  # pyright: ignore[reportPrivateUsage]
    _begin_hold,  # pyright: ignore[reportPrivateUsage]
    _end_hold,  # pyright: ignore[reportPrivateUsage]
    _live,  # pyright: ignore[reportPrivateUsage]
    _restart_and_reconnect,  # pyright: ignore[reportPrivateUsage]
    _stored_partials,  # pyright: ignore[reportPrivateUsage]
    _wait_for_partial,  # pyright: ignore[reportPrivateUsage]
    _wait_for_partial_count,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_a_cancelled_hold_leaves_nothing_after_a_restart(app: AppHarness, kind: str) -> None:
    """Observation window: from the cancel through the restart and 200 ms after it."""
    use_capture_kind(app, kind)
    _live(app)
    _begin_hold(app)
    _wait_for_partial(app)

    _end_hold(app, cancelled=True)
    _wait_for_partial_count(app, 0)
    _restart_and_reconnect(app)
    app.page.wait_for_timeout(200)  # nothing may come back in this window

    assert _stored_partials(app) == [], "the cancelled hold was still stored after the restart"
    assert app.page.locator(_CARDS).count() == 0, "the cancelled hold came back as an unsent draft"
    assert _audio_turns(app) == [], "the cancelled hold was sent after the restart"
