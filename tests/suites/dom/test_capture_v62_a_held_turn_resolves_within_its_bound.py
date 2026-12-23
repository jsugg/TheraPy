"""A released v62 voice turn whose channel never opens resolves within the spec's 30 s: the page
posts it to the server by itself and its pending bubble settles. Its deadline is the capture
worker's, which runs on real time, so this runs on a running clock; a frozen page clock would
misplace it."""

from __future__ import annotations

from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Request, Route

from tests.suites.dom import (
    test_a_message_finished_as_its_channel_opens_stays_in_its_conversation as n2,
)
from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_a_message_finished_as_its_channel_opens_stays_in_its_conversation import (  # noqa: F401
    client as client,
)

pytestmark = pytest.mark.dom

# voice-messaging-spec.md: a pending message "resolves to final content or an explicit, retryable
# error within 30s".
_BOUND_MS = 30_000


@n2._V62  # pyright: ignore[reportPrivateUsage]
def test_a_released_turn_on_a_channel_that_never_opens_resolves_within_its_bound(
    client: AppHarness,  # noqa: F811
) -> None:
    app = client
    posted: list[tuple[str, int]] = []

    def accept(route: Route, request: Request) -> None:
        posted.append((request.url, len(request.post_data_buffer or b"")))
        route.fulfill(status=202, content_type="application/json", body="{}")

    app.page.route("**/api/sessions/*/voice-turns/*", accept)
    n2._a_fresh_conversation(app)  # pyright: ignore[reportPrivateUsage]
    app.drive("connecting")
    n2._pointer(app, "pointerdown")  # pyright: ignore[reportPrivateUsage]
    app.page.wait_for_function(n2._QUEUED, arg="begin", timeout=8000)  # pyright: ignore[reportPrivateUsage]
    turn_id = app.page.evaluate("() => nativeGesture")
    app.page.wait_for_timeout(300)
    released = app.page.evaluate(
        """() => {
            window.__resolved = null;
            const post = window.fetch;
            window.fetch = async (input, init) => {
              const response = await post(input, init);
              if (String(input?.url ?? input).includes('/voice-turns/') && response.ok)
                window.__resolved ??= performance.now();
              return response;
            };
            return performance.now();
        }"""
    )
    n2._pointer(app, "pointerup")  # pyright: ignore[reportPrivateUsage]
    app.page.wait_for_function("() => hasNativeReleasedTurn()", timeout=8000)
    app.drive("connected")
    app.page.wait_for_function(
        "() => window.__resolved !== null", timeout=_BOUND_MS + 10_000
    )
    resolved_ms = app.page.evaluate("() => window.__resolved") - released
    print(f"[bound] posted {resolved_ms:.0f} ms after the release", flush=True)
    assert resolved_ms <= _BOUND_MS, f"resolved {resolved_ms:.0f} ms after the release"
    assert len(posted) == 1, posted
    url, size = posted[0]
    assert urlsplit(url).path.endswith(f"/voice-turns/{turn_id}"), url
    assert size > 0, "the post carried no audio"
    app.page.wait_for_function(
        "() => !document.querySelector('[data-voice-pending]')", timeout=8000
    )
