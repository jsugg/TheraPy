"""Leaving the page may only talk to the page's own server.

A request to `localhost` from a public page makes desktop Chrome ask for "Access
other apps and services on this device" when the person comes back to the tab.
"""

from typing import cast
from urllib.parse import urlsplit

import pytest

from tests.suites.dom.harness import ORIGIN, AppHarness

pytestmark = pytest.mark.dom


@pytest.fixture(params=["v62", "v61"])
def shell(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    name = cast("str", request.param)
    if name == "v61":
        monkeypatch.setenv("THERAPY_DOM_CAPTURE_V61", "1")
    else:
        monkeypatch.delenv("THERAPY_DOM_CAPTURE_V61", raising=False)
    return name


@pytest.fixture
def client(shell: str, request: pytest.FixtureRequest) -> AppHarness:
    return cast("AppHarness", request.getfixturevalue("app"))


@pytest.mark.parametrize("leaving", ["another tab", "closed"])
def test_leaving_talks_only_to_the_pages_own_server(client: AppHarness, leaving: str) -> None:
    client.start_conversation()
    client.open_channel()
    client.drive("connected")
    asked: list[str] = []
    client.page.on("request", lambda request: asked.append(request.url))

    with client.page.expect_request("**/api/voice/disconnect?*", timeout=8000):
        client.page.evaluate(
            """leaving => {
                if (leaving === "closed") {
                    dispatchEvent(new PageTransitionEvent("pagehide"));
                    return;
                }
                Object.defineProperty(document, "hidden", {configurable: true, value: true});
                Object.defineProperty(document, "visibilityState", {configurable: true, value: "hidden"});
                document.dispatchEvent(new Event("visibilitychange"));
            }""",
            leaving,
        )
    client.page.wait_for_timeout(500)

    own = urlsplit(ORIGIN).netloc
    assert [url for url in asked if urlsplit(url).netloc != own] == []
