"""The launch splash: an installed app shows the mark and then gets out of the way.

Chromium cannot emulate `display-mode`, so the installed launch is the shipped
styles.css with its display-mode query opened to every page and the launch
animations paused at their start; each test then moves them itself.
"""

from __future__ import annotations

from typing import Any, Final

import pytest
from playwright.sync_api import Route

from tests.suites.dom.conftest import STATIC
from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

_INSTALLED: Final = "@media (display-mode: standalone), (display-mode: fullscreen), (display-mode: minimal-ui)"

_STATE: Final = """() => {
  const launch = document.querySelector(".launch");
  if (!launch) return null;
  const style = getComputedStyle(launch);
  const box = (el) => {
    const r = el.getBoundingClientRect();
    return [r.left, r.top, r.right, r.bottom];
  };
  const mic = document.getElementById("mic").getBoundingClientRect();
  const hit = document.elementFromPoint(mic.left + mic.width / 2, mic.top + mic.height / 2);
  const timings = launch.getAnimations()
    .map((a) => ({ name: a.animationName, ...a.effect.getComputedTiming() }));
  return {
    display: style.display,
    opacity: Number(style.opacity),
    visibility: style.visibility,
    mark: box(launch.querySelector(".launch-mark")),
    name: box(launch.querySelector(".launch-name")),
    viewport: [innerWidth, innerHeight],
    micReached: Boolean(hit && hit.closest("#mic")),
    timings,
    glow: launch.getAnimations({ subtree: true }).map((a) => a.animationName).filter((name) => name === "launch-glow"),
  };
}"""

_FINISH: Final = """() => document.getAnimations()
  .filter((a) => String(a.animationName).startsWith("launch"))
  .forEach((a) => a.finish())"""


def _launch_as_installed(app: AppHarness) -> None:
    css = (STATIC / "styles.css").read_text(encoding="utf-8")
    assert _INSTALLED in css, (
        "the launch splash is no longer gated on an installed display mode"
    )
    css = css.replace(_INSTALLED, "@media all")
    css += "\n.launch, .launch * { animation-play-state: paused !important; }\n"

    def serve(route: Route) -> None:
        route.fulfill(status=200, content_type="text/css", body=css)

    app.page.route("**/styles.css", serve)
    app.reopen()


def _state(app: AppHarness) -> dict[str, Any]:
    state = app.page.evaluate(_STATE)
    assert state is not None, "index.html has no launch splash"
    return state


def _inside(inner: list[float], outer: list[float]) -> bool:
    return (
        inner[0] >= 0
        and inner[1] >= 0
        and inner[2] <= outer[0]
        and inner[3] <= outer[1]
    )


def test_a_browser_tab_never_shows_the_launch_splash(app: AppHarness) -> None:
    state = _state(app)
    assert state["display"] == "none", (
        "a tab reload would flash the splash over the app"
    )
    assert state["micReached"]


@pytest.mark.parametrize(("width", "height"), [(390, 844), (320, 568)])
def test_an_installed_launch_shows_the_mark_then_hands_over(
    app: AppHarness, width: int, height: int
) -> None:
    app.page.set_viewport_size({"width": width, "height": height})
    _launch_as_installed(app)

    start = _state(app)
    assert start["display"] == "grid"
    assert start["opacity"] == 1
    assert start["visibility"] == "visible"
    assert _inside(start["mark"], start["viewport"]), (
        f"mark outside {width}px: {start['mark']}"
    )
    assert _inside(start["name"], start["viewport"]), (
        f"name outside {width}px: {start['name']}"
    )
    centre_x = (start["mark"][0] + start["mark"][2]) / 2
    centre_y = (start["mark"][1] + start["mark"][3]) / 2
    # Where the OS splash put the icon, so the hand-over does not jump.
    assert abs(centre_x - width / 2) <= 1, start["mark"]
    assert abs(centre_y - height / 2) <= 1, start["mark"]
    assert start["micReached"], "the splash took the tap meant for the microphone"
    assert "launch-out" in {t["name"] for t in start["timings"]}, start["timings"]
    assert max(t["endTime"] for t in start["timings"]) <= 800, start["timings"]
    assert start["glow"] == ["launch-glow"], "the glow started again as the splash left"

    app.page.evaluate(_FINISH)
    end = _state(app)
    assert end["opacity"] == 0, end
    assert end["visibility"] == "hidden", end


def test_reduced_motion_drops_the_fade(app: AppHarness) -> None:
    app.page.emulate_media(reduced_motion="reduce")
    _launch_as_installed(app)

    timings = _state(app)["timings"]
    assert timings, "no launch animation to end the splash"
    assert all(t["duration"] <= 1 for t in timings), timings
