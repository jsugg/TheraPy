"""An iPhone shows a still picture while the installed app opens, and the page carries on from it.

The picture covers the whole screen and the page starts below the status bar. Only iOS WebKit knows
`-webkit-touch-callout`, so these pages open that query by hand.
"""

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from io import BytesIO
from typing import cast

import pytest
from PIL import Image, ImageChops, ImageFilter, ImageStat
from playwright.sync_api import (
    Browser,
    BrowserContext,
    Page,
    Route,
    expect,
)

from tests.suites.dom.conftest import STATIC
from tests.suites.dom.harness import ORIGIN
from tests.suites.dom.test_holiday_portraits import dom_browser as dom_browser
from tests.suites.dom.test_launch_first_paint import (
    capture_before_fonts_load as capture_before_fonts_load,
)
from tests.suites.dom.test_one_unlock_per_launch import INSTALLED, Origin
from tests.suites.dom.test_one_unlock_per_launch import origin as origin
from tests.suites.dom.test_one_unlock_per_launch import phone as phone
from tests.suites.integration.test_static import IPHONES

pytestmark = pytest.mark.dom

IPHONE = "@supports (-webkit-touch-callout: none)"
# Width, height, pixel ratio and status bar.
PHONES = [(375, 667, 2, 20), (375, 812, 3, 50), (390, 844, 3, 47), (402, 874, 3, 62), (440, 956, 3, 62)]
webkit = pytest.mark.parametrize("dom_browser", ["webkit"], indirect=True)
FIRST_FRAME = """() => {
  for (const a of document.querySelector('.launch').getAnimations({subtree: true})) {
    a.pause();
    a.currentTime = 0;
  }
}"""


def _picture(width: int, height: int, ratio: int) -> Image.Image:
    html = (STATIC / "index.html").read_text()
    link = re.search(
        rf'<link rel="apple-touch-startup-image" media="\(device-width: {width}px\)[^"]*'
        rf' and \(-webkit-device-pixel-ratio: {ratio}\) and \(orientation: portrait\)" href="/([^"]+)">', html,
    )
    assert link, f"No launch picture for {width}x{height} at {ratio}x"
    with Image.open(STATIC / link[1]) as image:
        return image.convert("RGB")


@dataclass
class Launch:
    """A launch held on its first frame, before its stylesheet arrives."""

    page: Page
    held: list[Route] = field(default_factory=list[Route])
    asked: list[str] = field(default_factory=list[str])

    def style(self) -> None:
        css = (STATIC / "styles.css").read_text().replace(INSTALLED, "@media all")
        self.held[0].fulfill(content_type="text/css", body=css)
        self.page.wait_for_function(
            "getComputedStyle(document.querySelector('.launch-name')).fontFamily.includes('Newsreader')")
        self.page.evaluate("document.fonts.load('30px Newsreader', 'TheraPy').then(() => {})")
        self.page.evaluate(FIRST_FRAME)

    def shot(self) -> Image.Image:
        return Image.open(BytesIO(self.page.screenshot())).convert("RGB")


@pytest.fixture
def launch(dom_browser: Browser) -> Iterator[Callable[..., Launch]]:
    contexts: list[BrowserContext] = []

    def start(width: int, height: int, ratio: int, *, bar: int = 0, iphone: bool = True) -> Launch:
        context = dom_browser.new_context(
            screen={"width": width, "height": height}, viewport={"width": width, "height": height - bar},
            device_scale_factor=ratio,
        )
        contexts.append(context)
        shown = Launch(context.new_page())
        html = (STATIC / "index.html").read_text().split('<script src="/ui/toast.js">')[0]
        html = html.replace(INSTALLED, "@media all").replace(IPHONE, "@media all" if iphone else "@media not all")

        def serve(route: Route) -> None:
            path = route.request.url.removeprefix(ORIGIN)
            shown.asked.append(path)
            if not path:
                route.fulfill(content_type="text/html", body=html + "</body></html>")
            elif path == "styles.css":
                shown.held.append(route)
            elif (STATIC / path).is_file():
                route.fulfill(path=STATIC / path)
            else:
                route.abort()

        shown.page.route("**/*", serve)
        shown.page.goto(ORIGIN, wait_until="commit")
        shown.page.wait_for_function("document.querySelector('.launch-name')?.getClientRects().length")
        shown.page.evaluate(FIRST_FRAME)
        return shown

    yield start
    for context in contexts:
        context.close()


def _worst(difference: Image.Image) -> int:
    return max(cast(int, band.getextrema()[1]) for band in difference.split())


def _difference(shown: Image.Image, picture: Image.Image) -> tuple[float, int, int]:
    """The mean over the lit part of the screen, the worst value, and the worst after a blur.

    Dithering changes single values. A ring, a shift or a missing part survives the blur.
    """
    assert shown.size == picture.size
    difference = ImageChops.difference(shown, picture)
    blur = ImageFilter.GaussianBlur(6)
    broad = ImageChops.difference(shown.filter(blur), picture.filter(blur))
    lit = picture.convert("L").point([255 if level > 14 else 0 for level in range(256)])
    return max(ImageStat.Stat(difference, lit).mean), _worst(difference), _worst(broad)


def _same(shown: Image.Image, picture: Image.Image) -> None:
    mean, worst, broad = _difference(shown, picture)
    assert mean < 3, (mean, worst, broad)
    assert worst < 40, (mean, worst, broad)
    assert broad <= 3, (mean, worst, broad)


@webkit
@pytest.mark.parametrize(("width", "height", "ratio", "bar"), PHONES)
def test_the_first_frame_is_the_picture(
    launch: Callable[..., Launch], width: int, height: int, ratio: int, bar: int,
) -> None:
    picture = _picture(width, height, ratio).crop((0, bar * ratio, width * ratio, height * ratio))
    shown = launch(width, height, ratio, bar=bar)
    _same(shown.shot(), picture)
    shown.style()
    _same(shown.shot(), picture)
    assert not [path for path in shown.asked if path.startswith("launch/")]


# Safari's window is this much shorter than the screen when the app is added: 664 of 812 on a 13 mini.
@webkit
@pytest.mark.parametrize("hidden", [0, 148], ids=["screen height", "window height on iOS 27"])
def test_each_iphone_selects_its_own_picture_and_no_other(dom_browser: Browser, hidden: int) -> None:
    head = (STATIC / "index.html").read_text().split("</head>", 1)[0]
    links = "".join(re.findall(r'<link rel="apple-touch-startup-image"[^>]*>', head))
    selected: dict[tuple[int, int, int], list[str]] = {}
    for width, height, ratio in IPHONES:
        with dom_browser.new_context(
            screen={"width": width, "height": height - hidden}, viewport={"width": width, "height": height - 148},
            device_scale_factor=ratio,
        ) as context:
            page = context.new_page()
            page.set_content(f"<!doctype html><head>{links}</head>")
            selected[width, height, ratio] = page.evaluate("""() => [...document.querySelectorAll('link')]
              .filter(link => matchMedia(link.media).matches).map(link => link.getAttribute('href'))""")
    # With a single match it does not matter which of several iOS would take.
    assert selected == {(w, h, ratio): [f"/launch/{w * ratio}x{h * ratio}.png"] for w, h, ratio in IPHONES}


@webkit
def test_the_first_frame_is_the_picture_at_320(launch: Callable[..., Launch]) -> None:
    """No iPhone in the list is this narrow, so the middle of the smallest picture stands in for one."""
    middle = _picture(375, 667, 2).crop((55, 139, 695, 1235))
    _same(launch(320, 568, 2, bar=20).shot(), middle)


@webkit
def test_only_the_fade_is_gone_on_an_iphone(launch: Callable[..., Launch]) -> None:
    shots: list[Image.Image] = []
    for iphone in (True, False):
        shown = launch(402, 874, 3, bar=62, iphone=iphone)
        shown.style()
        shown.page.evaluate("""() => {
          for (const a of document.querySelector('.launch').getAnimations({subtree: true})) a.currentTime = 800;
        }""")
        shot = shown.shot()
        # The next test compares the name.
        shot.paste((0, 0, 0), (400, 1430, 806, 1560))
        shots.append(shot)
    assert _worst(ImageChops.difference(*shots)) == 0


@pytest.mark.parametrize("dom_browser", ["chromium"], indirect=True)
def test_the_outlined_name_is_the_name_everyone_else_reads(launch: Callable[..., Launch]) -> None:
    names: list[Image.Image] = []
    for iphone in (True, False):
        shown = launch(390, 844, 3, iphone=iphone)
        shown.style()
        shown.page.add_style_tag(content=".launch-name { animation: none !important; }")
        name = shown.shot().convert("L").crop((330, 1470, 840, 1640))
        names.append(name.point([255 if level > 120 else 0 for level in range(256)]))
    outlined, written = (name.getbbox() for name in names)
    assert outlined
    assert written
    assert max(abs(a - b) for a, b in zip(outlined, written, strict=True)) <= 6, (outlined, written)
    assert ImageStat.Stat(ImageChops.difference(*names)).mean[0] < 12


@pytest.mark.parametrize("dom_browser", ["chromium"], indirect=True)
def test_no_page_and_no_worker_downloads_a_picture(phone: BrowserContext, origin: Origin) -> None:
    page = phone.new_page()
    page.goto(origin.url + "?launch=installed")
    expect(page.locator("#therapy-lock")).to_be_visible()
    cached = page.evaluate("""async () => {
      const names = await caches.keys();
      const requests = await Promise.all(names.map(async name => (await caches.open(name)).keys()));
      return requests.flat().map(request => new URL(request.url).pathname);
    }""")
    assert "/apple-touch-icon.png" in cached
    assert "/apple-touch-icon.png" in origin.requests
    assert not [path for path in [*origin.requests, *cached] if "/launch/" in path]
