"""The two side symbols cover twice the area, drawn with the same line, in the same colour."""

import io
import math
from typing import cast

import pytest
from PIL import Image
from playwright.sync_api import Browser, Page

from tests.suites.dom.every_browser import dom_browser as dom_browser
from tests.suites.dom.every_browser import still_page

pytestmark = pytest.mark.dom

SCALE = 4
MARGIN = 6
# The drawings before they were enlarged, at normal text size, in CSS px.
WAS = {"#text-toggle": (20.6, 13.6), "#hands-free": (19.6, 9.6)}
LINE = 1.6
COLOUR = (167, 180, 177)
PRESSED = (182, 224, 216)

Rgb = tuple[int, int, int]


def _symbol(page: Page, selector: str, colour: Rgb) -> tuple[list[list[float]], Rgb, tuple[float, float]]:
    """How much of each picture point the drawing covers, the colour where it covers all of it,
    and the button's middle in the picture."""
    box = page.locator(selector).bounding_box()
    assert box is not None
    # In whole pixels: WebKit widens any other cut.
    left, top = math.floor(box["x"]) - MARGIN, math.floor(box["y"]) - MARGIN
    picture = Image.open(io.BytesIO(page.screenshot(clip={
        "x": left, "y": top,
        "width": math.ceil(box["width"]) + 2 * MARGIN, "height": math.ceil(box["height"]) + 2 * MARGIN,
    }))).convert("RGB")
    width, height = picture.size
    points = cast("list[Rgb]", [picture.getpixel((x, y)) for y in range(height) for x in range(width)])
    ground = points[0]
    cover = [(point[1] - ground[1]) / (colour[1] - ground[1]) for point in points]
    return [cover[row * width:(row + 1) * width] for row in range(height)], max(points, key=lambda point: point[1]), (
        (box["x"] + box["width"] / 2 - left) * SCALE, (box["y"] + box["height"] / 2 - top) * SCALE)


@pytest.mark.parametrize("text", [100, 150, 200])
@pytest.mark.parametrize("width", [320, 390, 414, 1280])
def test_a_symbol_has_twice_the_area_and_the_same_line(dom_browser: Browser, width: int, text: int) -> None:
    page = still_page(dom_browser, width, scale=SCALE)
    # At double text the symbol reaches the outline, so it is measured without it.
    page.add_style_tag(content=f"html {{ font-size: {text}% }} .dock .aux {{ box-shadow: none !important }}")
    page.wait_for_timeout(300)
    for selector, was in WAS.items():
        cover, colour, middles = _symbol(page, selector, COLOUR)
        rows = [y for y, row in enumerate(cover) if max(row) > 0.5]
        columns = [x for x in range(len(cover[0])) if max(row[x] for row in cover) > 0.5]
        size = [(max(edge) - min(edge) + 1) / SCALE for edge in (columns, rows)]
        grown = size[0] * size[1] / (was[0] * was[1] * (text / 100) ** 2)
        assert 1.88 <= grown <= 2.12, f"{selector} covers {grown:.2f} times its old area: {size}"

        middle = cover[(min(rows) + max(rows)) // 2]
        line = 0.0
        for x in range(min(columns) - 2, len(middle)):
            if line > SCALE / 2 and middle[x] < 0.05:
                break
            line += middle[x]
        assert abs(line / SCALE - LINE * text / 100) <= 0.12, f"{selector}: line {line / SCALE:.2f} px"
        assert all(abs(a - b) <= 2 for a, b in zip(colour, COLOUR, strict=True)), (selector, colour)

        for edge, centre in zip((columns, rows), middles, strict=True):
            off = ((min(edge) + max(edge) + 1) / 2 - centre) / SCALE
            assert abs(off) <= 0.5, f"{selector} is {off:.2f} px off centre"


@pytest.mark.parametrize("width", [320, 390, 414, 1280])
def test_hands_free_keeps_its_colour_when_on(dom_browser: Browser, width: int) -> None:
    page = still_page(dom_browser, width, scale=SCALE)
    page.add_style_tag(content=".dock .aux { box-shadow: none !important }")
    page.locator("#hands-free").evaluate("el => { el.ariaPressed = 'true'; el.setAttribute('aria-pressed', 'true'); }")
    page.wait_for_timeout(300)
    _, colour, _ = _symbol(page, "#hands-free", PRESSED)
    assert all(abs(a - b) <= 2 for a, b in zip(colour, PRESSED, strict=True)), colour
