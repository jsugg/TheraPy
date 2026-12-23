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
    page.add_style_tag(content=f"html {{ font-size: {text}% }} .dock .aux {{ box-shadow: none !important; transition: none !important }}")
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
    page.add_style_tag(content=".dock .aux { box-shadow: none !important; transition: none !important }")
    page.locator("#hands-free").evaluate("el => { el.ariaPressed = 'true'; el.setAttribute('aria-pressed', 'true'); }")
    page.wait_for_timeout(300)
    _, colour, _ = _symbol(page, "#hands-free", PRESSED)
    assert all(abs(a - b) <= 2 for a, b in zip(colour, PRESSED, strict=True)), colour


_DOCK = """() => Object.fromEntries(["#composer", "#text-toggle", "#mic", "#hands-free"].map(id => {
  const box = document.querySelector(id).getBoundingClientRect();
  return [id, [box.left, box.top, box.right, box.bottom]];
}))"""


@pytest.mark.parametrize("text", [100, 125, 150, 175, 190, 200])
@pytest.mark.parametrize("width", [320, 390, 414])
def test_a_symbol_lies_inside_the_outline_of_its_button(dom_browser: Browser, width: int, text: int) -> None:
    page = still_page(dom_browser, width, scale=SCALE)
    page.add_style_tag(content=f"html {{ font-size: {text}% }} .dock .aux {{ box-shadow: none !important; transition: none !important }}")
    page.wait_for_timeout(300)
    dock = page.evaluate(_DOCK)
    bar, *buttons = dock.values()
    assert bar[0] >= 0, dock
    assert bar[2] <= width, dock
    assert bar[3] <= 844.5, dock
    for button in buttons:
        assert button[0] >= bar[0] + 12, dock
        assert button[2] <= bar[2] - 12, dock
        assert button[1] >= bar[1], dock
        assert button[3] <= bar[3], dock
    keyboard, mic, loop = buttons
    assert keyboard[2] + 12 <= mic[0], dock
    assert mic[2] + 12 <= loop[0], dock
    assert abs(mic[0] + mic[2] - width) <= 1, dock

    for selector in WAS:
        cover, _, middle = _symbol(page, selector, COLOUR)
        box = dock[selector]
        half = (box[2] - box[0]) / 2
        # The outline is one pixel wide, inside the edge.
        corner = min(page.locator(selector).evaluate("el => parseFloat(getComputedStyle(el).borderTopLeftRadius)"), half)
        clear = half
        for y, row in enumerate(cover):
            for x, level in enumerate(row):
                if level <= 0.5:
                    continue
                across, down = (abs(at + 0.5 - centre) / SCALE - (half - corner) for at, centre in zip((x, y), middle, strict=True))
                reach = math.hypot(max(across, 0), max(down, 0)) + min(max(across, down), 0)
                clear = min(clear, corner - 1 - reach)
        assert clear >= 2, f"{selector} is {clear:.1f} px from its outline at {text}% text"


@pytest.mark.parametrize(("text", "size"), [(100, 46), (125, 57.5), (150, 60), (175, 60), (185, 60)])
@pytest.mark.parametrize("width", [320, 390, 414])
def test_a_button_whose_symbol_fits_keeps_its_size_and_place(
    dom_browser: Browser, width: int, text: int, size: float,
) -> None:
    page = still_page(dom_browser, width)
    page.add_style_tag(content=f"html {{ font-size: {text}% }}")
    page.wait_for_timeout(300)
    bar, keyboard, mic, loop = page.evaluate(_DOCK).values()
    side = min(18 * text / 100, 22)
    wanted = [side, side + size, width - side - size, width - side]
    assert [keyboard[0], keyboard[2], loop[0], loop[2]] == wanted
    halo = min(72 * text / 100, 88)
    assert [mic[0], mic[2]] == [(width - halo) / 2, (width + halo) / 2]
    assert keyboard[3] - keyboard[1] == size
    assert abs((bar[3] - bar[1]) - (halo + 22 * text / 100 + 1)) <= 0.5, bar
