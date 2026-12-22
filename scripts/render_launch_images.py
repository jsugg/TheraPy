"""Render the iPhone launch pictures that index.html links, from its own launch markup.

Run after editing the launch in index.html:  uv run python scripts/render_launch_images.py
"""

from __future__ import annotations

import io
import re
from pathlib import Path

from PIL import Image
from playwright.sync_api import Browser, ViewportSize, sync_playwright

STATIC = Path(__file__).resolve().parents[1] / "src/therapy/server/static"
LINK = re.compile(
    r'<link rel="apple-touch-startup-image" media="\(device-width: (\d+)px\) and \(-webkit-device-pixel-ratio: (\d)\)'
    r' and \(orientation: portrait\)" href="/(launch/\d+x(\d+)\.png)">'
)
# The picture covers the screen, but the page starts below the status bar: the top safe area of each
# phone, from useyourloaf.com and screens.guide. 375x812 is the 12 and 13 mini; an 11 Pro has 44.
STATUS_BAR = {
    (375, 667, 2): 20, (375, 812, 3): 50, (390, 844, 3): 47, (393, 852, 3): 59, (402, 874, 3): 62, (414, 896, 2): 48,
    (414, 896, 3): 44, (420, 912, 3): 68, (428, 926, 3): 47, (430, 932, 3): 59, (440, 956, 3): 62,
}
INK = "#0B0F0E"
# Queries only an installed iPhone app answers.
INSTALLED = "@media (display-mode: standalone), (display-mode: fullscreen), (display-mode: minimal-ui)"
IPHONE = "@supports (-webkit-touch-callout: none)"


def render(browser: Browser, html: str, width: int, height: int, ratio: int) -> bytes:
    bar = STATUS_BAR[width, height, ratio]
    screen: ViewportSize = {"width": width, "height": height}
    page = browser.new_page(
        viewport={"width": width, "height": height - bar}, screen=screen, device_scale_factor=ratio
    )
    page.set_content(html)
    page.evaluate("""() => {
      for (const a of document.getAnimations()) { a.pause(); a.currentTime = 0; }
    }""")
    image = Image.new("RGB", (width * ratio, height * ratio), INK)
    image.paste(Image.open(io.BytesIO(page.screenshot())).convert("RGB"), (0, bar * ratio))
    page.close()
    out = io.BytesIO()
    # A third of the size. Without the dithering the glow breaks into rings.
    palette = image.quantize(256, method=Image.Quantize.MAXCOVERAGE)
    image.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG).save(out, format="PNG", optimize=True)
    return out.getvalue()


def main() -> None:
    source = (STATIC / "index.html").read_text(encoding="utf-8")
    style = source[source.index("<style>"):source.index("</style>") + len("</style>")]
    start = source.index('<div class="launch"')
    launch = source[start:source.index("</div>", start) + len("</div>")]
    for query in (INSTALLED, IPHONE):
        assert query in style, query
        style = style.replace(query, "@media all")
    total = 0
    with sync_playwright() as playwright:
        browser = playwright.webkit.launch()
        for width, ratio, name, pixels in LINK.findall(source):
            height = int(pixels) // int(ratio)
            data = render(browser, f"<!doctype html>{style}{launch}", int(width), height, int(ratio))
            target = STATIC / name
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(data)
            total += len(data)
            print(f"{name} {len(data):,} bytes")
        browser.close()
    print(f"total {total:,} bytes")


if __name__ == "__main__":
    main()
