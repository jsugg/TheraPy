"""Render the app's raster icons from `static/icon.svg` with headless Chromium.

Run after editing icon.svg:  uv run python scripts/render_icons.py
"""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image
from playwright.sync_api import Page, sync_playwright

STATIC = Path(__file__).resolve().parents[1] / "src/therapy/server/static"

# In icon.svg the mark reaches 0.38 of the icon's width from the centre. A
# maskable icon is cropped to whatever shape the launcher uses, and only a
# circle of radius 0.40 is promised to survive; at 0.8 the mark reaches 0.30.
# Android's splash crops it to a circle of radius 1/3 on --ink-000, so the
# ground's glow is drawn in to reach ink by 0.32, leaving no disc behind.
MASKABLE = (
    "svg { background: #0B0F0E; }"
    "#art { transform-origin: 256px 256px; transform: scale(.8); }"
    "#ground-fill, #warmth { transform-origin: 256px 256px; transform: scale(.72); }"
)

# Android draws a notification badge from its alpha channel alone, so an opaque
# square shows as a solid block in the status bar. The mark alone, in white and
# without its glow, texture or sparkle, with its bounding box (299 px, centred
# on 249.5, 256.3) filling 83% of the badge.
BADGE = (
    "#ground-fill, #warmth, .aura, .fine { display: none; }"
    "#art g { filter: none; }"
    "#mark path { fill: #fff; stroke: #fff; stroke-width: 4px; }"
    "#mark { transform-origin: 249.5px 256.3px;"
    " transform: translate(6.5px, -.3px) scale(1.42); }"
)

RENDERS = (
    ("icon-512.png", 512, "", False),
    ("icon-192.png", 192, "", False),
    ("apple-touch-icon.png", 180, "", False),
    ("icon-maskable-512.png", 512, MASKABLE, False),
    ("icon-maskable-192.png", 192, MASKABLE, False),
    ("notification-badge.png", 96, BADGE, True),
)


def render(page: Page, svg: str, size: int, css: str, transparent: bool) -> bytes:
    page.set_viewport_size({"width": size, "height": size})
    page.set_content(
        "<!doctype html><style>html, body { margin: 0; background: transparent; }"
        f"svg {{ display: block; width: {size}px; height: {size}px; }} {css}</style>{svg}"
    )
    shot = page.screenshot(omit_background=True)
    image = Image.open(io.BytesIO(shot))
    image = image.convert("RGBA" if transparent else "RGB")
    out = io.BytesIO()
    image.save(out, format="PNG", optimize=True)
    return out.getvalue()


def main() -> None:
    svg = (STATIC / "icon.svg").read_text(encoding="utf-8")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(device_scale_factor=1)
        for name, size, css, transparent in RENDERS:
            (STATIC / name).write_bytes(render(page, svg, size, css, transparent))
            print(f"{name} {size}x{size}")
        browser.close()


if __name__ == "__main__":
    main()
