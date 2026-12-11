from typing import cast

from playwright.sync_api import FloatRect, Page

from tests.suites.dom.harness import PIN_WORKLET_CAPTURE, AppHarness
from tests.suites.dom.ramp_microphone import RAMP_MICROPHONE


def setup(app: AppHarness, kind: str) -> Page:
    p = app.page
    if kind == "worklet":
        p.add_init_script(PIN_WORKLET_CAPTURE)
    p.add_init_script(
        RAMP_MICROPHONE.replace(
            "const mic = { context, requests: 0 };",
            "const mic = { context, destination, requests: 0 };",
        )
    )
    return p


def connect_from_text(app: AppHarness, kind: str) -> None:
    p = app.page
    p.locator("#text-toggle").click()
    p.locator("#text").fill("Hello")
    p.locator("#text").press("Enter")
    app.await_connection_attempt()
    app.open_channel()
    app.drive("connected")
    p.evaluate("async () => { await startVoiceInput(); }")
    p.wait_for_function(
        "(kind) => captureGraph?.kind === kind && captureSource !== null",
        arg=kind,
        timeout=8000,
    )


def aim(p: Page) -> None:
    p.locator("#mic").hover()
    b = cast(FloatRect, p.locator("#mic").bounding_box())
    p.mouse.move(b["x"] + b["width"] / 2, b["y"] + b["height"] / 2)
