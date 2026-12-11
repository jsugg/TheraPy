from typing import Protocol, cast

from playwright.sync_api import Page


class _CdpSession(Protocol):
    """Typed subset of Playwright's partially typed CDP session."""

    def send(
        self, method: str, params: dict[str, object] | None = None
    ) -> dict[str, object]: ...


def test_chrome_reports_pwa_installable(
    installability_page: Page, e2e_server: str
) -> None:
    page = installability_page
    # Capture the install signal if the headless build fires it (it often
    # suppresses the event, so this is reported, not asserted).
    page.add_init_script(
        "window.__installable = false;"
        "window.addEventListener('beforeinstallprompt', () => { window.__installable = true; });"
    )
    page.goto(f"{e2e_server}/")

    # A registered, active service worker is one of Chrome's hard install
    # requirements; wait for it rather than assume.
    page.wait_for_function(
        "navigator.serviceWorker.ready.then(r => !!r.active)", timeout=20_000
    )
    # The worker must actually CONTROL the page (skipWaiting + clients.claim);
    # a worker that never takes over is a known way to lose the install option.
    page.wait_for_function("!!navigator.serviceWorker.controller", timeout=10_000)

    # Chrome's own verdict — the check the earlier structural test skipped, so
    # it wrongly reported the app installable. Empty means Chrome would offer
    # install (the headless build just never fires the banner event).
    cdp_value = page.context.new_cdp_session(page)
    assert callable(getattr(cdp_value, "send", None))
    cdp = cast(_CdpSession, cdp_value)
    errors = cdp.send("Page.getInstallabilityErrors")["installabilityErrors"]
    assert errors == [], f"Chrome reports installability blockers: {errors}"

    manifest = page.evaluate(
        """async () => {
            const link = document.querySelector('link[rel=manifest]');
            const res = await fetch(link.href);
            return { ok: res.ok, type: res.headers.get('content-type'),
                     body: res.ok ? await res.json() : null };
        }"""
    )
    assert manifest["ok"], "manifest did not load"
    assert "application/manifest+json" in (manifest["type"] or "")

    icons = manifest["body"]["icons"]
    png = {i["sizes"]: i for i in icons if i.get("type") == "image/png"}
    assert "192x192" in png, "Chrome needs a 192px PNG"
    assert "512x512" in png, "Chrome needs a 512px PNG"
    assert any(i.get("purpose") == "maskable" for i in icons), "need a maskable icon"

    # Every declared PNG must actually decode in the browser at its true size —
    # a 404 or a mislabeled size defeats the install check even if the JSON
    # looks right.
    for sizes, icon in png.items():
        want = [int(n) for n in sizes.split("x")]
        got = page.evaluate(
            """async (src) => {
                const img = new Image();
                const p = new Promise((res, rej) => {
                    img.onload = () => res([img.naturalWidth, img.naturalHeight]);
                    img.onerror = () => rej(new Error('icon failed to load'));
                });
                img.src = src;
                return await p;
            }""",
            icon["src"],
        )
        assert got == want, f"{icon['src']} decoded as {got}, expected {want}"
