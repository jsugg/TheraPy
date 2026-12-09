from playwright.sync_api import Page

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.v61_recorder_input import aim, connect_from_text, setup


def storage_lock(app: AppHarness, kind: str) -> tuple[Page, Page]:
    p = setup(app, kind)
    p.evaluate("() => audioTurnOutboxHydration")
    q = p.context.new_page()
    q.route(
        "http://localhost/r84-lock",
        lambda route: route.fulfill(
            content_type="text/html", body="<title>storage</title>"
        ),
    )
    q.goto("http://localhost/r84-lock")
    q.evaluate("""() => new Promise(ok => {
        const o=indexedDB.open('therapy-voice-outbox');
        o.onsuccess=()=>{const tx=o.result.transaction('turns','readwrite'), s=tx.objectStore('turns');
          window.locking=true; const next=()=>{if(window.locking)s.get('lock').onsuccess=next};
          tx.oncomplete=()=>o.result.close(); next(); ok();};
    })""")
    p.reload()
    connect_from_text(app, kind)
    aim(p)
    assert p.evaluate("audioTurnOutboxHydrationState") == "pending"
    return p, q


def clock_taps(p: Page) -> None:
    p.evaluate("""() => {window.edges=[]; for (const name of ['pointerdown','pointerup','therapy:voice-start','therapy:voice-end'])
        document.addEventListener(name,e=>edges.push([name,performance.now(),e.isTrusted,audioTurnOutboxHydrationState]),true);
        audioTurnOutboxHydration.then(()=>edges.push(['hydrated',performance.now()]));}""")
