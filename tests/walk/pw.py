# ruff: noqa
# type: ignore
"""Playground helpers for walking the app as a laptop user, against a server with scripted words."""
import atexit
import base64
import json
import os
import signal
import socket
import ssl
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAB = Path(os.environ["WALK_OUT"]).resolve()
NAME = "server"
SHOTS = LAB / "shots"
from playwright.sync_api import sync_playwright  # noqa: E402

from therapy.accounts.catalog import Catalog  # noqa: E402

PASSWORD = "synthetic laptop passphrase"
SPEECH = ROOT / "tests/data/audio/one_sentence_16k.wav"

SPEAKING_MIC = """(() => {
  const wav = "%s";
  const asks = window.__asks = [];
  const clones = [], clone = MediaStreamTrack.prototype.clone;
  MediaStreamTrack.prototype.clone = function () { const copy = clone.call(this); clones.push(new WeakRef(copy)); return copy; };
  window.__unplug = () => { let n = 0; for (const ref of clones.splice(0)) { const t = ref.deref();
    if (t && t.readyState === "live") { t.stop(); t.dispatchEvent(new Event("ended")); n++; } } return n; };
  let context, buffer, destination;
  window.__speak = async (delay = 0) => {
    const source = context.createBufferSource(); source.buffer = buffer; source.connect(destination);
    source.start(context.currentTime + delay); return buffer.duration;
  };
  window.__micClock = () => context ? [context.currentTime, performance.now() / 1000] : null;
  window.__speakPcm = async (b64) => {
    const raw = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)); const pcm = new Int16Array(raw.buffer);
    const clip = context.createBuffer(1, pcm.length, 16000); const to = clip.getChannelData(0);
    for (let i = 0; i < pcm.length; i++) to[i] = pcm[i] / 32768;
    const source = context.createBufferSource(); source.buffer = clip; source.connect(destination); source.start(); return clip.duration;
  };
  const open = async () => {
    if (!context) {
      context = new AudioContext();
      const bytes = Uint8Array.from(atob(wav), (c) => c.charCodeAt(0));
      buffer = await context.decodeAudioData(bytes.buffer);
      destination = context.createMediaStreamDestination();
      const hiss = context.createBuffer(1, context.sampleRate, context.sampleRate);
      const h = hiss.getChannelData(0); for (let i = 0; i < h.length; i++) h[i] = (Math.random() - .5) * .0008;
      const floor = context.createBufferSource(); floor.buffer = hiss; floor.loop = true; floor.connect(destination); floor.start();
    }
    await context.resume();
    window.__lastTrack = destination.stream.getAudioTracks()[0].clone();
    return new MediaStream([window.__lastTrack]);
  };
  if (!navigator.mediaDevices) return;
  navigator.mediaDevices.getUserMedia = async (c) => { asks.push(performance.now());
    if (window.__micError) throw new DOMException("refused", window.__micError);
    return open(); };
})()""" % base64.b64encode(SPEECH.read_bytes()).decode()


def state(name=None):
    return LAB / "state"


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


PORT = _free_port()
# WebKit keeps no Secure cookie from a plain http address, not even this machine's own.
SCHEME = "https" if "webkit" in sys.argv else "http"


def origin(name=None):
    return f"{SCHEME}://{'127.0.0.1' if SCHEME == 'https' else 'localhost'}:{PORT}"


def invite(name=None, days=7.0):
    token, _ = Catalog(LAB / "data" / NAME).create_invitation(ttl_seconds=days * 86400)
    return f"{origin()}/signin.html#invite={token}"


def _start_server():
    data, held = LAB / "data" / NAME, state() / "held"
    for directory in (data, held):
        directory.mkdir(parents=True)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT))), "THERAPY_TEST_MODE": "1",
           "THERAPY_ENVIRONMENT": "test", "THERAPY_AUTH": "required", "THERAPY_VOICE_WORKERS": "2",
           "THERAPY_WORKER_WARMUP_FACTORY": "tests.walk.places_worker:create", "THERAPY_DATA_DIR": str(data),
           "THERAPY_DUMP_HELD_TURNS": str(held), "THERAPY_CLIENT_TELEMETRY": "0",
           "MEASURE_CLIPS": str(ROOT / "tests/data/audio"), "MEASURE_DELAY": str(state() / "delay")}
    tls = ""
    if SCHEME == "https":
        cert, key = LAB / "loopback.pem", LAB / "loopback.key"
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2", "-subj", "/CN=127.0.0.1",
                        "-addext", "subjectAltName=IP:127.0.0.1,DNS:localhost", "-out", str(cert), "-keyout", str(key)],
                       check=True, capture_output=True)
        tls = f", ssl_certfile={str(cert)!r}, ssl_keyfile={str(key)!r}"
    code = f"import uvicorn; uvicorn.run('therapy.server.app:app', host='127.0.0.1', port={PORT}, log_level='warning'{tls})"
    server = subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, env=env,
                              stdout=(LAB / "server.log").open("wb"), stderr=subprocess.STDOUT)
    atexit.register(lambda: (server.send_signal(signal.SIGTERM), server.wait(60)))
    for _ in range(600):
        try:
            ready = json.loads(urllib.request.urlopen(f"{SCHEME}://127.0.0.1:{PORT}/ready", timeout=3, context=ssl._create_unverified_context() if tls else None).read())
            if ready["checks"]["workers"] == "ready":
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise SystemExit("the server did not get ready")


_start_server()


@contextmanager
def browser(engine="chromium", args=(), headless=True, **kw):
    with sync_playwright() as p:
        if engine == "chromium":
            b = p.chromium.launch(headless=headless, args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", "--autoplay-policy=user-gesture-required", "--ignore-certificate-errors", *args], **kw)
        elif engine == "firefox":
            prefs = {"media.navigator.permission.disabled": True, "media.navigator.streams.fake": True, **kw.pop("prefs", {})}
            b = p.firefox.launch(headless=headless, firefox_user_prefs=prefs, args=list(args), **kw)
        else:
            b = p.webkit.launch(headless=headless, **kw)
        try:
            yield b
        finally:
            b.close()


def context(b, size=(1366, 768), scale=1, locale="en-US", mic=True, name=None, **kw):
    c = b.new_context(viewport={"width": size[0], "height": size[1]}, device_scale_factor=scale, locale=locale,
                      base_url=origin(name), ignore_https_errors=True, **kw)
    if mic:
        c.add_init_script(SPEAKING_MIC)
    return c


def watch(page, label=""):
    log = []
    start = time.time()

    def add(kind, text):
        line = f"[{time.time() - start:6.2f}] {label}{kind}: {text}"
        log.append(line)

    page.on("console", lambda m: add("console." + m.type, m.text[:400]) if m.type in ("error", "warning") else None)
    page.on("pageerror", lambda e: add("pageerror", str(e)[:600]))
    page.on("requestfailed", lambda r: add("requestfailed", f"{r.method} {r.url} {r.failure}"))
    page.on("response", lambda r: add("http", f"{r.status} {r.request.method} {r.url}") if r.status >= 400 else None)
    page.log = log
    return page


def shot(page, name, **kw):
    path = SHOTS / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(path), **kw)
    return path


def sign_up(page, link, email):
    page.goto(link)
    page.locator("#confirm").wait_for()
    page.locator("#email").fill(email)
    page.locator("#password").fill(PASSWORD)
    page.locator("#confirm").fill(PASSWORD)
    page.locator("#submit").click()
    page.wait_for_url(lambda u: "signin" not in u, wait_until="domcontentloaded", timeout=90000)


def ready(page):
    page.wait_for_function("() => typeof startConversation === 'function' && document.querySelector('#mic')")


def visible_text(page):
    return page.evaluate("() => document.body.innerText")
