"""The hands-free VAD in a module worker of Chromium and Firefox, served with the app's own
headers: no cross-origin isolation, no SharedArrayBuffer, every frame scored as faster_whisper
scores it."""

from __future__ import annotations

import mimetypes
import threading
from collections.abc import Generator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlparse

import numpy as np
import pytest
from faster_whisper.vad import SileroVADModel
from playwright.sync_api import sync_playwright

from tests.suites.unit.test_silero_vad_parity import (
    VENDORED,
    read_pcm,
    whisper_probabilities,
)
from tests.utils import current_chrome
from therapy.server.browser_headers import SECURITY_HEADERS

pytestmark = pytest.mark.dom

_STATIC = Path(__file__).resolve().parents[3] / "src/therapy/server/static"
_CLIPS = ("one_sentence_16k.wav", "dia-largo.wav", "hola-alder.wav")
_PROBE = b"""
import {loadSileroVad, VAD_FRAME} from "/capture-v62/silero-vad.js";
self.onmessage = async ({data: clips}) => {
  try {
    const runner = await loadSileroVad();
    const probs = [];
    let elapsed = 0, frames = 0;
    for (const pcm of clips) {
      const stream = runner.stream(), out = [];
      for (let at = 0; at + VAD_FRAME <= pcm.length; at += VAD_FRAME) {
        const frame = Float32Array.from(pcm.subarray(at, at + VAD_FRAME), v => v / 32768);
        const started = performance.now();
        out.push(await stream.run(frame));
        elapsed += performance.now() - started;
        frames++;
      }
      probs.push(out);
    }
    self.postMessage({probs, msPerFrame: elapsed / frames, isolated: self.crossOriginIsolated,
      sharedArrayBuffer: typeof SharedArrayBuffer !== "undefined"});
  } catch (error) {
    self.postMessage({error: String(error)});
  }
};
"""


@contextmanager
def _origin(served: list[str]) -> Generator[str]:
    """A real origin with the app's response headers; Playwright's routes miss Firefox worker imports."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = urlparse(self.path).path
            served.append(path)
            if path == "/probe-worker.js":
                body, kind = _PROBE, "text/javascript"
            elif path == "/":
                body, kind = b"<!doctype html><title>vad</title>", "text/html"
            elif (target := _STATIC / path.lstrip("/")).is_file():
                body = target.read_bytes()
                kind = (
                    mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                )
            else:
                self.send_error(404)
                return
            self.send_response(200)
            for name, value in SECURITY_HEADERS:
                self.send_header(name, value)
            self.send_header("content-type", kind)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("engine", ["chromium", "firefox"])
def test_the_worker_vad_scores_speech_as_faster_whisper_does(engine: str) -> None:
    clips = [read_pcm(name) for name in _CLIPS]
    model = SileroVADModel(str(VENDORED))
    expected = [
        whisper_probabilities(model, clip[: len(clip) // 512 * 512]) for clip in clips
    ]
    served: list[str] = []
    errors: list[str] = []
    with _origin(served) as origin, sync_playwright() as playwright:
        if engine == "chromium":
            browser = playwright.chromium.launch(
                executable_path=current_chrome.executable()
                if current_chrome.requested()
                else None,
            )
        else:
            browser = playwright.firefox.launch()
        try:
            if engine == "chromium":
                current_chrome.confirm(browser)
            page = browser.new_page()
            page.on(
                "console",
                lambda message: (
                    errors.append(message.text) if message.type == "error" else None
                ),
            )
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(origin)
            result = cast(
                dict[str, Any],
                page.evaluate(
                    """(clips) => new Promise(resolve => {
                    const worker = new Worker("/probe-worker.js", {type: "module"});
                    worker.onmessage = ({data}) => resolve(data);
                    worker.onerror = event => resolve({error: event.message || "worker error"});
                    worker.postMessage(clips.map(clip => Int16Array.from(clip)));
                })""",
                    [np.round(clip * 32768).astype(int).tolist() for clip in clips],
                ),
            )
            print(
                engine, browser.version, f"{result.get('msPerFrame', 0):.3f} ms/frame"
            )
        finally:
            browser.close()
    assert "error" not in result, result.get("error")
    assert errors == []
    assert result["isolated"] is False
    assert {
        "/vendor/vad/ort.wasm.min.mjs",
        "/vendor/vad/ort-wasm-simd-threaded.mjs",
        "/vendor/vad/ort-wasm-simd-threaded.wasm",
        "/vendor/vad/silero_vad_v6.onnx",
    } <= set(served), served
    for name, want, got in zip(_CLIPS, expected, result["probs"], strict=True):
        got = np.array(got)
        assert got.shape == want.shape, name
        assert np.abs(got - want).max() < 1e-4, (name, np.abs(got - want).max())
