"""
Real getUserMedia contract, real PCM, arbitrary utterances mid-test.
Serve tests/data/ at /test-audio/ in dev mode, or use page.route() to fulfill from disk.
"""

from collections.abc import Callable

import pytest
from playwright.sync_api import Page

from tests.utils.mic_keep_alive import MIC_KEEP_ALIVE_JS, assert_mic_keep_alive_is_exact

INJECT = """
window.__playUtterance = async (url) => {
  const ac = window.__ac ||= new AudioContext();
  if (!window.__dest) {
    window.__dest = ac.createMediaStreamDestination();
    window.__keepMicAlive(ac, window.__dest);
  }
  const dest = window.__dest;
  const buf = await ac.decodeAudioData(await (await fetch(url)).arrayBuffer());
  const src = ac.createBufferSource(); src.buffer = buf;
  src.connect(dest); src.start();
  return new Promise(r => src.onended = r);
};
navigator.mediaDevices.getUserMedia = async () => window.__dest.stream;
"""


@pytest.fixture
def audio(page: Page) -> Callable[[str], None]:
    page.add_init_script(MIC_KEEP_ALIVE_JS + INJECT)

    def play(name: str):
        page.evaluate("u => window.__playUtterance(u)", f"/test-audio/{name}")
        assert_mic_keep_alive_is_exact(page)

    return play
