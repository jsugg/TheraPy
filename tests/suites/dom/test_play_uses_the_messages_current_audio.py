"""Play plays the audio the message points at now, not the one it first had.

A bubble's play button is created once; when the message's audio identity is
upgraded later (a live bubble learning its stored turn), only the button's data
attribute was updated while the click still played the URL captured at creation.
Real-e2e: the field session pressed play on turn 3 and heard turn 1
(`.e2e-tmp/own3-field-1.log`, `used unrelated media ... turns/1/audio`).
"""

from __future__ import annotations

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom


def test_play_uses_the_messages_current_audio_url(app: AppHarness) -> None:
    """Observation window: the shared playback element's src right after the click."""
    played = app.page.evaluate(
        """() => {
          const msg = document.createElement("div");
          msg.className = "msg user";
          document.getElementById("chat").appendChild(msg);
          window.Companion.addPlayButton(msg, "/api/sessions/s/turns/1/audio");
          window.Companion.addPlayButton(msg, "/api/sessions/s/turns/3/audio");
          const button = msg.querySelector("button");
          HTMLMediaElement.prototype.play = function () { return Promise.resolve(); };
          button.click();
          const audio = [...document.querySelectorAll("audio")].find(
            (element) => element.src.includes("/turns/"),
          );
          return { attribute: button.dataset.audioUrl, src: audio ? audio.src : null };
        }"""
    )
    assert str(played["attribute"]).endswith("/api/sessions/s/turns/3/audio")
    assert str(played["src"]).endswith("/api/sessions/s/turns/3/audio"), (
        f"play used the audio the message was created with: {played}"
    )
