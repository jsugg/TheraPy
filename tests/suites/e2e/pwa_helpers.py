from collections.abc import Callable, Mapping
from typing import cast

from playwright.sync_api import Page

from tests.suites.e2e.voice_helpers import V62_CAPTURE_PROBE
from therapy.observability.interactions import JsonValue, require_json_object


def dispatch_event(
    locator: object, event_type: str, event_init: Mapping[str, object]
) -> None:
    """Dispatch a typed event through Playwright's partially typed locator API."""
    dispatch = getattr(locator, "dispatch_event", None)
    assert callable(dispatch)
    cast(Callable[[str, dict[str, object]], None], dispatch)(
        event_type, dict(event_init)
    )


def install_data_channel_probe(page: Page) -> None:
    """Capture client data-channel messages without changing their wire shape."""
    page.add_init_script(
        """
        window.__dcMessages = [];
        window.__dcSent = [];
        const origCreate = RTCPeerConnection.prototype.createDataChannel;
        RTCPeerConnection.prototype.createDataChannel = function (...args) {
          const channel = origCreate.apply(this, args);
          const origSend = channel.send.bind(channel);
          channel.send = (data) => {
            try { window.__dcSent.push(JSON.parse(data)); } catch (e) {}
            return origSend(data);
          };
          channel.addEventListener('message', (event) => {
            try { window.__dcMessages.push(JSON.parse(event.data)); } catch (e) {}
          });
          return channel;
        };
        window.__voiceEvents = [];
        for (const name of ['therapy:voice-start', 'therapy:voice-end']) {
          document.addEventListener(name, (event) => {
            window.__voiceEvents.push(
              `${name.slice(8)}:${JSON.stringify(event.detail ?? null)}`
            );
          });
        }
        // capture-v62 dispatches neither: its gestures as its capture worker receives them.
        (window.__v62CaptureListeners ||= []).push((record) => {
          if (record.kind === 'start') {
            window.__voiceEvents.push(`voice-start:${JSON.stringify({mode: record.mode})}`);
          } else if (record.kind === 'end') {
            window.__voiceEvents.push(`voice-end:${JSON.stringify(
              {cancelled: record.cancelled, lifecycle: record.lifecycle})}`);
          }
        });
        """
        + V62_CAPTURE_PROBE
    )


def open_claim_editors(page: Page) -> list[dict[str, object]]:
    """Every inline claim editor on the page, and which claim it sits under.

    Read only when a `fill` has already timed out. The three faults that produce
    that timeout are told apart by *where* the editors are, not by how many:
    none anywhere means the list was rebuilt out from under the editor; one on a
    different claim means the sheet acted on the wrong item; one here without a
    textarea means the editor itself was built incomplete.
    """
    return cast(
        "list[dict[str, object]]",
        page.evaluate(
            """() => [...document.querySelectorAll(".claim-inline-editor")].map(
                (editor) => ({
                    underClaim: (editor.closest(".model-item")?.textContent || "")
                        .trim().slice(0, 120),
                    hasTextarea: Boolean(editor.querySelector("textarea")),
                })
            )"""
        ),
    )


def agent_turn(
    page: Page, e2e_server: str, text: str, *, finalize: bool
) -> dict[str, JsonValue]:
    response = page.request.post(
        f"{e2e_server}/api/testing/agent/turn",
        data={"text": text, "language": "en", "finalize": finalize},
    )
    assert response.ok, response.text()
    payload: object = response.json()
    return require_json_object(payload, "agent turn response")
