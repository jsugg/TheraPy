"""The supervised server's inference service, frozen and read from the host.

Beside the lane's conftest rather than in it, as `spoken.py` is: the inference
lanes of AC-15 import these, with the speaking and log-reading helpers the slow
voice carriers share, and importing out of a conftest loads it twice.
The routes are the test-only ones `therapy.server.stall_fault` adds under
`THERAPY_E2E_STALL_FAULT=1`; they reach the service on a connection of their
own, never on the one the voice uses.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from therapy.server.stall_fault import (
    INFERENCE_HELLO_PATH,
    INFERENCE_STALL_FAULT_PATH,
    INFERENCE_SYNTHESIS_STALL_PATH,
)

if TYPE_CHECKING:
    from playwright.sync_api import Page

__all__ = [
    "ANSWER_BUDGET_MS",
    "SPEAKING_MS",
    "be_answered",
    "client_turn_id",
    "first_record",
    "hold_the_inference_loop",
    "inference_hello",
    "log_offset",
    "readiness",
    "records",
    "say_the_sentence",
    "stall_the_next_synthesis_batch",
]

#: How long the host waits on a hold's answer beyond the hold itself.
_ANSWER_SLACK_S: Final = 60.0

#: How long the microphone is held for one spoken sentence.
SPEAKING_MS: Final = 6_500
#: The longest a real reply on this lane may take to be answered.
ANSWER_BUDGET_MS: Final = 120_000
_POLL_S: Final = 0.25

_SESSION_TURNS: Final = """
async (sessionId) => {
  const response = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`);
  if (!response.ok) return { status: response.status, turns: [] };
  const detail = await response.json();
  return {
    status: response.status,
    turns: (detail.turns || []).map((turn) => ({
      role: turn.role,
      clientTurnId: turn.client_turn_id ?? null,
      hasAudio: Boolean(turn.has_audio),
    })),
  };
}
"""


def records(path: Path, start: int = 0, end: int | None = None) -> list[dict[str, Any]]:
    """Every JSON record of the log in `[start, end)` bytes, read from its brace.

    The harness writes stderr into the same file as stdout, so a record can
    follow unterminated stderr text on its line.
    """
    with path.open("rb") as handle:
        handle.seek(start)
        raw = handle.read() if end is None else handle.read(end - start)
    parsed: list[dict[str, Any]] = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        brace = line.find("{")
        if brace < 0:
            continue
        try:
            value: object = json.loads(line[brace:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            parsed.append(cast("dict[str, Any]", value))
    return parsed


def hold_the_inference_loop(
    server: str, kind: str, seconds: float
) -> tuple[int, dict[str, Any]]:
    """Freeze the inference loop; the route's status and body once it answers.

    200 carries the hold's witnesses; 502 `inference_lost` is a service killed
    before its hold ended.
    """
    request = urllib.request.Request(
        f"{server}{INFERENCE_STALL_FAULT_PATH}",
        data=json.dumps({"kind": kind, "seconds": seconds}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(
            request, timeout=seconds + _ANSWER_SLACK_S
        ) as answer:
            return answer.status, cast("dict[str, Any]", json.loads(answer.read()))
    except urllib.error.HTTPError as failure:
        return failure.code, cast("dict[str, Any]", json.loads(failure.read()))


def stall_the_next_synthesis_batch(
    server: str,
    session_id: str,
    seconds: float,
    *,
    queued_behind_s: float | None = None,
) -> tuple[int, dict[str, Any]]:
    """Hold one conversation's next live reply batch until its cancel, then `seconds`.

    With `queued_behind_s`, also until that long after another conversation's
    request queued behind it. 200 once the service has armed it; 502
    `inference_refused` when it would not.
    """
    body: dict[str, object] = {"session_id": session_id, "seconds": seconds}
    if queued_behind_s is not None:
        body["queued_behind_s"] = queued_behind_s
    request = urllib.request.Request(
        f"{server}{INFERENCE_SYNTHESIS_STALL_PATH}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=_ANSWER_SLACK_S) as answer:
            return answer.status, cast("dict[str, Any]", json.loads(answer.read()))
    except urllib.error.HTTPError as failure:
        return failure.code, cast("dict[str, Any]", json.loads(failure.read()))


def inference_hello(server: str) -> dict[str, Any]:
    """The service's own `hello`: its pid, warmth and model states."""
    with urllib.request.urlopen(
        f"{server}{INFERENCE_HELLO_PATH}", timeout=30
    ) as answer:
        assert answer.status == 200, f"the hello route answered {answer.status}"
        return cast("dict[str, Any]", json.loads(answer.read()))


def readiness(server: str) -> dict[str, Any]:
    """The server's `/ready` checks."""
    with urllib.request.urlopen(f"{server}/ready", timeout=10) as answer:
        return cast("dict[str, Any]", json.loads(answer.read())["checks"])


def log_offset(path: Path) -> int:
    """Where the log ends now: a window's start."""
    with path.open("rb") as log:
        log.seek(0, os.SEEK_END)
        return log.tell()


def say_the_sentence(page: Page) -> None:
    """Hold the microphone through one rendition of the fake capture's sentence."""
    box = page.locator("#mic").bounding_box()
    assert box is not None, "the microphone button was not on screen to press"
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.down()
    page.wait_for_timeout(SPEAKING_MS)
    page.mouse.up()


def be_answered(page: Page, turn: str, *, timeout_ms: int = ANSWER_BUDGET_MS) -> int:
    """Speak once and wait for the reply's bubble; the index it took."""
    already = page.locator(".msg.assistant").count()
    say_the_sentence(page)
    try:
        page.wait_for_function(
            "(already) => document.querySelectorAll('.msg.assistant').length > already",
            arg=already,
            timeout=timeout_ms,
        )
    except PlaywrightTimeoutError:
        raise AssertionError(
            f"{turn} was never answered; a lane failure, not a pass"
        ) from None
    return already


def first_record(
    log_path: Path,
    start: int,
    wanted: Callable[[dict[str, Any]], bool],
    ceiling_s: float,
    *,
    on_close: Callable[[int], None] | None = None,
    absolute_deadline: float | None = None,
) -> dict[str, Any] | None:
    """Wait for the first wanted record, optionally reporting its closed read window.

    `on_close` receives the decisive read's exclusive byte end. Capture that
    boundary before reading, so later appends cannot enter the closed window.
    Callers without it retain the existing open-ended read behavior.

    `absolute_deadline` opts into a strict observation window on this host's
    monotonic clock. Only byte ends acquired by that deadline are admissible.
    A delayed wake or slow byte-end read closes at the last safe end, even when
    the excluded bytes may have existed earlier. Parsing a safe snapshot may
    finish later; it never reads bytes beyond that snapshot.
    """
    if absolute_deadline is not None:
        safe_end = start
        while True:
            if time.monotonic() >= absolute_deadline:
                if on_close is not None:
                    on_close(safe_end)
                return None
            candidate_end = log_offset(log_path)
            if time.monotonic() > absolute_deadline:
                if on_close is not None:
                    on_close(safe_end)
                return None
            safe_end = candidate_end
            found = next(
                (r for r in records(log_path, start, safe_end) if wanted(r)), None
            )
            remaining_s = absolute_deadline - time.monotonic()
            if found is not None or remaining_s <= 0:
                if on_close is not None:
                    on_close(safe_end)
                return found
            time.sleep(min(_POLL_S, remaining_s))
    deadline = time.monotonic() + ceiling_s
    while True:
        end = log_offset(log_path) if on_close is not None else None
        found = next((r for r in records(log_path, start, end) if wanted(r)), None)
        if found is not None or time.monotonic() >= deadline:
            if on_close is not None and end is not None:
                on_close(end)
            return found
        time.sleep(_POLL_S)


def client_turn_id(page: Page, session_id: str, ordinal: int) -> str:
    """The client turn id of my `ordinal`-th stored user turn in the conversation."""
    deadline = time.monotonic() + ANSWER_BUDGET_MS / 1000
    while True:
        detail: dict[str, Any] = page.evaluate(_SESSION_TURNS, session_id)
        users = [turn for turn in detail["turns"] if turn["role"] == "user"]
        if len(users) > ordinal and users[ordinal]["clientTurnId"]:
            return str(users[ordinal]["clientTurnId"])
        assert time.monotonic() < deadline, (
            f"user turn {ordinal} of {session_id} was never stored with its "
            f"client turn id: {detail}"
        )
        time.sleep(_POLL_S)
