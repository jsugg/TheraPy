"""What an answer notification is allowed to say, and where it points.

A push payload leaves the machine and crosses a third party's service before it
reaches the owner's device. Whatever it carries is what leaks, so these are the
tests that say what may be in it: navigation and opaque ids, never a word of
what was written.

The second half is about arriving at all. A digest already stands under its own
notification tag, and in the Notifications API a repeated tag REPLACES rather
than adds — so an answer that borrowed the digest's tag would land as a silent
edit to a notification the owner had already ignored. The tag is asserted here
rather than only in the browser because it is the payload's business to be
distinguishable.
"""

from __future__ import annotations

import json
from typing import Any, cast

from therapy.dialogue.outreach import answer_payload, digest_payload


def _decoded(payload: str) -> dict[str, Any]:
    return cast("dict[str, Any]", json.loads(payload))


def test_an_answer_push_names_the_conversation_holding_the_answer() -> None:
    payload = _decoded(answer_payload("f3a9c1"))

    assert payload["type"] == "answer_available"
    assert payload["session_id"] == "f3a9c1"
    # The tap has to land in the conversation the answer is in. Sending the
    # owner to the workspace instead is the digest's destination, and it makes
    # the notification a hint rather than an answer.
    assert payload["url"] == "/#session/f3a9c1"


def test_an_answer_push_carries_no_word_of_the_answer() -> None:
    payload = _decoded(answer_payload("f3a9c1"))

    # An allowlist, not a search for known-bad text: a payload that grows a
    # field later should fail this rather than quietly start carrying it.
    assert set(payload) == {"title", "type", "url", "session_id"}
    assert payload["title"] == "TheraPy"


def test_the_scheduled_digest_payload_is_unchanged() -> None:
    payload = _decoded(digest_payload("job-17"))

    assert payload["type"] == "reflection_available"
    assert payload["job_id"] == "job-17"
    assert payload["url"] == "/#model"
    assert set(payload) == {"title", "type", "url", "job_id"}


def test_the_two_kinds_of_push_are_told_apart_by_their_own_field() -> None:
    # The service worker decides tag, body and destination from `type`. If the
    # two ever shared it, one notification would overwrite the other on the
    # device and the loss would be invisible from the server.
    assert _decoded(answer_payload("s1"))["type"] != _decoded(digest_payload("j1"))["type"]
