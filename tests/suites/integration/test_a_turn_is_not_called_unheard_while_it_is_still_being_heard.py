"""The server must not guess a voice message was unintelligible while it works.

Two answers can be given about a spoken turn. One is the truth, and it comes
from the recogniser at the end of the turn: either there were words, and they
are stored and confirmed, or there were none, and the turn is refused. The other
is a backstop, for the turn that reaches neither answer because it was lost
somewhere inside the pipeline — without it the owner is left holding a recording
behind a bubble that never stops saying it is waiting.

The backstop used to be a fixed clock, and every value was wrong. At eight
seconds it fired while the truth was still coming: a cold server warming its
recall model starved the recogniser of the CPU it needed, and the words arrived
at sixteen. So the owner was told "I could not make out any words" about a
sentence that was heard perfectly, and then shown that same sentence again in a
second bubble underneath the refusal — both bubbles the same message, one of
them a lie. Raised to sixty it never fired early and left the owner watching an
unresolved bubble for a minute instead, which from where they sit is an app that
does not work.

It measures quiet now rather than age, so a reply still being written is never
given up on however long it takes. That leaves exactly one relationship neither
lane can see on its own, and it is what this file guards: the server has to have
spoken before the phone stops waiting and sends the whole recording again.
"""

from __future__ import annotations

import re
from pathlib import Path

from therapy.integrations.pipecat import pipeline


def _client_constant(source: str, name: str) -> float:
    """One `const NAME = <number>;` from the client, by name."""
    match = re.search(rf"^const {name} = (\d+(?:\.\d+)?);", source, re.MULTILINE)
    assert match is not None, f"the client no longer declares {name}"
    return float(match.group(1))


def _server_quiet_window_seconds() -> float:
    """How long nothing may happen about a turn before the server speaks for it."""
    value: object = vars(pipeline).get("_TURN_NO_PROGRESS_S")
    assert isinstance(value, (int, float)), (
        "the server no longer has a backstop for a turn that reaches no answer"
    )
    return float(value)


def test_the_server_speaks_before_my_phone_sends_the_recording_again(
    repo_root: Path,
) -> None:
    """The point: I hear about my message before my phone has to ask twice.

    A resend is the whole recording again, over a connection the owner may be
    paying for, landing on a server that then has to work out it is not somebody
    starting to speak. It exists for the message that never arrived, and the
    only reason it would fire about a message that did arrive is that nobody
    said anything in time. Nothing is happening to that turn — that is the
    premise of the wait — so there is nothing to be gained by staying quiet
    through it.
    """
    client = (repo_root / "src/therapy/server/static/app.js").read_text(
        encoding="utf-8"
    )
    waits_before_resending = _client_constant(client, "AUDIO_TURN_ACK_DEADLINE_MS")
    quiet_window = _server_quiet_window_seconds()

    assert quiet_window < waits_before_resending / 1000, (
        f"nothing is happening about my message and the server says so after "
        f"{quiet_window:.0f}s, by which time my phone has already spent "
        f"{waits_before_resending / 1000:.0f}s and sent the whole recording again"
    )
