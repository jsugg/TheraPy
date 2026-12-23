"""An answer a conversation reports reaches the owner's device through main (C2 LD17).

`voice/push.py`'s ledger decides and `dialogue/outreach.py` sends; the only thing
joining them is the notifier the server installs. The departure carrier counts
attempts of any outcome, so a ledger left without its notifier still reads as pushed
there: this watches the send. Real from `install_answer_ledger` to the proactivity
service, and only the network call is a double. Mutation: delete the install -> the
default ledger has no notifier -> nothing is sent -> RED.

Container half: it builds the server's real gateway, which reaches pipecat.
"""

from __future__ import annotations

import asyncio
import io
import json
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest

from therapy.server import app as app_mod
from therapy.voice import push
from therapy.voice.push import Landing

pytestmark = [pytest.mark.needs_pipecat]

_SLOT = "peer-a:0f1e"
_WITHIN_S = 5.0


@pytest.fixture
def server_singletons(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """The process-wide ledger and gateway as a server start finds them."""
    del data_dir  # the fixture's isolation is its effect
    monkeypatch.setattr(push, "_ledger", None)
    monkeypatch.setattr(app_mod, "_voice_gateway", None)
    app_mod.proactivity_service.cache_clear()
    yield
    app_mod.proactivity_service.cache_clear()


@pytest.mark.usefixtures("server_singletons")
def test_a_landing_on_a_departing_slot_reaches_the_owners_device(
    broad_log: io.StringIO,
) -> None:
    session_id = uuid.uuid4().hex
    delivered: list[tuple[str, str]] = []

    def network(
        subscription: dict[str, object], payload: str, /, *, urgency: str = "normal", ttl: int = 0
    ) -> None:
        del subscription
        delivered.append((payload, urgency))

    app_mod._construct_the_voice_gateway()  # pyright: ignore[reportPrivateUsage]
    service = app_mod.proactivity_service()
    service.push_sender = network
    service.subscribe("https://push.example/device", "p256dh-key", "auth-key")

    async def scenario() -> None:
        ledger = push.answer_ledger()
        ledger.departing(_SLOT, quiet=False)
        ledger.landed(Landing(slot=_SLOT, sequence=1, session_id=session_id))
        ledger.departed(_SLOT)
        await asyncio.wait_for(ledger.settled(_SLOT), _WITHIN_S)

    asyncio.run(scenario())

    records = [
        cast("dict[str, object]", json.loads(line))
        for line in broad_log.getvalue().splitlines()
    ]
    pushes = [
        (record.get("outcome"), record.get("count"))
        for record in records
        if record.get("event.name") == "voice.answer_push"
    ]
    print(f"[push] delivered={delivered} pushes={pushes}")
    assert len(delivered) == 1, "the answer reached no device"
    ((payload, urgency),) = delivered
    assert f"/#session/{session_id}" in payload
    assert urgency == "high"
    assert pushes == [("success", 1)]
