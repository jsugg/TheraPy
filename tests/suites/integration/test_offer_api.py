"""Framework-free HTTP contract tests for WebRTC offer negotiation."""

import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from tests.utils.type_contracts import HttpTestClient
from therapy.memory import MemoryStore
from therapy.server import app as app_module
from therapy.voice.contracts import (
    ConnectionConflict,
    EphemeralSession,
    OfferOrderingToken,
    PageRef,
    SessionTarget,
    VoiceFull,
    VoiceUnavailable,
    VoiceWarming,
    WebRTCAnswer,
    WebRTCOffer,
)
from therapy.voice.fence import DEFAULT_ACCOUNT_ID


@pytest.fixture(autouse=True)
def released_warming_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the startup warming gate open for these contract tests.

    In test mode the gate releases asynchronously after the voice-stack import
    (gate m34); `_prewarm_done` is a module global, so a fresh pytest process
    can see 503 on every offer before that task lands — a scheduling race, not
    a fact about the offer contract (gates m37/m38). Same pin as
    `test_reliability` / `test_server_observability`.
    """
    monkeypatch.setattr(app_module, "_prewarm_done", True)


@dataclass
class FakeVoiceGateway:
    """Record owned gateway calls without importing the Pipecat integration."""

    answer: WebRTCAnswer = WebRTCAnswer(sdp="answer-sdp", type="answer", pc_id="peer-1")
    error: Exception | None = None
    calls: list[tuple[WebRTCOffer, SessionTarget, OfferOrderingToken | None]] = field(
        default_factory=lambda: []
    )
    disconnected: list[str | None] = field(default_factory=lambda: [])
    owner_left: list[bool] = field(default_factory=lambda: [])
    pending_turn_ids: list[tuple[str, ...]] = field(default_factory=lambda: [])
    wait_for_departure: list[bool] = field(default_factory=lambda: [])
    pages: list[PageRef | None] = field(default_factory=lambda: [])
    closed: bool = False
    ephemeral: dict[str, EphemeralSession] = field(default_factory=lambda: {})

    def ephemeral_session(
        self, session_id: str, *, account_id: str = DEFAULT_ACCOUNT_ID
    ) -> EphemeralSession | None:
        del account_id
        return self.ephemeral.get(session_id)

    async def negotiate(
        self,
        offer: WebRTCOffer,
        target: SessionTarget,
        ordering: OfferOrderingToken | None = None,
    ) -> WebRTCAnswer:
        self.calls.append((offer, target, ordering))
        if self.error is not None:
            raise self.error
        return self.answer

    async def close(self) -> None:
        self.closed = True

    async def disconnect(
        self,
        peer_id: str | None,
        *,
        owner_left: bool = False,
        pending_turn_ids: tuple[str, ...] = (),
        wait_for_departure: bool = True,
        page: PageRef | None = None,
        account_id: str = DEFAULT_ACCOUNT_ID,
    ) -> bool:
        del account_id
        self.disconnected.append(peer_id)
        self.owner_left.append(owner_left)
        self.pending_turn_ids.append(pending_turn_ids)
        self.wait_for_departure.append(wait_for_departure)
        self.pages.append(page)
        return True


@pytest.fixture
def gateway_client(
    client: HttpTestClient,
) -> Iterator[tuple[HttpTestClient, FakeVoiceGateway]]:
    """Inject an owned fake gateway into the live FastAPI test application."""
    gateway = FakeVoiceGateway()
    app_module.app.dependency_overrides[app_module.get_voice_gateway] = lambda: gateway
    try:
        yield client, gateway
    finally:
        app_module.app.dependency_overrides.clear()


def test_offer_new_session_preserves_response_shape(
    gateway_client: tuple[HttpTestClient, FakeVoiceGateway],
) -> None:
    client, gateway = gateway_client

    response = client.post(
        "/api/offer?new_session=1", json={"sdp": "offer-sdp", "type": "offer"}
    )

    assert response.status_code == 200
    assert response.json() == {
        "sdp": "answer-sdp",
        "type": "answer",
        "pc_id": "peer-1",
        "session_id": None,
        "resumed": False,
        "turns": [],
        "persona": "luna",
        "owner_generation": None,
        "publication_watermark": None,
    }
    assert gateway.calls == [
        (
            WebRTCOffer(sdp="offer-sdp", type="offer"),
            SessionTarget(session_id=None, new_session=True),
            None,
        )
    ]


def test_an_offer_no_worker_can_take_yet_gets_the_retryable_refusal(
    gateway_client: tuple[HttpTestClient, FakeVoiceGateway],
) -> None:
    """Rule 5: the only 503 the client retries. Mutation: map it to the plain 503."""
    client, gateway = gateway_client
    gateway.error = VoiceWarming("no worker is warm")

    response = client.post(
        "/api/offer?new_session=1", json={"sdp": "offer-sdp", "type": "offer"}
    )

    assert response.status_code == 503
    assert response.json()["detail"] == {"reason": "warming", "message": "no worker is warm"}
    assert response.headers["Retry-After"] == "1"


def test_an_offer_past_the_last_place_says_that_the_house_is_full(
    gateway_client: tuple[HttpTestClient, FakeVoiceGateway],
) -> None:
    """Still `warming`, which every page out there retries, and `full` for one that knows it.
    Mutation: leave `full` out -> RED."""
    client, gateway = gateway_client
    gateway.error = VoiceFull("every place is taken")

    response = client.post("/api/offer?new_session=1", json={"sdp": "offer-sdp", "type": "offer"})

    assert response.status_code == 503
    assert response.json()["detail"] == {"reason": "warming", "message": "every place is taken", "full": True}
    assert response.headers["Retry-After"] == "1"


def test_offer_passes_page_ordering_to_the_gateway(
    gateway_client: tuple[HttpTestClient, FakeVoiceGateway],
) -> None:
    client, gateway = gateway_client

    response = client.post(
        "/api/offer?new_session=1&client_id=page-123&seq=7",
        json={"sdp": "offer-sdp", "type": "offer"},
    )

    assert response.status_code == 200
    assert gateway.calls[0][2] == OfferOrderingToken(client_id="page-123", sequence=7)


@pytest.mark.parametrize(
    "query",
    [
        "client_id=&seq=1",
        f"client_id={'x' * 65}&seq=1",
        "client_id=page_bad&seq=1",
        "client_id=page-1&seq=-1",
        "client_id=page-1&seq=not-an-int",
        "client_id=page-1",
        "seq=1",
    ],
)
def test_offer_rejects_invalid_page_ordering(
    gateway_client: tuple[HttpTestClient, FakeVoiceGateway], query: str
) -> None:
    client, gateway = gateway_client

    response = client.post(
        f"/api/offer?{query}", json={"sdp": "offer-sdp", "type": "offer"}
    )

    assert response.status_code == 422
    assert gateway.calls == []


def test_disconnect_voice_uses_owned_gateway(
    gateway_client: tuple[HttpTestClient, FakeVoiceGateway],
) -> None:
    client, gateway = gateway_client

    response = client.post("/api/voice/disconnect", params={"pc_id": "peer-1"})

    assert response.status_code == 200
    assert response.json() == {"disconnected": True}
    assert gateway.disconnected == ["peer-1"]
    assert gateway.wait_for_departure == [False]


def test_owner_left_disconnect_forwards_every_pending_turn(
    gateway_client: tuple[HttpTestClient, FakeVoiceGateway],
) -> None:
    """Repeated pending_turn values retain their wire order at the boundary."""
    client, gateway = gateway_client

    response = client.post(
        "/api/voice/disconnect",
        params=[
            ("owner_left", "true"),
            ("pc_id", "peer-1"),
            ("pending_turn", "turn-one"),
            ("pending_turn", "turn-two"),
        ],
    )

    assert response.status_code == 200
    assert gateway.pending_turn_ids == [("turn-one", "turn-two")]


def test_an_owner_left_names_its_page_and_how_far_its_attempts_got(
    gateway_client: tuple[HttpTestClient, FakeVoiceGateway],
) -> None:
    """C2 §5.1, §7 item 1: the page and its sequence reach main as one value."""
    client, gateway = gateway_client

    response = client.post(
        "/api/voice/disconnect",
        params={"owner_left": "true", "client_id": "page-1", "seq": "3"},
    )

    assert response.status_code == 200
    assert gateway.pages == [PageRef("page-1", 3)]


def test_a_plain_hang_up_names_its_page_as_a_cross_check(
    gateway_client: tuple[HttpTestClient, FakeVoiceGateway],
) -> None:
    """C2 §7 item 2: the page, with no sequence, beside the peer it names."""
    client, gateway = gateway_client

    response = client.post(
        "/api/voice/disconnect", params={"pc_id": "peer-1", "client_id": "page-1"}
    )

    assert response.status_code == 200
    assert gateway.pages == [PageRef("page-1")]


def test_a_hang_up_from_before_page_ids_names_no_page(
    gateway_client: tuple[HttpTestClient, FakeVoiceGateway],
) -> None:
    """LD2: a cached page's owner-left is still taken, as one naming no page."""
    client, gateway = gateway_client

    response = client.post("/api/voice/disconnect", params={"owner_left": "true"})

    assert response.status_code == 200
    assert gateway.pages == [None]


@pytest.mark.parametrize(
    "params",
    [
        {"owner_left": "true", "client_id": "page-1"},
        {"owner_left": "true", "seq": "1"},
        {"pc_id": "peer-1", "client_id": "page-1", "seq": "1"},
        {"owner_left": "true", "client_id": "page 1", "seq": "1"},
        {"owner_left": "true", "client_id": "page-1", "seq": "-1"},
        {"pc_id": "peer-1", "client_id": "p" * 65},
    ],
)
def test_a_hang_up_with_a_malformed_page_is_refused_at_the_boundary(
    gateway_client: tuple[HttpTestClient, FakeVoiceGateway],
    params: dict[str, str],
) -> None:
    client, gateway = gateway_client

    response = client.post("/api/voice/disconnect", params=params)

    assert response.status_code == 422, response.text
    assert gateway.disconnected == []


def test_offer_automatically_resumes_and_enriches_transcript_in_order(
    data_dir: Path, gateway_client: tuple[HttpTestClient, FakeVoiceGateway]
) -> None:
    client, gateway = gateway_client
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "es", "Primero")
    store.add_turn(session_id, "assistant", "text", "es", "Segundo")
    # Launch may resume only an unfinalized session; finalized sessions must
    # stay in the sessions drawer and never auto-open.

    response = client.post("/api/offer", json={"sdp": "offer-sdp", "type": "offer"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["session_id"] == session_id
    assert payload["resumed"] is True
    assert [turn["text"] for turn in payload["turns"]] == ["Primero", "Segundo"]
    assert gateway.calls[0][1] == SessionTarget(
        session_id=session_id, new_session=False, persona="luna"
    )


def test_offer_carries_the_chosen_persona_into_a_new_conversation(
    gateway_client: tuple[HttpTestClient, FakeVoiceGateway],
) -> None:
    """The picker's choice has to reach the pipeline that builds the prompt.

    A new conversation is where the persona is chosen; if the offer drops it,
    every fresh conversation is answered by the default whatever the owner
    picked. It rides the request additively, alongside new_session.
    """
    client, gateway = gateway_client

    response = client.post(
        "/api/offer?new_session=1&persona=nico",
        json={"sdp": "offer-sdp", "type": "offer"},
    )

    assert response.status_code == 200
    assert response.json()["persona"] == "nico"
    assert gateway.calls[0][1] == SessionTarget(
        session_id=None, new_session=True, persona="nico"
    )


def test_a_resumed_conversation_keeps_its_original_persona(
    data_dir: Path, gateway_client: tuple[HttpTestClient, FakeVoiceGateway]
) -> None:
    """Reopening a conversation answers as the character it began with.

    The picker is a new-conversation choice. A session that opened as Nico is
    resumed as Nico even if the picker now reads Luna: the stored persona wins
    over whatever the client sends, because the conversation's identity is fixed
    at its first turn, not renegotiated on reconnect.
    """
    client, gateway = gateway_client
    store = MemoryStore(data_dir)
    session_id = store.create_session(persona="nico")
    store.add_turn(session_id, "user", "text", "es", "Primero")

    # The client reopens it with the picker since moved to Luna; stored Nico
    # has to win over the request.
    response = client.post(
        "/api/offer?persona=luna", json={"sdp": "offer-sdp", "type": "offer"}
    )

    assert response.status_code == 200
    assert response.json()["session_id"] == session_id
    # The answer carries the stored persona so the client renders the resumed
    # transcript as the character that spoke it, not the picker's current read.
    assert response.json()["persona"] == "nico"
    assert gateway.calls[0][1] == SessionTarget(
        session_id=session_id, new_session=False, persona="nico"
    )


def test_a_live_ephemeral_session_survives_an_immediate_reconnect(
    data_dir: Path, gateway_client: tuple[HttpTestClient, FakeVoiceGateway]
) -> None:
    """An active pre-persistence session remains the reconnect target."""
    client, gateway = gateway_client
    store = MemoryStore(data_dir)
    session_id = uuid.uuid4().hex
    gateway.ephemeral[session_id] = EphemeralSession(persona="nico")

    assert not store.has_session(session_id)
    response = client.post(
        f"/api/offer?session={session_id}&persona=luna",
        json={"sdp": "offer-sdp", "type": "offer"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["session_id"] == session_id
    assert payload["resumed"] is False
    assert payload["turns"] == []
    assert payload["persona"] == "nico"
    assert not store.has_session(session_id)
    target = gateway.calls[0][1]
    assert target.session_id == session_id
    assert target.new_session is False
    assert target.persona == "nico"
    assert target.materialization_capability is not None


def test_offer_explicit_session_wins_over_automatic_resume(
    data_dir: Path, gateway_client: tuple[HttpTestClient, FakeVoiceGateway]
) -> None:
    client, gateway = gateway_client
    store = MemoryStore(data_dir)
    explicit = store.create_session()
    store.add_turn(explicit, "user", "text", "pt", "Escolhida")
    store.end_session(explicit, "Resumo")
    newest = store.create_session()
    store.add_turn(newest, "user", "text", "en", "Newer")
    store.end_session(newest, "Summary")

    response = client.post(
        f"/api/offer?session={explicit}",
        json={"sdp": "offer-sdp", "type": "offer"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["session_id"] == explicit
    assert payload["resumed"] is True
    assert [turn["text"] for turn in payload["turns"]] == ["Escolhida"]
    assert gateway.calls[0][1] == SessionTarget(
        session_id=explicit, new_session=False, persona="luna"
    )


def test_an_unused_conversation_id_is_opened_as_itself(
    data_dir: Path, gateway_client: tuple[HttpTestClient, FakeVoiceGateway]
) -> None:
    """A page that kept work for a conversation the server never stored, past the
    grace, offers its id again: the conversation opens under that id, empty, as a
    new one would, so what the page kept for it still has somewhere to land."""
    client, gateway = gateway_client
    store = MemoryStore(data_dir)
    session_id = uuid.uuid4().hex

    response = client.post(
        f"/api/offer?session={session_id}&persona=nico",
        json={"sdp": "offer-sdp", "type": "offer"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["session_id"] == session_id
    assert payload["resumed"] is False
    assert payload["turns"] == []
    assert payload["persona"] == "nico"
    assert not store.has_session(session_id)
    target = gateway.calls[0][1]
    assert target.session_id == session_id
    assert target.new_session is False
    assert target.persona == "nico"
    assert target.materialization_capability is not None


@pytest.mark.parametrize(
    "explicit",
    [
        "unknown",
        "3F2A9C4E1B7D4E8A9C0F6B5D2E1A7C3B",
        "3f2a9c4e-1b7d-4e8a-9c0f-6b5d2e1a7c3b",
        "0" * 31,
    ],
)
def test_an_ill_formed_unknown_conversation_id_still_opens_a_fresh_one(
    explicit: str, gateway_client: tuple[HttpTestClient, FakeVoiceGateway]
) -> None:
    client, gateway = gateway_client

    response = client.post(
        f"/api/offer?session={explicit}", json={"sdp": "offer-sdp", "type": "offer"}
    )

    assert response.status_code == 200
    assert response.json()["session_id"] is None
    assert gateway.calls[0][1] == SessionTarget(session_id=None, new_session=True)


def test_offer_unknown_explicit_session_opens_fresh_session(
    gateway_client: tuple[HttpTestClient, FakeVoiceGateway],
) -> None:
    client, gateway = gateway_client

    response = client.post(
        "/api/offer?session=unknown",
        json={"sdp": "offer-sdp", "type": "offer"},
    )

    assert response.status_code == 200
    assert response.json()["session_id"] is None
    assert response.json()["resumed"] is False
    assert response.json()["turns"] == []
    assert gateway.calls[0][1] == SessionTarget(session_id=None, new_session=True)


@pytest.mark.parametrize(
    ("content", "content_type", "status"),
    [
        (b"not-json", "application/json", 400),
        (b"[]", "application/json", 422),
        (b'{"type":"offer"}', "application/json", 422),
        (b'{"sdp":"x","type":"answer"}', "application/json", 422),
        (b'{"sdp":1,"type":"offer"}', "application/json", 422),
        (b'{"sdp":"x","type":"offer","unexpected":true}', "application/json", 422),
    ],
)
def test_offer_rejects_invalid_envelopes(
    gateway_client: tuple[HttpTestClient, FakeVoiceGateway],
    content: bytes,
    content_type: str,
    status: int,
) -> None:
    client, gateway = gateway_client

    response = client.post(
        "/api/offer", content=content, headers={"Content-Type": content_type}
    )

    assert response.status_code == status
    assert gateway.calls == []


def test_offer_rejects_oversized_request_before_parsing(
    gateway_client: tuple[HttpTestClient, FakeVoiceGateway],
) -> None:
    client, gateway = gateway_client
    oversized = b"{" + b'"sdp":"' + b"x" * (256 * 1024) + b'","type":"offer"}'

    response = client.post(
        "/api/offer",
        content=oversized,
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 413
    assert gateway.calls == []


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (ConnectionConflict("peer conflict"), 409),
        (VoiceUnavailable("voice unavailable"), 503),
    ],
)
def test_offer_maps_owned_gateway_errors_to_stable_responses(
    gateway_client: tuple[HttpTestClient, FakeVoiceGateway],
    error: Exception,
    status: int,
) -> None:
    client, gateway = gateway_client
    gateway.error = error

    response = client.post("/api/offer", json={"sdp": "offer-sdp", "type": "offer"})

    assert response.status_code == status
    assert response.json() == {"detail": str(error)}


def test_offer_uses_the_browsers_crisis_country(
    gateway_client: tuple[HttpTestClient, FakeVoiceGateway],
) -> None:
    client, gateway = gateway_client
    assert client.post("/api/timezone", json={"timezone": "America/Manaus"}).status_code == 200
    response = client.post(
        "/api/offer?new_session=1", json={"sdp": "offer-sdp", "type": "offer"}
    )
    assert response.status_code == 200
    assert gateway.calls[0][1].crisis_country == "BR"


def test_offer_uses_the_confirmed_location_even_when_the_cookie_has_moved(
    gateway_client: tuple[HttpTestClient, FakeVoiceGateway],
) -> None:
    client, gateway = gateway_client
    assert client.post("/api/timezone", json={"timezone": "America/Manaus"}).status_code == 200
    response = client.post(
        "/api/offer?new_session=1", json={"sdp": "offer-sdp", "type": "offer"},
        headers={"X-Therapy-Confirmed-Crisis-Country": "CA-NU"},
    )
    assert response.status_code == 200
    assert gateway.calls[0][1].crisis_country == "CA-NU"
