"""An invited account talks to the app as the owner does, on its own data alone.

Its offer names its own account and data root to the gateway, its candidates and
hang-ups reach only the calls it offered, and its retries only its own recordings.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

import pytest

from tests.suites.integration import test_accounts_api
from tests.suites.integration.test_accounts_api import Accounts
from tests.suites.integration.test_offer_api import released_warming_gate
from therapy.accounts.catalog import catalog_for
from therapy.accounts.policy import LOCK_EXEMPT, OWNER_ROUTES, access_for
from therapy.accounts.scope import acting_for, current_data_dir
from therapy.memory import MemoryStore
from therapy.memory.finalizer import FinalizesHere
from therapy.server import app as app_module
from therapy.voice.contracts import (
    EphemeralSession,
    LaneCounts,
    OfferOrderingToken,
    PageRef,
    SessionTarget,
    WebRTCAnswer,
    WebRTCIceCandidate,
    WebRTCOffer,
)
from therapy.voice.fence import DEFAULT_ACCOUNT_ID

pytestmark = pytest.mark.integration

accounts = test_accounts_api.accounts
__all__ = ["released_warming_gate"]

OFFER = {"sdp": "offer-sdp", "type": "offer"}
CANDIDATE = {"candidate": "candidate:1 1 udp 1 192.0.2.1 9 typ host", "sdpMid": "0"}
VOICE_ROUTES = (
    ("POST", "/api/offer"),
    ("POST", "/api/voice/candidate"),
    ("POST", "/api/voice/disconnect"),
    ("GET", "/api/ice-config"),
    ("POST", "/api/sessions/{session_id}/voice-retry"),
)
ADMIN_ROUTES = (
    ("*", "/api/testing/{rest:path}"),
    ("GET", "/api/auth/invitations"),
    ("POST", "/api/auth/invitations"),
    ("DELETE", "/api/auth/invitations/{invitation_id}"),
    ("GET", "/api/auth/accounts"),
    ("POST", "/api/auth/accounts/{account_id}/disable"),
    ("DELETE", "/api/auth/accounts/{account_id}"),
    ("GET", "/openapi.json"),
    ("GET", "/docs"),
    ("GET", "/docs/oauth2-redirect"),
    ("GET", "/redoc"),
)


@dataclass
class AccountGateway:
    """Knows each peer under the account that offered it, as the dispatcher does."""

    offers: list[SessionTarget] = field(default_factory=lambda: [])
    peers: set[tuple[str, str]] = field(default_factory=lambda: set())
    candidates: list[tuple[str, str]] = field(default_factory=lambda: [])
    hang_ups: list[tuple[str, str | None]] = field(default_factory=lambda: [])
    ephemeral: dict[tuple[str, str], EphemeralSession] = field(default_factory=lambda: {})
    asked_ephemeral: list[tuple[str, str]] = field(default_factory=lambda: [])

    async def negotiate(
        self,
        offer: WebRTCOffer,
        target: SessionTarget,
        ordering: OfferOrderingToken | None = None,
    ) -> WebRTCAnswer:
        del offer, ordering
        self.offers.append(target)
        pc_id = f"peer-{len(self.offers)}"
        self.peers.add((target.account_id, pc_id))
        return WebRTCAnswer(sdp="answer-sdp", type="answer", pc_id=pc_id)

    async def add_ice_candidate(
        self,
        peer_id: str,
        candidate: WebRTCIceCandidate,
        *,
        account_id: str = DEFAULT_ACCOUNT_ID,
    ) -> bool:
        del candidate
        self.candidates.append((account_id, peer_id))
        return (account_id, peer_id) in self.peers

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
        del owner_left, pending_turn_ids, wait_for_departure, page
        self.hang_ups.append((account_id, peer_id))
        return (account_id, peer_id or "") in self.peers

    def ephemeral_session(
        self, session_id: str, *, account_id: str = DEFAULT_ACCOUNT_ID
    ) -> EphemeralSession | None:
        self.asked_ephemeral.append((account_id, session_id))
        return self.ephemeral.get((account_id, session_id))

    async def close(self) -> None:
        return None


@pytest.fixture
def gateway(monkeypatch: pytest.MonkeyPatch) -> Iterator[AccountGateway]:
    monkeypatch.setattr(app_module, "_peer_sign_ins", {})
    fake = AccountGateway()
    app_module.app.dependency_overrides[app_module.get_voice_gateway] = lambda: fake
    try:
        yield fake
    finally:
        app_module.app.dependency_overrides.clear()


def _member_id(data_dir: Path, member_root: Path) -> str:
    del data_dir
    return member_root.name


def _failed_recording(root: Path | None) -> tuple[str, int]:
    store = MemoryStore(root)
    session = uuid4().hex
    store.accept_voice_intake(session, "recording", b"\x15\x00" * 12, 16_000)
    claimed = store.claim_voice_intake("recording", claimant="failed-worker")
    assert claimed is not None
    assert claimed.claim_token is not None
    assert store.finish_voice_intake("recording", "failed", claim_token=claimed.claim_token)
    failed = store.voice_intake("recording")
    assert failed is not None
    return session, failed.revision


@pytest.mark.parametrize(("method", "template"), VOICE_ROUTES)
def test_voice_is_an_accounts_route_and_no_longer_the_owners_alone(
    method: str, template: str
) -> None:
    path = re.sub(r"\{[^}]+\}", "x", template)

    assert (method, template) not in OWNER_ROUTES
    assert access_for(method, path) == "account"


@pytest.mark.parametrize(("method", "template"), ADMIN_ROUTES)
def test_account_management_testing_and_api_docs_stay_the_owners(
    method: str, template: str
) -> None:
    path = re.sub(r"\{[^}]+\}", "x", template)

    assert (method, template) in OWNER_ROUTES
    assert access_for("GET" if method == "*" else method, path) == "owner"


def test_a_locked_sign_in_may_still_end_its_call_whoever_it_is() -> None:
    assert ("POST", "/api/voice/disconnect") in LOCK_EXEMPT
    assert ("POST", "/api/voice/candidate") not in LOCK_EXEMPT
    assert ("POST", "/api/offer") not in LOCK_EXEMPT


def test_an_invited_account_reaches_every_voice_route(
    accounts: Accounts, gateway: AccountGateway
) -> None:
    member = accounts.member

    assert member.get("/api/ice-config").status_code == 200
    offered = member.post("/api/offer?new_session=1", json=OFFER)
    assert offered.status_code == 200, offered.text
    peer = offered.json()["pc_id"]
    fed = member.post(f"/api/voice/candidate?pc_id={peer}", json=CANDIDATE)
    assert (fed.status_code, fed.json()) == (200, {"attached": True})
    ended = member.post(f"/api/voice/disconnect?pc_id={peer}")
    assert (ended.status_code, ended.json()) == (200, {"disconnected": True})
    session, revision = _failed_recording(accounts.member_root)
    retried = member.post(
        f"/api/sessions/{session}/voice-retry",
        json={"turn_id": "recording", "revision": revision},
    )
    assert (retried.status_code, retried.json()) == (202, {"status": "processing"})
    requeued = MemoryStore(accounts.member_root).voice_intake("recording")
    assert requeued is not None
    assert requeued.revision > revision


def test_an_invited_accounts_call_runs_on_its_own_account_and_data_root(
    data_dir: Path, accounts: Accounts, gateway: AccountGateway
) -> None:
    assert accounts.member.post("/api/offer?new_session=1", json=OFFER).status_code == 200
    assert accounts.owner.post("/api/offer?new_session=1", json=OFFER).status_code == 200

    member, owner = gateway.offers
    member_id = _member_id(data_dir, accounts.member_root)
    assert (member.account_id, member.data_dir) == (member_id, accounts.member_root)
    assert member.data_dir != data_dir
    assert (owner.account_id, owner.data_dir) == (DEFAULT_ACCOUNT_ID, None)
    assert member_id in {account.id for account in catalog_for(data_dir).accounts()}


def test_an_invited_account_cannot_feed_or_end_the_owners_call(
    accounts: Accounts, gateway: AccountGateway
) -> None:
    owners = accounts.owner.post("/api/offer?new_session=1", json=OFFER).json()["pc_id"]

    fed = accounts.member.post(f"/api/voice/candidate?pc_id={owners}", json=CANDIDATE)
    ended = accounts.member.post(f"/api/voice/disconnect?pc_id={owners}")

    assert fed.status_code == 404, fed.text
    assert ended.status_code == 404, ended.text
    assert gateway.candidates == []
    assert gateway.hang_ups == []
    still = accounts.owner.post(f"/api/voice/disconnect?pc_id={owners}")
    assert (still.status_code, still.json()) == (200, {"disconnected": True})
    assert gateway.hang_ups == [(DEFAULT_ACCOUNT_ID, owners)]


def test_the_owner_cannot_feed_or_end_an_invited_accounts_call(
    accounts: Accounts, gateway: AccountGateway
) -> None:
    members = accounts.member.post("/api/offer?new_session=1", json=OFFER).json()["pc_id"]

    fed = accounts.owner.post(f"/api/voice/candidate?pc_id={members}", json=CANDIDATE)
    ended = accounts.owner.post(f"/api/voice/disconnect?pc_id={members}")

    assert (fed.status_code, ended.status_code) == (404, 404)
    assert gateway.candidates == []
    assert gateway.hang_ups == []


def test_a_peer_main_no_longer_remembers_is_asked_under_the_callers_account(
    accounts: Accounts, gateway: AccountGateway
) -> None:
    """Past the remembered peers, the gateway's own per-account routes refuse it."""
    gateway.peers.add((DEFAULT_ACCOUNT_ID, "forgotten-peer"))

    fed = accounts.member.post("/api/voice/candidate?pc_id=forgotten-peer", json=CANDIDATE)

    assert (fed.status_code, fed.json()) == (200, {"attached": False})
    assert gateway.candidates == [(_member_id(Path(), accounts.member_root), "forgotten-peer")]


def test_an_invited_account_cannot_retry_the_owners_recording(
    data_dir: Path, accounts: Accounts, gateway: AccountGateway
) -> None:
    del gateway
    session, revision = _failed_recording(None)

    retried = accounts.member.post(
        f"/api/sessions/{session}/voice-retry",
        json={"turn_id": "recording", "revision": revision},
    )

    assert retried.status_code == 404, retried.text
    assert MemoryStore(data_dir).session_voice_intakes(session)[0]["retryable"] is True


def test_an_invited_account_cannot_resume_the_owners_unstored_conversation(
    data_dir: Path, accounts: Accounts, gateway: AccountGateway
) -> None:
    owners = uuid4().hex
    gateway.ephemeral[(DEFAULT_ACCOUNT_ID, owners)] = EphemeralSession("owner-persona")

    offered = accounts.member.post(f"/api/offer?session={owners}", json=OFFER)

    assert offered.status_code == 200, offered.text
    member_id = _member_id(data_dir, accounts.member_root)
    assert gateway.asked_ephemeral == [(member_id, owners)]
    (target,) = gateway.offers
    assert target.persona != "owner-persona"
    assert target.materialization_capability is not gateway.ephemeral[
        (DEFAULT_ACCOUNT_ID, owners)
    ]


@dataclass
class HeldCalls:
    """A gateway whose workers hold each listed account's call until it is ended."""

    held: set[str]
    evicted: list[str] = field(default_factory=lambda: [])

    def lane_counts(self) -> LaneCounts:
        return LaneCounts(held=bool(self.held), attempts=0, departures=0)

    def hosts_session(self, account_id: str, session_id: str) -> bool:
        del session_id
        return account_id in self.held

    def closes_session(self, account_id: str, session_id: str) -> bool:
        del account_id, session_id
        return False

    def closes_any_session(self) -> bool:
        return False

    def disconnect_account(self, account_id: str) -> int:
        self.evicted.append(account_id)
        ended = int(account_id in self.held)
        self.held.discard(account_id)
        return ended


_DELETE = {"confirmation": "DELETE EVERYTHING"}


def test_disabling_a_member_ends_its_call_so_the_owner_can_remove_it(
    data_dir: Path, accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> None:
    member = _member_id(data_dir, accounts.member_root)
    calls = HeldCalls({member})
    monkeypatch.setattr(app_module, "_voice_gateway", calls)
    blocked = accounts.owner.request("DELETE", f"/api/auth/accounts/{member}", json=_DELETE)
    assert blocked.status_code == 409, blocked.text

    disabled = accounts.owner.post(f"/api/auth/accounts/{member}/disable")

    assert disabled.status_code == 200, disabled.text
    assert calls.evicted == [member]
    assert not app_module._voice_is_in_use()  # pyright: ignore[reportPrivateUsage]
    removed = accounts.owner.request("DELETE", f"/api/auth/accounts/{member}", json=_DELETE)
    assert (removed.status_code, removed.json()) == (200, {"removed": member})


def test_disabling_a_member_leaves_the_owners_call_alone(
    data_dir: Path, accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> None:
    member = _member_id(data_dir, accounts.member_root)
    calls = HeldCalls({member, DEFAULT_ACCOUNT_ID})
    monkeypatch.setattr(app_module, "_voice_gateway", calls)

    assert accounts.owner.post(f"/api/auth/accounts/{member}/disable").status_code == 200

    assert calls.evicted == [member]
    assert calls.held == {DEFAULT_ACCOUNT_ID}


@pytest.mark.parametrize("disabled", [False, True])
def test_a_disabled_members_recovery_closing_and_push_never_open_its_store(
    data_dir: Path, accounts: Accounts, monkeypatch: pytest.MonkeyPatch, disabled: bool
) -> None:
    member = _member_id(data_dir, accounts.member_root)
    if disabled:
        catalog_for(data_dir).disable_account(member)
    opened: list[Path | None] = []
    real_store = app_module._store  # pyright: ignore[reportPrivateUsage]

    real_pushes = app_module.proactivity_service

    class _Store:
        # The suite's teardown clears the real caches through these.
        cache_clear = staticmethod(real_store.cache_clear)

        def __call__(self) -> MemoryStore:
            opened.append(current_data_dir())
            return real_store()

    pushed: list[str] = []

    class _Pushes:
        cache_clear = staticmethod(real_pushes.cache_clear)

        def notify_answer_ready(self, session_id: str) -> int:
            pushed.append(session_id)
            return 1

    monkeypatch.setattr(app_module, "_store", _Store())
    monkeypatch.setattr(app_module, "proactivity_service", _Pushes)

    app_module._member_release_claims(member, "claimant")  # pyright: ignore[reportPrivateUsage]
    app_module._member_owes_work(member, "session")  # pyright: ignore[reportPrivateUsage]
    sent = app_module._notify_member_answer_ready(member, "session")  # pyright: ignore[reportPrivateUsage]
    if disabled:
        with pytest.raises(KeyError):
            app_module._member_finalizer(member)  # pyright: ignore[reportPrivateUsage]
    else:
        app_module._member_finalizer(member)  # pyright: ignore[reportPrivateUsage]

    if disabled:
        assert (opened, pushed, sent) == ([], [], 0)
    else:
        assert set(opened) == {accounts.member_root}
        assert (pushed, sent) == (["session"], 1)


def test_the_owners_answer_push_goes_to_the_owner_whoever_is_in_scope(
    data_dir: Path, accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> None:
    del data_dir
    member = _member_id(Path(), accounts.member_root)
    real_pushes = app_module.proactivity_service
    roots: list[Path | None] = []

    class _Pushes:
        cache_clear = staticmethod(real_pushes.cache_clear)

        def notify_answer_ready(self, session_id: str) -> int:
            del session_id
            roots.append(current_data_dir())
            return 1

    monkeypatch.setattr(app_module, "proactivity_service", _Pushes)

    with acting_for(member, accounts.member_root):
        app_module._notify_answer_ready("owner-session")  # pyright: ignore[reportPrivateUsage]

    assert roots == [None]


def test_the_owners_finalizer_is_the_owners_whoever_is_in_scope(
    data_dir: Path, accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.voice import push
    from therapy.voice.workers import dispatcher as dispatcher_module

    member = _member_id(data_dir, accounts.member_root)
    built: dict[str, object] = {}

    class _Captured:
        def __init__(self, **kwargs: object) -> None:
            built.update(kwargs)

    asked: list[tuple[str, str]] = []

    class _Slots:
        def hosts_session(self, account_id: str, session_id: str) -> bool:
            asked.append((account_id, session_id))
            return False

        def closes_session(self, account_id: str, session_id: str) -> bool:
            del account_id, session_id
            return False

        def closes_any_session(self) -> bool:
            return False

    monkeypatch.setattr(push, "_ledger", None)
    monkeypatch.setattr(app_module, "_voice_gateway", None)
    monkeypatch.setattr(dispatcher_module, "WorkerDispatcher", _Captured)
    app_module._construct_the_voice_gateway()  # pyright: ignore[reportPrivateUsage]
    finalizer = built["finalizer"]
    assert isinstance(finalizer, FinalizesHere)
    monkeypatch.setattr(app_module, "_voice_gateway", _Slots())

    with acting_for(member, accounts.member_root):
        finalizer._is_hosted("owner-session")  # pyright: ignore[reportPrivateUsage]
        model = finalizer._user_model()  # pyright: ignore[reportPrivateUsage]

    assert asked == [(DEFAULT_ACCOUNT_ID, "owner-session")]
    assert model.data_dir == data_dir
