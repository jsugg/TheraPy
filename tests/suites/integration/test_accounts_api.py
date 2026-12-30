"""Accounts at the HTTP layer: who may reach which route, and whose data it sees.

With ``THERAPY_AUTH=required`` every route other than the public ones needs a
signed-in account, and a signed-in account reaches only its own data root.
The owner's account is bound to the existing data directory, so his data is
his account's; an invited account starts empty and never sees the owner's.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.routing import Route

from tests.utils.accounts_mode import accounts_required
from tests.utils.type_contracts import HttpTestClient
from therapy.accounts import routes as accounts_routes
from therapy.accounts.catalog import catalog_for
from therapy.accounts.middleware import SESSION_COOKIE
from therapy.accounts.policy import OWNER_ROUTES, PUBLIC_ROUTES, access_for
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore
from therapy.observability.model import ACCOUNT_ROUTE_MANIFEST
from therapy.server import app as app_mod

pytestmark = pytest.mark.integration

ISSUER = "https://issuer.test"
OWNER_MARK = "Owner-only secret"


@dataclass
class Accounts:
    owner: HttpTestClient
    member: HttpTestClient
    anonymous: HttpTestClient
    member_root: Path


def browser_with(token: str | None, server: HttpTestClient) -> HttpTestClient:
    browser = TestClient(app_mod.app, base_url="https://testserver")
    # Every browser talks to the one running app, background tasks included.
    browser.portal = cast(TestClient, server).portal
    typed = cast(HttpTestClient, browser)
    if token is not None:
        typed.headers["cookie"] = f"{SESSION_COOKIE}={token}"
    return typed


@pytest.fixture
def accounts(
    data_dir: Path, client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Accounts]:
    with accounts_required(monkeypatch):
        yield _accounts(data_dir, client)


def _accounts(data_dir: Path, client: HttpTestClient) -> Accounts:
    catalog = catalog_for(data_dir)
    owner_invite, _ = catalog.create_invitation(ttl_seconds=3600, owner=True)
    owner = catalog.sign_in_with_provider(
        ISSUER, "owner", None, invitation=owner_invite
    )
    member_invite, _ = catalog.create_invitation(ttl_seconds=3600)
    member = catalog.sign_in_with_provider(
        ISSUER, "member", None, invitation=member_invite
    )
    member_root = catalog.account_root(member)
    assert member_root is not None
    browsers = Accounts(
        owner=browser_with(catalog.issue_session(owner, method="test"), client),
        member=browser_with(catalog.issue_session(member, method="test"), client),
        anonymous=browser_with(None, client),
        member_root=member_root,
    )
    return browsers


def test_every_route_is_classified_and_every_policy_entry_names_a_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with accounts_required(monkeypatch):
        pending: list[object] = list(app_mod.app.routes)
    routes: set[tuple[str, str]] = set()
    while pending:
        route = pending.pop()
        included = getattr(route, "original_router", None)
        if included is not None:
            pending.extend(cast("list[object]", getattr(included, "routes", [])))
        elif isinstance(route, APIRoute | Route):
            routes.update((method, route.path) for method in route.methods or ())
    unguarded = sorted(
        f"{method} {path}"
        for method, path in routes
        if method != "HEAD"
        and not path.startswith(("/api", "/docs", "/redoc", "/openapi.json"))
        and (method, path) not in PUBLIC_ROUTES
    )
    assert not unguarded, (
        f"routes outside /api that are not listed as public: {unguarded}"
    )
    for method, template in (*PUBLIC_ROUTES, *OWNER_ROUTES):
        if template.endswith(":path}"):
            prefix = template.split("{", 1)[0]
            assert any(path.startswith(prefix) for _, path in routes), template
            continue
        assert (method, template) in routes, (
            f"policy names no route: {method} {template}"
        )


def test_with_accounts_on_every_route_outside_the_account_router_is_in_a_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def live() -> set[tuple[str, str, str]]:
        return {
            (method, route.path, route.name)
            for route in app_mod.app.routes
            if isinstance(route, APIRoute)
            and (route.path, route.name) not in account_router
            for method in (route.methods or set()) - {"HEAD", "OPTIONS"}
        }

    account_router = {
        (route.path, route.name)
        for route in accounts_routes.router.routes
        if isinstance(route, APIRoute)
    }
    off = live()
    with accounts_required(monkeypatch):
        on = live()

    # Routes accounts add outside the account router; the base manifest is
    # checked against the off-mode app by test_route_policy.
    assert on - off == {(r.method, r.path, r.name) for r in ACCOUNT_ROUTE_MANIFEST}
    assert off <= on


@pytest.mark.parametrize(
    ("method", "path", "expected"),
    [
        ("GET", "/api/sessions", "account"),
        ("GET", "/api/sessions/abc", "account"),
        ("DELETE", "/api/sessions/abc", "account"),
        ("POST", "/api/sessions/abc/finalize", "account"),
        ("POST", "/api/turn", "account"),
        ("POST", "/api/turn/displayed", "account"),
        ("POST", "/api/sessions/abc/voice-retry", "account"),
        ("POST", "/api/offer", "account"),
        ("POST", "/api/voice/candidate", "account"),
        ("POST", "/api/voice/disconnect", "account"),
        ("GET", "/api/ice-config", "account"),
        ("GET", "/api/auth/invitations", "owner"),
        ("POST", "/api/testing/agent/turn", "owner"),
        ("GET", "/api/data/export", "account"),
        ("DELETE", "/api/data", "account"),
        ("DELETE", "/api/auth/accounts/abc", "owner"),
        ("GET", "/docs", "owner"),
        ("GET", "/api/crisis-resources", "public"),
        ("HEAD", "/api/crisis-resources", "public"),
        ("GET", "/sw.js", "public"),
        ("GET", "/api/not-a-route", "account"),
    ],
)
def test_access_for_classifies_routes(method: str, path: str, expected: str) -> None:
    assert access_for(method, path) == expected


def test_without_required_auth_nothing_changes(
    data_dir: Path, client: HttpTestClient
) -> None:
    MemoryStore(data_dir).create_session()

    assert client.get("/api/sessions").status_code == 200
    assert client.get("/api/data/export").status_code == 200


_GATE = '<script src="/ui/account-gate.js"></script>'


def test_legacy_page_is_the_public_template_stamped_with_the_manifest(
    client: HttpTestClient,
) -> None:
    shipped = (Path(app_mod.__file__).parent / "static" / "index.html").read_bytes()

    page = client.get("/")

    shell = client.get("/api/version").json()["shell"]
    rendered = re.sub(
        rb'(<meta name="therapy-shell-version" content=")[^"]+">',
        lambda match: match[1] + shell.encode() + b'">',
        shipped,
    )
    alias = f"/_shell/{shell.removeprefix('therapy-shell-')}".encode()
    assert page.content.replace(alias, b"") == rendered
    assert _GATE.encode() not in page.content


def test_the_app_page_loads_the_gate_before_the_app_when_accounts_are_on(
    accounts: Accounts,
) -> None:
    response = accounts.anonymous.get("/")
    digest = response.headers["X-Therapy-Shell-Manifest"]
    page = response.text.replace(f"/_shell/{digest}", "")

    assert page.count(_GATE) == 1
    assert page.index(_GATE) < page.index('<script src="/capture-v62/i18n.js">')


def test_the_account_gate_is_the_first_script_in_the_v62_homepage(
    accounts: Accounts,
) -> None:
    response = accounts.anonymous.get("/")
    digest = response.headers["X-Therapy-Shell-Manifest"]
    aliases = re.findall(r'<script\b[^>]*\bsrc="([^"]+)"', response.text)
    assert all(alias.startswith(f"/_shell/{digest}/") for alias in aliases)
    scripts = [alias.removeprefix(f"/_shell/{digest}") for alias in aliases]

    assert scripts.count("/ui/account-gate.js") == 1
    assert scripts[0] == "/ui/account-gate.js"
    assert scripts.index("/ui/account-gate.js") < scripts.index("/capture-v62/i18n.js")
    assert scripts.index("/ui/account-gate.js") < scripts.index("/capture-v62/bootstrap.js")


def test_signed_out_requests_reach_only_public_routes(accounts: Accounts) -> None:
    browser = accounts.anonymous

    for path in ("/api/sessions", "/api/graph", "/api/research", "/api/proactivity"):
        response = browser.get(path)
        assert response.status_code == 401, path
        assert response.json() == {"detail": "signed_out"}
    assert browser.get("/api/data/export").status_code == 401
    assert browser.get("/api/crisis-resources").status_code == 200
    assert browser.get("/health").status_code == 200
    assert browser.get("/").status_code == 200
    assert browser.get("/sw.js").status_code == 200


@pytest.mark.parametrize(("method", "template"), OWNER_ROUTES)
def test_an_invited_account_cannot_reach_owner_only_routes(
    accounts: Accounts, method: str, template: str
) -> None:
    path = re.sub(r"\{[^}]+\}", "x", template)

    response = accounts.member.request(method, path)

    assert response.status_code == 403, (method, path, response.text)
    assert response.json() == {"detail": "not_available_for_account"}


def test_an_invited_account_cannot_switch_accounts_back_on(
    accounts: Accounts,
) -> None:
    listed = accounts.owner.get("/api/auth/accounts").json()["accounts"]
    [member] = [row for row in listed if not row["owner"]]

    response = accounts.member.post(f"/api/auth/accounts/{member['id']}/enable")

    assert response.status_code == 403, response.text
    assert response.json() == {"detail": "not_available_for_account"}


def test_a_cross_site_request_is_refused(accounts: Accounts) -> None:
    response = accounts.owner.get(
        "/api/sessions", headers={"Sec-Fetch-Site": "cross-site"}
    )

    assert response.status_code == 403


# Reaches the handler, which answers 404 for the unknown job.
_A_WRITE = "/api/proactivity/jobs/unknown/suppress"


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
@pytest.mark.parametrize("site", ["same-site", "cross-site"])
def test_a_write_from_another_site_is_refused(
    accounts: Accounts, method: str, site: str
) -> None:
    """A sibling host under the same registrable domain is another site's page."""
    response = accounts.member.request(
        method, "/api/sessions/x", headers={"Sec-Fetch-Site": site}
    )

    assert response.status_code == 403
    assert response.json() == {"detail": "cross_site"}


def test_a_same_site_read_of_an_account_route_is_refused(accounts: Accounts) -> None:
    response = accounts.member.get(
        "/api/proactivity/in-app", headers={"Sec-Fetch-Site": "same-site"}
    )

    assert response.status_code == 403


def test_a_write_from_another_origin_is_refused_when_the_browser_names_only_the_origin(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_PUBLIC_URL", "https://therapy.example")

    foreign = accounts.member.post(
        _A_WRITE, headers={"Origin": "https://other.example"}
    )
    own = accounts.member.post(_A_WRITE, headers={"Origin": "https://therapy.example"})

    assert foreign.status_code == 403
    assert own.status_code == 404, own.text


@pytest.mark.parametrize("site", ["same-origin", "none"])
def test_a_write_from_the_app_itself_passes(accounts: Accounts, site: str) -> None:
    response = accounts.member.post(_A_WRITE, headers={"Sec-Fetch-Site": site})

    assert response.status_code == 404, response.text


def seed_owner(data_dir: Path) -> dict[str, str | int]:
    store = MemoryStore(data_dir)
    session_id = store.create_session()
    turn_id = store.add_turn(
        session_id, "user", "voice", "en", OWNER_MARK, audio=b"\x01\x00" * 1600
    )
    store.add_turn(session_id, "assistant", "text", "en", f"{OWNER_MARK} reply")
    assert store.turn_audio_path(session_id, turn_id) is not None
    model = UserModel(data_dir)
    source = model.add_user_statement("pattern", f"{OWNER_MARK} source.")
    target = model.add_user_statement("pattern", f"{OWNER_MARK} target.")
    assert source is not None
    assert target is not None
    edge = model.add_user_edge(source, target, "triggers", f"{OWNER_MARK} edge.")
    assert edge is not None
    model.add_boundary("never_initiate", OWNER_MARK)
    return {"session": session_id, "turn": turn_id, "node": source, "edge": edge}


def test_an_invited_account_sees_none_of_the_owners_data(
    data_dir: Path, accounts: Accounts
) -> None:
    seeded = seed_owner(data_dir)
    owner_sub = accounts.owner.post(
        "/api/push/subscriptions",
        json={
            "endpoint": "https://push.example/owner",
            "p256dh": "BOwnerKey",
            "auth": "a",
        },
    )
    assert owner_sub.status_code == 200, owner_sub.text
    owner_mute = accounts.owner.post(
        "/api/proactivity/topics/suppress",
        json={"topic": f"{OWNER_MARK} topic"},
    )
    assert owner_mute.status_code == 200, owner_mute.text
    member = accounts.member

    for path in (
        "/api/sessions",
        "/api/resumable",
        "/api/graph",
        "/api/graph/pending",
        "/api/graph/boundaries",
        "/api/research",
        "/api/proactivity",
        "/api/proactivity/jobs",
        "/api/proactivity/in-app",
        "/api/proactivity/digests",
        "/api/proactivity/topics/suppressed",
    ):
        response = member.get(path)
        assert response.status_code == 200, (path, response.text)
        assert OWNER_MARK not in response.text, path
    member_unmute = member.post(
        "/api/proactivity/topics/unsuppress",
        json={"topic": f"{OWNER_MARK} topic"},
    )
    assert member_unmute.status_code == 200, member_unmute.text
    assert member_unmute.json()["removed"] is False
    owner_suppressed = accounts.owner.get("/api/proactivity/topics/suppressed")
    assert owner_suppressed.status_code == 200, owner_suppressed.text
    assert f"{OWNER_MARK} topic" in owner_suppressed.json()["topics"]
    assert member.get("/api/sessions").json()["sessions"] == []

    session, turn, node, edge = (
        seeded["session"],
        seeded["turn"],
        seeded["node"],
        seeded["edge"],
    )
    for method, path, body in (
        ("GET", f"/api/sessions/{session}", None),
        ("GET", f"/api/sessions/{session}/turns/{turn}/audio", None),
        ("PATCH", f"/api/sessions/{session}", {"title": "taken"}),
        ("POST", f"/api/sessions/{session}/pin", {"pinned": True}),
        ("GET", f"/api/graph/nodes/{node}", None),
        ("PATCH", f"/api/graph/nodes/{node}", {"statement": "taken"}),
        ("POST", f"/api/graph/nodes/{node}/confirm", None),
        ("DELETE", f"/api/graph/nodes/{node}", None),
        ("GET", f"/api/graph/edges/{edge}", None),
        (
            "DELETE",
            f"/api/push/subscriptions/{owner_sub.json()['subscription_id']}",
            None,
        ),
    ):
        response = member.request(method, path, json=body)
        assert response.status_code == 404, (
            method,
            path,
            response.status_code,
            response.text,
        )

    edge_path = f"/api/graph/edges/{edge}"
    owner_edge = accounts.owner.get(edge_path)
    assert owner_edge.status_code == 200
    deleted = member.delete(edge_path)
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": edge}
    assert member.get(edge_path).status_code == 404
    owner_edge_after = accounts.owner.get(edge_path)
    assert owner_edge_after.status_code == 200
    assert owner_edge_after.json() == owner_edge.json()
    absent_delete = member.delete("/api/graph/edges/999999")
    assert absent_delete.status_code == 200
    assert absent_delete.json() == {"deleted": 999999}
    assert OWNER_MARK in owner_edge.text

    owner_view = accounts.owner.get(f"/api/sessions/{session}")
    assert owner_view.status_code == 200
    assert OWNER_MARK in owner_view.text
    assert accounts.owner.get(f"/api/graph/nodes/{node}").status_code == 200
    assert OWNER_MARK in accounts.owner.get("/api/graph/boundaries").text


def test_an_invited_accounts_data_stays_in_its_own_root(
    data_dir: Path, accounts: Accounts
) -> None:
    created = accounts.member.post(
        "/api/graph/boundaries",
        json={"kind": "never_initiate", "value": "member topic"},
    )
    assert created.status_code == 200, created.text
    subscribed = accounts.member.post(
        "/api/push/subscriptions",
        json={
            "endpoint": "https://push.example/member",
            "p256dh": "BMemberKey",
            "auth": "a",
        },
    )
    assert subscribed.status_code == 200, subscribed.text
    subscription = subscribed.json()["subscription_id"]

    assert "member topic" not in accounts.owner.get("/api/graph/boundaries").text
    assert (
        accounts.owner.delete(f"/api/push/subscriptions/{subscription}").status_code
        == 404
    )
    assert (
        accounts.owner.post(
            "/api/push/test", json={"subscription_id": subscription}
        ).status_code
        == 404
    )
    assert (
        accounts.anonymous.post(
            "/api/push/test", json={"subscription_id": subscription}
        ).status_code
        == 401
    )
    assert (accounts.member_root / "therapy-v2.db").exists()
    assert "member topic" in accounts.member.get("/api/graph/boundaries").text
    assert (
        accounts.member.delete(f"/api/push/subscriptions/{subscription}").status_code
        == 200
    )


@pytest.fixture
def test_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")


def _ended(store: MemoryStore, session_id: str) -> bool:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        session = next(s for s in store.sessions() if s["id"] == session_id)
        if session["ended_at"] is not None:
            return True
        time.sleep(0.02)
    return False


def test_an_invited_account_talks_by_text_in_its_own_root(
    test_mode: None, data_dir: Path, accounts: Accounts
) -> None:
    del test_mode
    seeded = seed_owner(data_dir)
    member, owner = accounts.member, accounts.owner

    answered = member.post("/api/turn", json={"text": "Member words", "language": "en"})

    assert answered.status_code == 200, answered.text
    session = answered.json()["session_id"]
    assert MemoryStore(accounts.member_root).has_session(session)
    assert not MemoryStore(data_dir).has_session(session)
    assert [s["id"] for s in member.get("/api/sessions").json()["sessions"]] == [
        session
    ]
    assert session not in owner.get("/api/sessions").text
    assert owner.get(f"/api/sessions/{session}").status_code == 404
    assert "Member words" not in owner.get("/api/graph").text
    assert OWNER_MARK not in answered.text
    continued = member.post(
        "/api/turn",
        json={"text": "More", "language": "en", "session_id": seeded["session"]},
    )
    assert continued.status_code == 404


def test_an_invited_account_cannot_acknowledge_another_accounts_answer(
    test_mode: None, accounts: Accounts
) -> None:
    del test_mode
    answered = accounts.owner.post(
        "/api/turn",
        json={"text": "Owner words", "language": "en", "display_receipts": True},
    )
    assert answered.status_code == 200, answered.text
    body = answered.json()
    receipt = {
        "session_id": body["session_id"],
        "answer_id": body["answer_id"],
        "display_token": body["display_token"],
        "owner_generation": body["owner_generation"],
    }

    assert accounts.member.post("/api/turn/displayed", json=receipt).status_code == 409
    assert accounts.owner.post("/api/turn/displayed", json=receipt).status_code == 204


def test_an_invited_account_finalizes_and_deletes_only_its_own_conversations(
    test_mode: None, data_dir: Path, accounts: Accounts
) -> None:
    del test_mode
    seeded = seed_owner(data_dir)
    owner_session = str(seeded["session"])
    member = accounts.member
    member_store = MemoryStore(accounts.member_root)
    session = member.post(
        "/api/turn", json={"text": "Member words", "language": "en"}
    ).json()["session_id"]

    assert member.post(f"/api/sessions/{owner_session}/finalize").status_code == 404
    assert member.delete(f"/api/sessions/{owner_session}").status_code == 404
    finalized = member.post(f"/api/sessions/{session}/finalize")
    assert finalized.status_code == 202, finalized.text
    assert _ended(member_store, session)
    owner_store = MemoryStore(data_dir)
    assert owner_store.has_session(owner_session)
    assert (
        next(s for s in owner_store.sessions() if s["id"] == owner_session)["ended_at"]
        is None
    )

    deleted = member.delete(f"/api/sessions/{session}")
    assert deleted.status_code == 200, deleted.text
    assert not member_store.has_session(session)
    assert owner_store.has_session(owner_session)


def test_delete_settles_finalizer_after_ended_at_commits_while_refusing_in_flight_writes(
    test_mode: None, data_dir: Path, accounts: Accounts, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DELETE /api/sessions/{id} must still return 409 while finalization has not
    yet closed the session (`ended_at IS NULL`), but must succeed (200) once
    `store.end_session()` has committed `ended_at` even if the finalizer task's
    post-commit callback has not yet cleared `_finalizers`."""
    import threading

    from therapy.memory import finalizer as finalizer_mod

    del test_mode
    member = accounts.member
    member_store = MemoryStore(accounts.member_root)

    # 1. While finalization is still writing (ended_at IS NULL), DELETE must return 409.
    active_session = member.post(
        "/api/turn", json={"text": "Still finalizing words", "language": "en"}
    ).json()["session_id"]
    in_title = threading.Event()
    allow_title = threading.Event()
    original_set_title = MemoryStore.set_auto_title

    def slow_title(
        self: MemoryStore, session_id: str, title: str, *, lease_g: int | None = None
    ) -> None:
        if session_id == active_session:
            in_title.set()
            allow_title.wait(timeout=5)
        original_set_title(self, session_id, title, lease_g=lease_g)

    monkeypatch.setattr(MemoryStore, "set_auto_title", slow_title)
    try:
        assert member.post(f"/api/sessions/{active_session}/finalize").status_code == 202
        assert in_title.wait(timeout=5), "finalizer never entered set_auto_title"
        refused = member.delete(f"/api/sessions/{active_session}")
        assert refused.status_code == 409, refused.text
    finally:
        allow_title.set()
    assert _ended(member_store, active_session)
    assert member.delete(f"/api/sessions/{active_session}").status_code == 200

    # 2. Once store.end_session() has committed ended_at, DELETE must not 409 even
    #    if the finalizer task has not yet finished its post-commit cleanup tick.
    closed_session = member.post(
        "/api/turn", json={"text": "Closed before callback", "language": "en"}
    ).json()["session_id"]
    after_end_commit = threading.Event()
    allow_post_end = threading.Event()
    original_end_session = MemoryStore.end_session

    def delayed_return_after_commit(
        self: MemoryStore,
        session_id: str,
        summary: str | None = None,
        *,
        lease_g: int | None = None,
    ) -> bool:
        result = original_end_session(self, session_id, summary, lease_g=lease_g)
        if session_id == closed_session and result:
            after_end_commit.set()
            # Keep the worker thread returning for 120 ms after SQLite commit
            # so DELETE hits `_session_is_in_use` while `session_finalizing()` is True.
            allow_post_end.wait(timeout=0.12)
        return result

    monkeypatch.setattr(MemoryStore, "end_session", delayed_return_after_commit)
    assert member.post(f"/api/sessions/{closed_session}/finalize").status_code == 202
    assert after_end_commit.wait(timeout=5), "end_session never committed"
    assert _ended(member_store, closed_session)
    assert finalizer_mod.session_finalizing(closed_session) is True

    deleted = member.delete(f"/api/sessions/{closed_session}")
    allow_post_end.set()
    assert deleted.status_code == 200, deleted.text
    assert not member_store.has_session(closed_session)


def test_translation_uses_only_the_requesting_accounts_claims(
    data_dir: Path, accounts: Accounts, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.accounts.scope import current_account
    from therapy.memory import summarizer

    owner_id = UserModel(data_dir).add_user_statement("goal", OWNER_MARK)
    member_id = UserModel(accounts.member_root).add_user_statement("goal", "Walk daily.")
    assert owner_id == member_id
    assert member_id is not None
    sent: list[str] = []

    async def translate(system: str, user: str, **kwargs: object) -> str:
        account = current_account.get()
        assert account is not None
        assert account.data_dir == accounts.member_root
        sent.append(user)
        return '{"1": "Caminhar diariamente."}'

    monkeypatch.setattr(summarizer, "complete", translate)
    url = "/api/graph/translations"
    item = {"kind": "node", "id": owner_id, "statement": OWNER_MARK}
    body = {"language": "pt", "items": [item]}
    assert accounts.anonymous.post(url, json=body).status_code == 401
    assert accounts.member.post(url, json=body).status_code == 409
    assert not sent
    item["statement"] = "Walk daily."
    response = accounts.member.post(url, json=body)
    assert response.status_code == 200
    assert "Caminhar diariamente." in response.text
    assert len(sent) == 1
    assert OWNER_MARK not in sent[0]
