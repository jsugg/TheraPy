"""Per-client rate and server-wide in-flight bounds on the anonymous expensive routes."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator, MutableMapping
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Any, cast

import pytest
from fastapi import HTTPException, Request

from therapy.voice.contracts import (
    OfferOrderingToken,
    SessionTarget,
    VoiceWarming,
    WebRTCAnswer,
    WebRTCOffer,
)

if TYPE_CHECKING:
    from fastapi.testclient import TestClient

type HttpTestClient = TestClient

_TURN = json.dumps({"text": "hola"}).encode()
_OFFER = json.dumps({"sdp": "offer-sdp", "type": "offer"}).encode()
_ERASE = b'{"confirmation":"DELETE EVERYTHING"}'
_RESTORE_MULTIPART = "multipart/form-data; boundary=b"

Reply = tuple[int, dict[str, str], bytes]


async def _call(
    path: str,
    body: bytes = _TURN,
    *,
    peer: str = "203.0.113.5",
    forwarded: tuple[str, ...] = (),
    method: str = "POST",
    content_type: str = "application/json",
) -> Reply:
    from therapy.server import app as app_mod

    path, _, query = path.partition("?")
    status = 0
    headers: dict[str, str] = {}
    chunks: list[bytes] = []
    sent = False

    async def receive() -> dict[str, object]:
        nonlocal sent
        if sent:
            await asyncio.Event().wait()
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message: MutableMapping[str, Any]) -> None:
        nonlocal status
        if message["type"] == "http.response.start":
            status = int(message["status"])
            headers.update(
                (k.decode().lower(), v.decode()) for k, v in message["headers"]
            )
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    raw_headers = [
        (b"host", b"testserver"),
        (b"content-type", content_type.encode()),
        (b"content-length", str(len(body)).encode()),
        *((b"x-forwarded-for", value.encode()) for value in forwarded),
    ]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": query.encode(),
        "headers": raw_headers,
        "client": (peer, 50000),
        "server": ("testserver", 80),
        "state": {},
    }
    await app_mod.app(scope, receive, send)
    return status, headers, b"".join(chunks)


def _run(
    client: HttpTestClient, path: str, body: bytes = _TURN, **kwargs: Any
) -> Reply:
    portal = client.portal
    assert portal is not None

    async def once() -> Reply:
        return await _call(path, body, **kwargs)

    return portal.call(once)


def _exported_archive(client: HttpTestClient) -> bytes:
    status, _, snapshot = _run(client, "/api/data/export", b"", method="GET")
    assert status == 200
    return (
        b'--b\r\nContent-Disposition: form-data; name="file"; filename="archive.json"'
        b"\r\nContent-Type: application/json\r\n\r\n" + snapshot + b"\r\n--b--\r\n"
    )


class _Turns:
    def __init__(self) -> None:
        self.texts: list[str] = []
        self.gate: asyncio.Event | None = None

    async def turn(self, text: str, *_args: object, **_kwargs: object) -> object:
        self.texts.append(text)
        if self.gate is not None:
            await self.gate.wait()
        raise KeyError("no such session")


@pytest.fixture
def limits(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    return monkeypatch


@pytest.fixture
def served(
    limits: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> Iterator[tuple[HttpTestClient, _Turns]]:
    """The app, started after the test's own limits are in its environment."""
    from therapy.server import app as app_mod

    del limits
    turns = _Turns()

    async def probe_turn(request: Request) -> dict[str, object]:
        payload = await request.json()
        try:
            await turns.turn(str(payload["text"]))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {}

    app_mod.app.add_api_route("/api/turn", probe_turn, methods=["POST"])
    routes = app_mod.app.router.routes
    routes.insert(0, routes.pop())
    try:
        client = cast("HttpTestClient", request.getfixturevalue("client"))
        yield client, turns
    finally:
        routes.pop(0)


def _limit(monkeypatch: pytest.MonkeyPatch, **settings: str) -> None:
    for name, value in settings.items():
        monkeypatch.setenv(f"THERAPY_{name.upper()}", value)


def test_a_client_past_its_turn_rate_is_told_when_to_come_back(
    limits: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    _limit(limits, rate_turn="2/600")
    client, turns = request.getfixturevalue("served")

    replies = [_run(client, "/api/turn") for _ in range(3)]

    assert [status for status, _, _ in replies] == [404, 404, 429]
    assert int(replies[2][1]["retry-after"]) >= 1
    assert turns.texts == ["hola", "hola"]


def test_each_client_address_has_its_own_bucket(
    limits: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    _limit(limits, rate_turn="1/600")
    client, _ = request.getfixturevalue("served")

    first = _run(client, "/api/turn", peer="203.0.113.5")[0]
    again = _run(client, "/api/turn", peer="203.0.113.5")[0]
    other = _run(client, "/api/turn", peer="203.0.113.6")[0]

    assert (first, again, other) == (404, 429, 404)


def test_a_forwarded_header_from_a_peer_that_is_not_the_proxy_is_ignored(
    limits: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    _limit(limits, rate_turn="1/600")
    client, _ = request.getfixturevalue("served")

    first = _run(client, "/api/turn", forwarded=("198.51.100.1",))[0]
    spoofed = _run(client, "/api/turn", forwarded=("198.51.100.2",))[0]

    assert (first, spoofed) == (404, 429)


def test_through_the_proxy_each_forwarded_client_has_its_own_bucket(
    limits: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    _limit(limits, rate_turn="1/600", trusted_proxies="127.0.0.1")
    client, _ = request.getfixturevalue("served")

    first = _run(client, "/api/turn", peer="127.0.0.1", forwarded=("198.51.100.1",))
    again = _run(client, "/api/turn", peer="127.0.0.1", forwarded=("198.51.100.1",))
    other = _run(client, "/api/turn", peer="127.0.0.1", forwarded=("198.51.100.2",))

    assert (first[0], again[0], other[0]) == (404, 429, 404)


def test_through_the_proxy_only_the_hop_it_appended_names_the_client(
    limits: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    _limit(limits, rate_turn="1/600", trusted_proxies="127.0.0.1")
    client, _ = request.getfixturevalue("served")

    first = _run(
        client, "/api/turn", peer="127.0.0.1", forwarded=("1.1.1.1, 198.51.100.7",)
    )[0]
    new_spoof = _run(
        client, "/api/turn", peer="127.0.0.1", forwarded=("8.8.8.8, 198.51.100.7",)
    )[0]
    split_lines = _run(
        client,
        "/api/turn",
        peer="127.0.0.1",
        forwarded=("9.9.9.9", "198.51.100.7"),
    )[0]

    assert (first, new_spoof, split_lines) == (404, 429, 429)


def test_a_proxied_request_without_a_usable_hop_is_keyed_on_the_proxy(
    limits: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    _limit(limits, rate_turn="1/600", trusted_proxies="127.0.0.1")
    client, _ = request.getfixturevalue("served")

    first = _run(client, "/api/turn", peer="127.0.0.1")[0]
    garbled = _run(client, "/api/turn", peer="127.0.0.1", forwarded=("not-an-ip",))[0]

    assert (first, garbled) == (404, 429)


def test_only_the_documented_bridge_peer_can_name_a_forwarded_client(
    limits: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    _limit(limits, rate_turn="1/600")
    limits.delenv("THERAPY_TRUSTED_PROXIES", raising=False)
    client, _ = request.getfixturevalue("served")

    for peer, expected in [("172.18.0.1", 404), ("172.18.0.2", 429), ("127.0.0.1", 429)]:
        first = _run(client, "/api/turn", peer=peer, forwarded=("198.51.100.1",))[0]
        other = _run(client, "/api/turn", peer=peer, forwarded=("198.51.100.2",))[0]
        assert (first, other) == (404, expected), peer


def test_one_ipv6_host_is_one_client_across_its_whole_prefix(
    limits: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    _limit(limits, rate_turn="1/600")
    client, _ = request.getfixturevalue("served")

    first = _run(client, "/api/turn", peer="2001:db8:1:2::1")[0]
    rotated = _run(client, "/api/turn", peer="2001:db8:1:2:ffff::9")[0]
    neighbour = _run(client, "/api/turn", peer="2001:db8:1:3::1")[0]

    assert (first, rotated, neighbour) == (404, 429, 404)


def test_cheap_routes_are_not_rate_bound(
    limits: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    _limit(limits, rate_turn="1/600", rate_offer="1/600")
    client, _ = request.getfixturevalue("served")

    statuses = {_run(client, "/api/sessions", b"", method="GET")[0] for _ in range(5)}

    assert statuses == {200}


@pytest.fixture
def ready_offers(monkeypatch: pytest.MonkeyPatch) -> None:
    from therapy.server import app as app_mod

    monkeypatch.setattr(app_mod, "_require_prewarm_done", lambda: None)


class _HeldGateway:
    def __init__(self) -> None:
        self.calls: list[SessionTarget] = []
        self.gate = asyncio.Event()

    async def negotiate(
        self,
        offer: WebRTCOffer,
        target: SessionTarget,
        ordering: OfferOrderingToken | None = None,
    ) -> WebRTCAnswer:
        self.calls.append(target)
        await self.gate.wait()
        return WebRTCAnswer(
            sdp="answer-sdp", type="answer", pc_id=f"peer-{len(self.calls)}"
        )

    async def close(self) -> None:
        return None


@pytest.mark.usefixtures("ready_offers")
def test_restore_and_erase_refuse_to_apply_while_an_offer_is_connecting(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.server import app as app_mod

    monkeypatch.setenv("THERAPY_RESTORE_VOICE_WAIT_S", "0")
    gateway = _HeldGateway()
    monkeypatch.setitem(
        app_mod.app.dependency_overrides, app_mod.get_voice_gateway, lambda: gateway
    )
    archive = _exported_archive(client)

    async def scenario() -> None:
        offer = asyncio.create_task(_call("/api/offer?new_session=1", _OFFER))
        try:
            async with asyncio.timeout(5):
                while not gateway.calls:
                    await asyncio.sleep(0)
                restore = await _call(
                    "/api/data/restore", archive, content_type=_RESTORE_MULTIPART
                )
                erase = await _call("/api/data", _ERASE, method="DELETE")
        finally:
            gateway.gate.set()
            answer = await offer

        assert (restore[0], erase[0], answer[0]) == (409, 409, 200)
        retry = await _call(
            "/api/data/restore", archive, content_type=_RESTORE_MULTIPART
        )
        assert retry[0] == 200

    portal = client.portal
    assert portal is not None
    portal.call(scenario)


@pytest.mark.usefixtures("ready_offers")
def test_cancelled_restore_keeps_admission_closed_until_apply_finishes(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.data import DataSovereignty
    from therapy.server import app as app_mod

    gateway = _HeldGateway()
    monkeypatch.setitem(
        app_mod.app.dependency_overrides, app_mod.get_voice_gateway, lambda: gateway
    )
    archive = _exported_archive(client)
    applying, finish = Event(), Event()
    stage = vars(DataSovereignty)["_stage_restore_files"]

    def hold_stage(
        data: DataSovereignty,
        tables: dict[str, list[dict[str, object]]],
        files: list[tuple[str, bytes]],
        staging_root: Path,
        staged: list[Path],
    ) -> None:
        applying.set()
        if not finish.wait(5):
            raise TimeoutError("restore apply was never released")
        stage(data, tables, files, staging_root, staged)

    monkeypatch.setattr(DataSovereignty, "_stage_restore_files", hold_stage)

    async def restore() -> Reply:
        return await _call("/api/data/restore", archive, content_type=_RESTORE_MULTIPART)

    async def scenario() -> None:
        first = asyncio.create_task(restore())
        try:
            assert await asyncio.to_thread(applying.wait, 3)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            gateway.gate.set()
            async with asyncio.timeout(2):
                assert (await restore())[0] == 409
                assert (await _call("/api/data/restore", b""))[0] == 409
                assert (await _call("/api/offer?new_session=1", _OFFER))[0] == 503
                assert (await _call("/api/data", _ERASE, method="DELETE"))[0] == 409
                assert (await _call("/api/sessions/1", b"", method="DELETE"))[0] == 409
            assert gateway.calls == []
        finally:
            finish.set()
            await asyncio.gather(first, return_exceptions=True)

        async with asyncio.timeout(5):
            while (retry := await restore())[0] == 409:
                await asyncio.sleep(0.01)
        assert retry[0] == 200
        assert (await _call("/api/offer?new_session=1", _OFFER))[0] == 200

    portal = client.portal
    assert portal is not None
    portal.call(scenario)


@pytest.mark.usefixtures("ready_offers")
def test_past_the_ceiling_a_new_offer_is_refused_and_connecting_ones_are_untouched(
    limits: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    from therapy.server import app as app_mod

    _limit(limits, inflight_offer="2")
    client, _ = request.getfixturevalue("served")
    gateway = _HeldGateway()
    app_mod.app.dependency_overrides[app_mod.get_voice_gateway] = lambda: gateway
    try:

        async def scenario() -> tuple[Reply, list[Reply], Reply, int]:
            held = [
                asyncio.create_task(
                    _call("/api/offer?new_session=1", _OFFER, peer=f"203.0.113.{n}")
                )
                for n in (1, 2)
            ]
            try:
                async with asyncio.timeout(5):
                    while len(gateway.calls) < 2:
                        await asyncio.sleep(0)
                    refused = await _call(
                        "/api/offer?new_session=1", _OFFER, peer="203.0.113.3"
                    )
            finally:
                reached = len(gateway.calls)
                gateway.gate.set()
            answered = list(await asyncio.gather(*held))
            after = await _call("/api/offer?new_session=1", _OFFER, peer="203.0.113.3")
            return refused, answered, after, reached

        portal = client.portal
        assert portal is not None
        refused, answered, after, reached = portal.call(scenario)
    finally:
        app_mod.app.dependency_overrides.clear()

    assert refused[0] == 503
    assert json.loads(refused[2])["detail"]["reason"] == "busy"
    assert "retry-after" in refused[1]
    assert reached == 2
    assert [status for status, _, _ in answered] == [200, 200]
    assert after[0] == 200


def test_past_the_ceiling_a_new_text_turn_is_refused_until_one_finishes(
    limits: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    _limit(limits, inflight_turn="1")
    client, turns = request.getfixturevalue("served")
    turns.gate = asyncio.Event()

    async def scenario() -> tuple[int, int, int]:
        assert turns.gate is not None
        held = asyncio.create_task(_call("/api/turn", peer="203.0.113.1"))
        while not turns.texts:
            await asyncio.sleep(0)
        try:
            async with asyncio.timeout(5):
                refused = (await _call("/api/turn", peer="203.0.113.2"))[0]
        finally:
            turns.gate.set()
        finished = (await held)[0]
        after = (await _call("/api/turn", peer="203.0.113.2"))[0]
        return refused, finished, after

    portal = client.portal
    assert portal is not None

    assert portal.call(scenario) == (503, 404, 404)
    assert turns.texts == ["hola", "hola"]


def test_a_failed_turn_gives_its_place_back(
    limits: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    _limit(limits, inflight_turn="1")
    client, _ = request.getfixturevalue("served")

    statuses = [_run(client, "/api/turn")[0] for _ in range(3)]

    assert statuses == [404, 404, 404]


@pytest.mark.usefixtures("ready_offers")
@pytest.mark.parametrize(
    ("devices", "interval_s"), [(2, 1.0), (3, 3.0)], ids=["two-at-1s", "three-at-3s"]
)
def test_devices_sharing_an_address_retry_through_restart_under_the_offer_rate(
    limits: pytest.MonkeyPatch, request: pytest.FixtureRequest, devices: int, interval_s: float
) -> None:
    from therapy.server import app as app_mod
    from therapy.server import limits as limits_mod

    class _WarmingGateway:
        async def negotiate(
            self,
            offer: WebRTCOffer,
            target: SessionTarget,
            ordering: OfferOrderingToken | None = None,
        ) -> WebRTCAnswer:
            del offer, target, ordering
            raise VoiceWarming("warming")

        async def close(self) -> None:
            return None

    now = [1000.0]
    limits.setattr(limits_mod, "_clock", lambda: now[0])
    client, _ = request.getfixturevalue("served")
    app_mod.app.dependency_overrides[app_mod.get_voice_gateway] = _WarmingGateway
    try:
        for _ in range(90):
            for _device in range(devices):
                status, headers, body = _run(client, "/api/offer", _OFFER)
                assert status == 503
                assert headers["retry-after"] == "1"
                assert json.loads(body)["detail"]["reason"] == "warming"
            now[0] += interval_s
    finally:
        app_mod.app.dependency_overrides.clear()


@pytest.mark.parametrize(
    "setting", ["rate_turn=abc", "rate_offer=5", "inflight_turn=0"]
)
def test_a_malformed_limit_fails_startup(
    limits: pytest.MonkeyPatch, request: pytest.FixtureRequest, setting: str
) -> None:
    name, value = setting.split("=")
    _limit(limits, **{name: value})

    with pytest.raises(ValueError, match=f"THERAPY_{name.upper()}"):
        request.getfixturevalue("client")
