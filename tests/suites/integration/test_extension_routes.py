import sqlite3
from pathlib import Path

import pytest
from fastapi.routing import APIRoute

from tests.suites.integration.test_accounts_api import browser_with
from tests.utils.accounts_mode import accounts_required
from tests.utils.type_contracts import HttpTestClient
from therapy.accounts.catalog import Catalog
from therapy.accounts.scope import current_account

pytestmark = pytest.mark.integration


def _who() -> dict[str, str]:
    actor = current_account.get()
    assert actor is not None
    return {"actor": actor.account_id}


def test_extension_display_lookup_is_lock_exempt_and_read_only(
    client: HttpTestClient, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.extensions import ExtensionRouteDescriptor
    from therapy.observability import model
    from therapy.server import app as app_mod

    clock = [1000.0]
    catalog = Catalog(data_dir, now=lambda: clock[0])
    invitation, _ = catalog.create_invitation(ttl_seconds=3600, owner=True)
    actor = catalog.sign_in_with_provider("https://example.test", "owner", None, invitation=invitation)
    token = catalog.issue_session(actor, method="test")
    signed_in = catalog.resolve_session(token)
    assert signed_in is not None
    catalog.set_pin(signed_in.session_id, "135792")
    routes = (
        ExtensionRouteDescriptor("GET", "/api/extra/display/{reference}", "extra_display", _who,
                                 lock_exempt=True, no_touch_session=True),
        ExtensionRouteDescriptor("GET", "/api/extra/private", "extra_private", _who),
    )
    with accounts_required(monkeypatch):
        monkeypatch.setattr("therapy.accounts.middleware.catalog_for", lambda: catalog)
        restore = app_mod.install_extension_routes(routes)
        try:
            clock[0] += 400
            anonymous = browser_with(None, client)
            browser = browser_with(token, client)
            assert anonymous.get("/api/extra/display/1").status_code == 401
            response = browser.get("/api/extra/display/1")
            assert response.status_code == 200
            assert response.json() == {"actor": actor}
            with sqlite3.connect(catalog.path) as connection:
                row = connection.execute("SELECT last_seen_at, unlocked_at FROM sign_in_sessions").fetchone()
            assert row == (1000.0, 1000.0)
            assert browser.get("/api/extra/private").status_code == 423
            assert any(row.name == "extra_display" for row in model.HTTP_ROUTE_MANIFEST)
            match = next(route for route in app_mod.app.routes if isinstance(route, APIRoute) and route.name == "extra_display")
            assert getattr(match.endpoint, "__therapy_phase_stamped__", False)
        finally:
            restore()


def test_installation_cookie_stays_with_browser_across_auth_transitions(
    client: HttpTestClient, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from therapy.accounts.catalog import catalog_for
    from therapy.extensions import (
        Extension,
        SessionTransition,
        get_extensions,
        install_extensions,
    )

    old_extensions = get_extensions()
    changes: list[SessionTransition] = []
    install_extensions((Extension(on_sign_in_switch=changes.append, on_sign_out=changes.append),))
    try:
        with accounts_required(monkeypatch):
            catalog = catalog_for(data_dir)
            token, _ = catalog.create_invitation(ttl_seconds=3600, owner=True)
            browser = browser_with(None, client)
            credentials = {"email": "owner@example.test", "password": "correct horse battery"}
            register = browser.post("/api/auth/register", json={**credentials, "token": token})
            assert register.status_code == 200
            cookies = register.headers.get_list("set-cookie")
            installation = next(cookie for cookie in cookies if cookie.startswith("__Host-therapy_inst="))
            assert all(flag in installation for flag in ("HttpOnly", "Secure", "SameSite=lax", "Path=/"))
            assert changes[0].installation_id
            assert changes[0].session_id

            assert browser.post("/api/auth/sign-out").status_code == 200
            assert changes[1].installation_id == changes[0].installation_id
            assert changes[1].session_id == changes[0].session_id

            assert browser.post("/api/auth/sign-in", json=credentials).status_code == 200
            assert changes[2].installation_id == changes[0].installation_id
            assert changes[2].session_id != changes[0].session_id
    finally:
        install_extensions(old_extensions)


def test_user_commit_wakes_once_and_after_commit(
    client: HttpTestClient, data_dir: Path,
) -> None:
    from therapy.extensions import (
        Extension,
        UserTurnCommit,
        get_extensions,
        install_extensions,
    )
    from therapy.memory import MemoryStore

    store = MemoryStore(data_dir)
    session = store.create_session()
    seen: list[UserTurnCommit] = []

    def wake(commit: UserTurnCommit) -> None:
        assert MemoryStore(data_dir).session_transcript(session)[0]["id"] == commit.turn_id
        seen.append(commit)

    original = get_extensions()
    install_extensions((Extension(on_user_turn_committed=wake),))
    try:
        first = store.add_turn_once(session, "user", "text", "en", "hello", client_turn_id="first")
        second = store.add_turn_once(session, "user", "text", "en", "hello", client_turn_id="first")
        assert first.inserted
        assert not second.inserted
        assert [commit.turn_id for commit in seen] == [first.turn_id]
    finally:
        install_extensions(original)


def test_destructive_restore_freeze_rejects_canonical_http_turn(
    client: HttpTestClient, data_dir: Path,
) -> None:
    from therapy.memory import MemoryStore
    from therapy.server import app as app_mod

    store = MemoryStore(data_dir)
    session = store.create_session()
    freeze = app_mod._destructive_freeze  # pyright: ignore[reportPrivateUsage]
    token = freeze.acquire()
    assert token is not None
    try:
        response = client.post("/api/turn", json={"session_id": session, "text": "hello", "language": "en"})
        assert response.status_code == 503
        assert store.session_transcript(session) == []
    finally:
        freeze.release(token)


def test_extension_preference_defaults_yield_to_explicit_values(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy import extensions

    defaults = {"voice_timing": "patient", "voice_speed": 0.85, "conversation_style": "short_clear"}
    monkeypatch.setattr(extensions, "_extensions", (extensions.Extension(
        default_preferences=lambda _account: defaults,
    ),))

    response = client.get("/api/preferences")
    assert response.status_code == 200
    assert {key: response.json()[key] for key in defaults} == defaults
    assert response.json()["conversation_style_user_set"] is False
    patched = client.patch("/api/preferences", json={"voice_timing": "normal"})
    assert patched.status_code == 200
    assert patched.json() == {**response.json(), "voice_timing": "normal"}
    assert patched.json() == client.get("/api/preferences").json()
    assert client.put("/api/preferences/conversation-style", json={"style": "standard"}).status_code == 200
    assert client.get("/api/preferences").json() == {
        **response.json(), "voice_timing": "normal", "conversation_style": "standard",
        "conversation_style_user_set": True,
    }



def test_accessibility_patch_keeps_inherited_defaults(client: HttpTestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from therapy import extensions

    defaults = {
        "voice_timing": "extra_patient", "reading_comfort": "spacious", "memory_search_supported": False,
    }
    monkeypatch.setattr(extensions, "_extensions", (extensions.Extension(
        default_preferences=lambda _account: defaults,
    ),))

    patched = client.patch("/api/preferences", json={"voice_speed": 0.85})
    assert patched.status_code == 200
    assert patched.json() == client.get("/api/preferences").json()
    assert {key: patched.json()[key] for key in (*defaults, "voice_speed")} == {
        **defaults, "voice_speed": 0.85,
    }


@pytest.mark.parametrize(
    ("route", "supported"),
    [
        (None, True),
        ("kokoro", True),
        ("eleven_flash_v2_5", True),
        ("eleven_v4_turbo", False),
        ("unavailable", True),
    ],
)
def test_preferences_say_whether_the_owners_voice_honors_speed(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch, route: str | None, supported: bool,
) -> None:
    from therapy import extensions
    from therapy.extensions import InferenceRouteUnavailable, TTSRoute

    accounts: list[str] = []

    def resolve(account: str) -> TTSRoute | None:
        accounts.append(account)
        if route == "unavailable":
            raise InferenceRouteUnavailable("route_revoked")
        if route == "kokoro":
            return TTSRoute("kokoro")
        return TTSRoute("elevenlabs", api_key="sk-route", model=route)

    if route is not None:
        monkeypatch.setattr(extensions, "_extensions", (extensions.Extension(resolve_tts=resolve),))

    assert client.get("/api/preferences").json()["tts_speed_supported"] is supported
    assert client.patch("/api/preferences", json={"voice_speed": 0.85}).json()["tts_speed_supported"] is supported
    assert all(accounts)


@pytest.mark.parametrize(("model", "supported"), [("", True), ("eleven_v4_turbo", False), ("eleven_v3", False)])
def test_preferences_read_the_environment_voice_without_a_route(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch, model: str, supported: bool,
) -> None:
    monkeypatch.setenv("THERAPY_TTS", "elevenlabs")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "sk-environment")
    monkeypatch.setenv("THERAPY_ELEVENLABS_MODEL", model)

    assert client.get("/api/preferences").json()["tts_speed_supported"] is supported


def test_preferences_match_worker_policy_route_when_registered_only_via_create_worker_policy(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In split-process deployments an extension may register resolve_tts only
    on create_worker_policy() rather than create_extension(); /api/preferences
    must still agree with the voice worker's selected model."""
    import sys
    import types

    from therapy import extensions
    from therapy.extensions import Extension, TTSRoute, WorkerPolicy

    mod_name = "_synthetic_worker_only_tts_ext"
    mod = types.ModuleType(mod_name)

    def create_extension() -> Extension:
        return Extension()

    def create_worker_policy() -> WorkerPolicy:
        return WorkerPolicy(
            resolve_tts=lambda _account: TTSRoute("elevenlabs", api_key="sk-worker", model="eleven_v4_turbo")
        )

    mod.create_extension = create_extension  # type: ignore[attr-defined]
    mod.create_worker_policy = create_worker_policy  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, mod_name, mod)
    monkeypatch.setenv("THERAPY_EXTENSIONS", mod_name)
    monkeypatch.setattr(extensions, "_extensions", (create_extension(),))
    monkeypatch.setattr(extensions, "_worker_policies", ())
    monkeypatch.setenv("THERAPY_TTS", "kokoro")

    assert client.get("/api/preferences").json()["tts_speed_supported"] is False


def test_preferences_agree_with_worker_across_mixed_server_and_worker_only_extensions(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When extension A registers a server-side resolve_tts (returning None for
    account B) and extension B registers a worker-only eleven_v4_turbo resolver
    for account B, HTTP preferences must still report False for account B."""
    import sys
    import types

    from therapy import extensions
    from therapy.extensions import Extension, TTSRoute, WorkerPolicy
    from therapy.speech.providers import tts_speed_supported

    mod_a = types.ModuleType("_synthetic_ext_a_server_tts")
    mod_b = types.ModuleType("_synthetic_ext_b_worker_tts")

    def resolve_a(account: str) -> TTSRoute | None:
        return TTSRoute("kokoro") if account == "acct-a" else None

    def resolve_b(account: str) -> TTSRoute | None:
        return (
            TTSRoute("elevenlabs", api_key="sk-worker-b", model="eleven_v4_turbo")
            if account == "acct-b"
            else None
        )

    resolve_a.__module__ = mod_a.__name__
    resolve_b.__module__ = mod_b.__name__

    def create_ext_a() -> Extension:
        return Extension(resolve_tts=resolve_a)

    def create_ext_b() -> Extension:
        return Extension()

    def create_wp_a() -> WorkerPolicy:
        return WorkerPolicy(resolve_tts=resolve_a)

    def create_wp_b() -> WorkerPolicy:
        return WorkerPolicy(resolve_tts=resolve_b)

    mod_a.create_extension = create_ext_a  # type: ignore[attr-defined]
    mod_a.create_worker_policy = create_wp_a  # type: ignore[attr-defined]
    mod_b.create_extension = create_ext_b  # type: ignore[attr-defined]
    mod_b.create_worker_policy = create_wp_b  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, mod_a.__name__, mod_a)
    monkeypatch.setitem(sys.modules, mod_b.__name__, mod_b)
    monkeypatch.setenv("THERAPY_EXTENSIONS", f"{mod_a.__name__},{mod_b.__name__}")
    monkeypatch.setattr(extensions, "_extensions", extensions.load_extensions())
    monkeypatch.setattr(extensions, "_worker_policies", ())
    monkeypatch.setenv("THERAPY_TTS", "kokoro")
    del client

    assert tts_speed_supported("acct-a") is True
    assert tts_speed_supported("acct-b") is False


def test_preferences_prefer_worker_policy_when_module_defines_different_server_and_worker_tts(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When one module defines different resolve_tts hooks on create_extension()
    vs create_worker_policy(), HTTP /api/preferences must agree with the voice
    worker (create_worker_policy)."""
    import sys
    import types

    from therapy import extensions
    from therapy.extensions import Extension, TTSRoute, WorkerPolicy
    from therapy.speech.providers import tts_speed_supported

    mod = types.ModuleType("_synthetic_divergent_server_vs_worker_tts")

    def server_resolve(_account: str) -> TTSRoute | None:
        return TTSRoute("kokoro")

    def worker_resolve(_account: str) -> TTSRoute | None:
        return TTSRoute("elevenlabs", api_key="sk-worker-v4", model="eleven_v4_turbo")

    server_resolve.__module__ = mod.__name__
    worker_resolve.__module__ = mod.__name__

    def create_ext() -> Extension:
        return Extension(resolve_tts=server_resolve)

    def create_wp() -> WorkerPolicy:
        return WorkerPolicy(resolve_tts=worker_resolve)

    mod.create_extension = create_ext  # type: ignore[attr-defined]
    mod.create_worker_policy = create_wp  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    monkeypatch.setenv("THERAPY_EXTENSIONS", mod.__name__)
    monkeypatch.setattr(extensions, "_extensions", extensions.load_extensions())
    monkeypatch.setattr(extensions, "_worker_policies", ())
    monkeypatch.setenv("THERAPY_TTS", "kokoro")
    del client

    assert tts_speed_supported("acct-divergent") is False


def test_preferences_ignore_server_only_tts_hook_that_voice_worker_never_loads(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With one module providing a server-only Kokoro resolve_tts (no
    create_worker_policy) and another providing a worker ElevenLabs v4
    resolve_tts, HTTP /api/preferences must match the voice worker (False)."""
    import sys
    import types

    from therapy import extensions
    from therapy.extensions import Extension, TTSRoute, WorkerPolicy

    mod_server_only = types.ModuleType("_synthetic_server_only_kokoro_ext")
    mod_worker_v4 = types.ModuleType("_synthetic_worker_v4_ext")

    def create_ext_server_only() -> Extension:
        return Extension(resolve_tts=lambda _account: TTSRoute("kokoro"))

    def create_ext_worker_v4() -> Extension:
        return Extension()

    def create_wp_worker_v4() -> WorkerPolicy:
        return WorkerPolicy(
            resolve_tts=lambda _account: TTSRoute("elevenlabs", api_key="sk-v4", model="eleven_v4_turbo")
        )

    mod_server_only.create_extension = create_ext_server_only  # type: ignore[attr-defined]
    mod_worker_v4.create_extension = create_ext_worker_v4  # type: ignore[attr-defined]
    mod_worker_v4.create_worker_policy = create_wp_worker_v4  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, mod_server_only.__name__, mod_server_only)
    monkeypatch.setitem(sys.modules, mod_worker_v4.__name__, mod_worker_v4)
    monkeypatch.setenv("THERAPY_EXTENSIONS", f"{mod_server_only.__name__},{mod_worker_v4.__name__}")
    monkeypatch.setattr(extensions, "_extensions", extensions.load_extensions())
    monkeypatch.setattr(extensions, "_worker_policies", ())
    monkeypatch.setenv("THERAPY_TTS", "kokoro")

    assert client.get("/api/preferences").json()["tts_speed_supported"] is False
