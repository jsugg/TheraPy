"""Route-policy manifest vs. the live FastAPI application.

Every API operation must be classified in the manifest before it can ship;
an unclassified route (or a stale manifest row) fails this suite.
"""

import pytest
from fastapi.routing import APIRoute

from tests.utils.accounts_mode import accounts_required
from therapy.observability.model import ACCOUNT_ROUTE_MANIFEST, HTTP_ROUTE_MANIFEST


def _app_operations() -> set[tuple[str, str, str]]:
    from therapy.server.app import app

    operations: set[tuple[str, str, str]] = set()
    for route in app.routes:
        if not isinstance(route, APIRoute):
            continue  # static mounts and non-API machinery
        methods = route.methods
        assert methods is not None
        for method in methods - {"HEAD", "OPTIONS"}:
            operations.add((method, route.path, route.name))
    return operations


@pytest.mark.parametrize("accounts_enabled", [False, True])
def test_manifest_matches_every_fastapi_operation(
    monkeypatch: pytest.MonkeyPatch, accounts_enabled: bool
) -> None:
    manifest = {
        (r.method, r.path, r.name)
        for r in HTTP_ROUTE_MANIFEST
        if accounts_enabled or r not in ACCOUNT_ROUTE_MANIFEST
    }
    if accounts_enabled:
        with accounts_required(monkeypatch):
            app_ops = _app_operations()
    else:
        app_ops = _app_operations()

    unclassified = app_ops - manifest
    stale = manifest - app_ops
    assert not unclassified, f"routes missing from manifest: {sorted(unclassified)}"
    assert not stale, f"manifest rows without live routes: {sorted(stale)}"


def _sync_api_operations() -> set[tuple[str, str]]:
    """Every API route FastAPI will dispatch to its worker threadpool."""
    import inspect

    from therapy.server.app import app

    sync_ops: set[tuple[str, str]] = set()
    for route in app.routes:
        if not isinstance(route, APIRoute):
            continue
        if inspect.iscoroutinefunction(route.endpoint):
            continue  # runs on the loop; there is no worker interval to stamp
        sync_ops.add((route.path, route.name))
    return sync_ops


def test_every_sync_route_stamps_its_in_worker_execution_time() -> None:
    """A sync route without the phase stamp is a route nobody can diagnose.

    `duration_ms` for a sync endpoint spans four separable things: the wait for
    a free worker thread, the work inside the handler, the response body streamed
    back on the loop, and the middleware around all of it. `handler_exec_ms` is
    the only one of those the app can currently see, and it exists only where
    `_stamps_thread_phase` was remembered.

    It was not remembered on the archived-audio route, which is why a 9608.086 ms
    fetch of a turn's WAV -- against 149.758 ms and 251.648 ms for the same route
    in the same process -- could not be attributed at all. Its neighbours in the
    same file carry the decorator; that one was simply missed. Enforcing the
    class rather than fixing the instance is the point: the next route added is
    the next one that gets missed.
    """
    from therapy.server.app import app

    unstamped: set[tuple[str, str]] = set()
    for route in app.routes:
        if not isinstance(route, APIRoute):
            continue
        if (route.path, route.name) not in _sync_api_operations():
            continue
        if not getattr(route.endpoint, "__therapy_phase_stamped__", False):
            unstamped.add((route.path, route.name))

    assert not unstamped, (
        "sync routes with no in-worker phase stamp, so a slow one cannot be "
        f"told from a queued one: {sorted(unstamped)}"
    )
