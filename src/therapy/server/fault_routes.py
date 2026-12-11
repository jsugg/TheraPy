"""Placement and removal of the e2e lanes' test-only fault routes.

Those routes are added by the serving process's lifespan, never at import:
conversation workers import the app module too, with the lanes' switches in
their inherited environment. By then the app's catch-all static mount at `/`
is registered, so a route appended after it would never be reached.
"""

from __future__ import annotations

from collections.abc import Collection, Generator
from contextlib import contextmanager

from fastapi import FastAPI


@contextmanager
def ahead_of_the_app(app: FastAPI) -> Generator[None]:
    """Move every route the block adds in front of the app's own routes."""
    routes = app.router.routes
    first_new = len(routes)
    yield
    added = routes[first_new:]
    del routes[first_new:]
    routes[:0] = added


def withdraw(app: FastAPI, paths: Collection[str]) -> None:
    """Take the routes at `paths` off the app."""
    app.router.routes[:] = [
        route
        for route in app.router.routes
        if getattr(route, "path", None) not in paths
    ]
