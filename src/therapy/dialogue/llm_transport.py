"""HTTP transport for completions with explicit inference routes."""

from __future__ import annotations

import asyncio
import math
from collections import OrderedDict
from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import httpx

from therapy.extensions import (
    InferencePurpose,
    LLMRoute,
    ProviderQuotaOrAuthError,
)
from therapy.inference_routing import (
    default_credential_ref,
    origin,
    report_provider_status,
    require_credential,
    require_route_current,
)
from therapy.llm_compat import post_ollama_completion
from therapy.observability.telemetry import outbound_tls_context


@dataclass(frozen=True, slots=True)
class RequestScope:
    account_id: str
    purpose: InferencePurpose
    deadline: float | None


_request_scope: ContextVar[RequestScope | None] = ContextVar("llm_request_scope", default=None)


def current_request_scope() -> RequestScope | None:
    return _request_scope.get()


@contextmanager
def llm_request_scope(
    account_id: str, purpose: InferencePurpose, deadline: float | None = None,
) -> Generator[None]:
    token = _request_scope.set(RequestScope(account_id, purpose, deadline))
    try:
        yield
    finally:
        _request_scope.reset(token)


@dataclass(slots=True)
class _Client:
    http: httpx.AsyncClient
    uses: int = 0
    retired: bool = False


type _ClientKey = tuple[str, tuple[str, str, int | None], str, str]
_clients: OrderedDict[_ClientKey, _Client] = OrderedDict()
_client_loop: asyncio.AbstractEventLoop | None = None
_MAX_CLIENTS = 16


def _new_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=60, verify=outbound_tls_context(), trust_env=False, follow_redirects=False,
    )


@asynccontextmanager
async def _http_client(route: LLMRoute | None, endpoint: str) -> AsyncGenerator[httpx.AsyncClient]:
    global _client_loop
    loop = asyncio.get_running_loop()
    if route is None or not (route.credential_ref and route.credential_generation):
        async with _new_client() as http:
            yield http
        return
    if _client_loop is None:
        _client_loop = loop
    if _client_loop is not loop:
        async with _new_client() as http:
            yield http
        return
    key = (route.provider, origin(endpoint), route.credential_ref, route.credential_generation)
    client = _clients.get(key)
    if client is None:
        client = _clients[key] = _Client(_new_client())
    else:
        _clients.move_to_end(key)
    client.uses += 1
    try:
        if len(_clients) > _MAX_CLIENTS:
            _, evicted = _clients.popitem(last=False)
            evicted.retired = True
            if not evicted.uses:
                await evicted.http.aclose()
        yield client.http
    finally:
        client.uses -= 1
        if client.retired and not client.uses:
            await client.http.aclose()


async def close_llm_clients() -> None:
    global _client_loop
    if _client_loop is not asyncio.get_running_loop():
        return
    retired = tuple(_clients.values())
    _clients.clear()
    _client_loop = None
    for client in retired:
        client.retired = True
        if not client.uses:
            await client.http.aclose()


def _retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        try:
            delay = float(value)
        except ValueError:
            delay = (parsedate_to_datetime(value).astimezone(UTC) - datetime.now(UTC)).total_seconds()
        return max(0.0, delay) if math.isfinite(delay) else None
    except (TypeError, ValueError, OverflowError):
        return None


def denial_from_response(response: httpx.Response) -> ProviderQuotaOrAuthError | None:
    status = response.status_code
    if status == 401 or status == 402 or status == 403 or status == 429:
        return ProviderQuotaOrAuthError(status, retry_after_s=_retry_after(response.headers.get("retry-after")))
    return None


async def post_completion(
    endpoint: str,
    payload: dict[str, object],
    headers: dict[str, str] | None,
    *,
    route: LLMRoute | None,
    ollama_compat: bool = False,
) -> httpx.Response:
    scope = _request_scope.get()
    ref = route.credential_ref if route else default_credential_ref("llm")
    generation = route.credential_generation if route else ""
    async def before_send() -> None:
        await asyncio.to_thread(require_credential, "llm", ref, generation)
        if scope is not None:
            await asyncio.to_thread(
                require_route_current,
                scope.account_id,
                scope.purpose,
                route.route_stamp if route is not None else "",
            )

    async with _http_client(route, endpoint) as http:
        for attempt in range(2):
            await before_send()
            if ollama_compat:
                response, _ = await post_ollama_completion(http, endpoint, payload, headers=headers, before_retry=before_send)
            else:
                response = await http.post(endpoint, json=payload, headers=headers)
            denial = denial_from_response(response)
            if denial is None:
                response.raise_for_status()
                return response
            delay = denial.retry_after_s
            remaining = scope.deadline - asyncio.get_running_loop().time() if scope and scope.deadline else 0.0
            if attempt == 0 and denial.status == 429 and delay is not None and delay <= 5 and delay < remaining:
                await asyncio.sleep(delay)
                continue
            await asyncio.to_thread(report_provider_status, "llm", ref, generation, denial)
            raise denial
    raise AssertionError("Completion attempt did not settle")
