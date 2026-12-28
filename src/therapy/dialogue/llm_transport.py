"""HTTP transport for completions with explicit inference routes."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import math
import secrets
import weakref
from collections import OrderedDict
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Callable,
    Generator,
    Iterable,
)
from contextlib import (
    AbstractAsyncContextManager,
    AsyncExitStack,
    asynccontextmanager,
    contextmanager,
)
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from http.cookiejar import CookieJar
from typing import TYPE_CHECKING, cast

import httpcore
import httpx

if TYPE_CHECKING:
    import ssl

from therapy.extensions import (
    InferencePurpose,
    InferenceRouteUnavailable,
    LLMRoute,
    LLMUsageReport,
    ProviderQuotaOrAuthError,
)
from therapy.inference_routing import (
    default_credential_ref,
    origin,
    report_llm_usage,
    report_provider_status,
    require_credential,
    require_route_current,
)
from therapy.llm_compat import rejects_reasoning_effort
from therapy.observability.context import active_reply_timing
from therapy.observability.telemetry import outbound_tls_context


@dataclass(frozen=True, slots=True)
class RequestScope:
    account_id: str
    purpose: InferencePurpose
    deadline: float | None
    before_send: Callable[[], None] | None = None


_request_scope: ContextVar[RequestScope | None] = ContextVar("llm_request_scope", default=None)


def current_request_scope() -> RequestScope | None:
    return _request_scope.get()


@contextmanager
def llm_request_scope(
    account_id: str, purpose: InferencePurpose, deadline: float | None = None,
    *, before_send: Callable[[], None] | None = None,
) -> Generator[None]:
    token = _request_scope.set(RequestScope(account_id, purpose, deadline, before_send))
    try:
        yield
    finally:
        _request_scope.reset(token)


type _ClientKey = tuple[str, tuple[str, str, int | None], str, str]


@dataclass(slots=True)
class _Client:
    key: _ClientKey
    http: httpx.AsyncClient
    uses: int = 0
    retired: bool = False

    def retire_on_denial(self, error: InferenceRouteUnavailable | ProviderQuotaOrAuthError) -> None:
        if isinstance(error, ProviderQuotaOrAuthError) and error.status not in (401, 403):
            return
        if _clients.get(self.key) is self:
            del _clients[self.key]
        self.retired = True

    async def report_denial(
        self, ref: str | None, generation: str, denial: ProviderQuotaOrAuthError,
    ) -> None:
        self.retire_on_denial(denial)
        await asyncio.to_thread(report_provider_status, "llm", ref, generation, denial)


_clients: OrderedDict[_ClientKey, _Client] = OrderedDict()
_client_loop: asyncio.AbstractEventLoop | None = None
_MAX_CLIENTS = 16
_POOL_SECRET = secrets.token_bytes(32)
_STREAM_CLOSE_GRACE_S = 0.5
_CANCEL_SETTLE_GRACE_S = 0.005
_SHIELDED_CLOSE_TASKS: weakref.WeakSet[asyncio.Task[object]] = weakref.WeakSet()
_DETACHED_CLOSE_TASKS: set[asyncio.Task[object]] = set()
_CLIENT_PENDING_STREAM_CLOSES: weakref.WeakKeyDictionary[
    httpx.AsyncClient, set[asyncio.Task[object]]
] = weakref.WeakKeyDictionary()


def _detach_close_task(
    task: asyncio.Task[object],
    *,
    client: httpx.AsyncClient | None = None,
) -> None:
    _DETACHED_CLOSE_TASKS.add(task)
    if client is not None:
        pending = _CLIENT_PENDING_STREAM_CLOSES.get(client)
        if pending is None:
            pending = set[asyncio.Task[object]]()
            _CLIENT_PENDING_STREAM_CLOSES[client] = pending
        pending.add(task)

    def _on_done(done_task: asyncio.Task[object]) -> None:
        _DETACHED_CLOSE_TASKS.discard(done_task)
        if client is not None:
            pending_for_client = _CLIENT_PENDING_STREAM_CLOSES.get(client)
            if pending_for_client is not None:
                pending_for_client.discard(done_task)
                if not pending_for_client:
                    _CLIENT_PENDING_STREAM_CLOSES.pop(client, None)
        if not done_task.cancelled():
            with contextlib.suppress(BaseException):
                done_task.exception()

    task.add_done_callback(_on_done)


async def _await_shielded_close[T](
    awaitable: Awaitable[T],
    *,
    grace_s: float | None = None,
    close_deadline: list[float | None] | None = None,
    client: httpx.AsyncClient | None = None,
) -> T | None:
    """Finish an async close within a bounded grace period before re-raising cancellation."""
    current = asyncio.current_task()
    if current is not None and current in _SHIELDED_CLOSE_TASKS:
        return await awaitable

    async def _run_close() -> T:
        return await awaitable

    effective_grace = _STREAM_CLOSE_GRACE_S if grace_s is None else max(0.0, grace_s)
    loop = asyncio.get_running_loop()
    ctx = current.get_context() if current is not None else None
    close_task: asyncio.Task[T] = loop.create_task(_run_close(), context=ctx)
    _SHIELDED_CLOSE_TASKS.add(cast("asyncio.Task[object]", close_task))
    cancelled = False
    if close_deadline is not None and close_deadline[0] is not None:
        grace_deadline = close_deadline[0]
    else:
        grace_deadline = loop.time() + effective_grace
        if close_deadline is not None:
            close_deadline[0] = grace_deadline
    if loop.time() >= grace_deadline and not close_task.done():
        # Shared deadline already expired on an earlier nested close; allow the
        # outer close coroutine to enter and finish immediately if non-blocking
        # without spending a second grace period.
        try:
            await asyncio.wait({close_task}, timeout=_CANCEL_SETTLE_GRACE_S)
        except asyncio.CancelledError:
            cancelled = True
    while not close_task.done():
        try:
            if loop.time() >= grace_deadline:
                break
            async with asyncio.timeout_at(grace_deadline):
                await asyncio.shield(close_task)
        except asyncio.CancelledError:
            if close_task.done() and not (current is not None and current.cancelling() > 0):
                raise
            cancelled = True
        except TimeoutError:
            break
        except BaseException:
            if cancelled or (current is not None and current.cancelling() > 0):
                raise asyncio.CancelledError from None
            raise
    if not close_task.done():
        close_task.cancel()
        try:
            await asyncio.wait({close_task}, timeout=_CANCEL_SETTLE_GRACE_S)
        except asyncio.CancelledError:
            cancelled = True
        if not close_task.done():
            _detach_close_task(cast("asyncio.Task[object]", close_task), client=client)
        elif not close_task.cancelled():
            with contextlib.suppress(BaseException):
                close_task.exception()
        if cancelled or (current is not None and current.cancelling() > 0):
            raise asyncio.CancelledError
        return None
    if not close_task.cancelled():
        exc = close_task.exception()
        if exc is not None and not (cancelled or (current is not None and current.cancelling() > 0)):
            raise exc
    if cancelled or (current is not None and current.cancelling() > 0):
        raise asyncio.CancelledError
    if close_task.cancelled():
        raise asyncio.CancelledError
    return close_task.result()


async def _close_http_client(
    http: httpx.AsyncClient,
    close_awaitable: Awaitable[object],
    *,
    close_deadline: list[float | None] | None = None,
) -> None:
    pending = tuple(_CLIENT_PENDING_STREAM_CLOSES.get(http, ()))
    active = tuple(task for task in pending if not task.done())
    if not active:
        await _await_shielded_close(close_awaitable, close_deadline=close_deadline)
        return
    loop = asyncio.get_running_loop()
    current = asyncio.current_task()
    ctx = current.get_context() if current is not None else None

    async def _deferred_client_close() -> None:
        try:
            await asyncio.gather(*active, return_exceptions=True)
        except BaseException:
            close_coro = getattr(close_awaitable, "close", None)
            if callable(close_coro):
                close_coro()
            raise
        with contextlib.suppress(BaseException):
            await close_awaitable

    deferred: asyncio.Task[object] = loop.create_task(_deferred_client_close(), context=ctx)
    _detach_close_task(deferred)


@asynccontextmanager
async def _shielded_async_context[T](
    cm: AbstractAsyncContextManager[T],
    *,
    grace_s: float | None = None,
    close_deadline: list[float | None] | None = None,
    client: httpx.AsyncClient | None = None,
) -> AsyncGenerator[T]:
    resource = await cm.__aenter__()
    try:
        yield resource
    except BaseException as exc:
        suppressed = await _await_shielded_close(
            cm.__aexit__(type(exc), exc, exc.__traceback__),
            grace_s=grace_s,
            close_deadline=close_deadline,
            client=client,
        )
        if not suppressed:
            raise
    else:
        await _await_shielded_close(
            cm.__aexit__(None, None, None),
            grace_s=grace_s,
            close_deadline=close_deadline,
            client=client,
        )


class _ShieldedAsyncByteStream(httpx.AsyncByteStream):
    """Shield EOF-triggered ``Response.aiter_raw() -> aclose()`` with the same grace."""

    def __init__(
        self,
        inner: httpx.AsyncByteStream,
        *,
        close_deadline: list[float | None] | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._inner = inner
        self._close_deadline = close_deadline
        self._client = client

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self._inner.__aiter__()

    async def aclose(self) -> None:
        await _await_shielded_close(
            self._inner.aclose(),
            close_deadline=self._close_deadline,
            client=self._client,
        )


_LLM_KEEPALIVE_LIMITS = httpx.Limits(
    max_connections=100, max_keepalive_connections=20, keepalive_expiry=60.0,
)


class _LLMAttempt:
    def __init__(self) -> None:
        self.events: set[str] = set()
        self.write_attempted = False
        self.stale_before_write = False

    async def trace(self, event: str, _info: dict[str, object]) -> None:
        self.events.add(event)

    @property
    def fresh(self) -> bool:
        return "connection.connect_tcp.started" in self.events

    @property
    def reused(self) -> bool:
        return not self.fresh and any(event.startswith("http11.") for event in self.events)

    @property
    def retryable_stale_before_write(self) -> bool:
        return self.reused and self.stale_before_write and not self.write_attempted


_llm_attempt: ContextVar[_LLMAttempt | None] = ContextVar("llm_http_attempt", default=None)


class _LLMPreWriteStream(httpcore.AsyncNetworkStream):
    def __init__(self, stream: httpcore.AsyncNetworkStream) -> None:
        self._stream = stream

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        return await self._stream.read(max_bytes, timeout)

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        if not buffer:
            return
        attempt = _llm_attempt.get()
        if attempt is not None and not attempt.write_attempted:
            if attempt.reused and bool(self._stream.get_extra_info("is_readable")):
                attempt.stale_before_write = True
                raise httpcore.ConnectError("reused socket closed before write")
            attempt.write_attempted = True
        await self._stream.write(buffer, timeout)

    async def aclose(self) -> None:
        await self._stream.aclose()

    async def start_tls(
        self,
        ssl_context: ssl.SSLContext,
        server_hostname: str | None = None,
        timeout: float | None = None,
    ) -> httpcore.AsyncNetworkStream:
        return _LLMPreWriteStream(
            await self._stream.start_tls(ssl_context, server_hostname, timeout)
        )

    def get_extra_info(self, info: str) -> object:
        return self._stream.get_extra_info(info)


class _LLMNetworkBackend(httpcore.AsyncNetworkBackend):
    def __init__(self) -> None:
        self._backend = cast(httpcore.AsyncNetworkBackend, httpcore.AnyIOBackend())

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[httpcore.SOCKET_OPTION] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        stream = await self._backend.connect_tcp(
            host, port, timeout, local_address, socket_options,
        )
        return _LLMPreWriteStream(stream)


class _LLMHTTPTransport(httpx.AsyncHTTPTransport):
    def __init__(self) -> None:
        self._pool = httpcore.AsyncConnectionPool(
            ssl_context=httpx.create_ssl_context(verify=outbound_tls_context(), trust_env=False),
            max_connections=_LLM_KEEPALIVE_LIMITS.max_connections,
            max_keepalive_connections=_LLM_KEEPALIVE_LIMITS.max_keepalive_connections,
            keepalive_expiry=_LLM_KEEPALIVE_LIMITS.keepalive_expiry,
            network_backend=_LLMNetworkBackend(),
        )


@asynccontextmanager
async def _shielded_stream(
    http: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    json: dict[str, object],
    headers: dict[str, str] | None,
    close_deadline: list[float | None] | None = None,
    extensions: dict[str, object] | None = None,
) -> AsyncGenerator[httpx.Response]:
    async with _shielded_async_context(
        http.stream(method, url, json=json, headers=headers, extensions=extensions),
        close_deadline=close_deadline,
        client=http,
    ) as response:
        raw_stream = getattr(response, "stream", None)
        if isinstance(raw_stream, httpx.AsyncByteStream) and not isinstance(
            raw_stream, _ShieldedAsyncByteStream
        ):
            response.stream = _ShieldedAsyncByteStream(
                raw_stream,
                close_deadline=close_deadline,
                client=http,
            )
        yield response


class _NullCookieJar(CookieJar):
    """Discard response Set-Cookie headers so pooled clients stay stateless across accounts."""

    def extract_cookies(self, response: object, request: object) -> None:
        return None

    def add_cookie_header(self, request: object) -> None:
        return None


async def trace_reply_request(request: httpx.Request) -> None:
    record = active_reply_timing.get()
    if record is None:
        return
    existing = request.extensions.get("trace")
    if getattr(existing, "_reply_traced", False):
        return
    reused = True

    async def trace(name: str, info: object) -> None:
        nonlocal reused
        if callable(existing):
            await cast("Callable[[str, object], Awaitable[None]]", existing)(name, info)
        if name in ("connection.connect_tcp.started", "connection.connect_unix_socket.started"):
            reused = False
        elif name.endswith(".failed"):
            reused = True
        elif name.endswith(".send_request_body.complete"):
            record("llm_request_sent", None)
        elif name.endswith(".receive_response_headers.complete"):
            record("llm_headers", reused)
            reused = True

    trace._reply_traced = True  # type: ignore[attr-defined]
    request.extensions["trace"] = trace


def _new_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=60,
        transport=_LLMHTTPTransport(),
        cookies=_NullCookieJar(),
        trust_env=False,
        follow_redirects=False,
        event_hooks={"request": [trace_reply_request]},
    )


def pool_key_hmac(raw_secret: str) -> str:
    return hmac.digest(_POOL_SECRET, raw_secret.encode(), "sha256").hex()[:24] if raw_secret else ""


def _client_key(
    route: LLMRoute | None, endpoint: str, headers: dict[str, str] | None,
    ref: str | None, ollama_compat: bool,
) -> _ClientKey:
    provider = route.provider if route else _completion_provider(httpx.URL(endpoint), ollama=ollama_compat)
    fingerprint = route.credential_generation if route else ""
    if not fingerprint:
        secret = route.api_key if route else None
        if not secret and headers:
            auth = httpx.Headers(headers)
            secret = auth.get("x-api-key") or auth.get("authorization")
        fingerprint = pool_key_hmac(secret or "")
    return provider, origin(endpoint), ref or "", fingerprint


@asynccontextmanager
async def _http_client(
    key: _ClientKey,
    *,
    close_deadline: list[float | None] | None = None,
) -> AsyncGenerator[_Client]:
    global _client_loop
    loop = asyncio.get_running_loop()
    if _client_loop is None or _client_loop.is_closed():
        _clients.clear()
        _client_loop = loop
    if _client_loop is not loop:
        http = _new_client()
        await http.__aenter__()
        try:
            yield _Client(key, http)
        except BaseException as exc:
            await _close_http_client(
                http, http.__aexit__(type(exc), exc, exc.__traceback__), close_deadline=close_deadline
            )
            raise
        else:
            await _close_http_client(
                http, http.__aexit__(None, None, None), close_deadline=close_deadline
            )
        return
    client = _clients.get(key)
    if client is None:
        client = _clients[key] = _Client(key, _new_client())
    else:
        _clients.move_to_end(key)
    client.uses += 1
    try:
        if len(_clients) > _MAX_CLIENTS:
            _, evicted = _clients.popitem(last=False)
            evicted.retired = True
            if not evicted.uses:
                await _close_http_client(evicted.http, evicted.http.aclose())
        yield client
    except (InferenceRouteUnavailable, ProviderQuotaOrAuthError) as exc:
        client.retire_on_denial(exc)
        raise
    finally:
        client.uses -= 1
        if client.retired and not client.uses:
            await _close_http_client(
                client.http, client.http.aclose(), close_deadline=close_deadline
            )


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
            await _close_http_client(client.http, client.http.aclose())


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


_QUOTA_ERROR_PHRASES = (
    "credit balance is too low",
    "reached your specified api usage limits",
    "reached your specified workspace api usage limits",
)


def _is_quota_error_body(body: object) -> bool:
    if isinstance(body, (bytes, bytearray)):
        if len(body) > 16_384:
            return False
        try:
            body = json.loads(body)
        except (ValueError, UnicodeDecodeError):
            return False
    elif isinstance(body, str):
        if len(body) > 16_384:
            return False
        try:
            body = json.loads(body)
        except ValueError:
            return False
    if not isinstance(body, dict):
        return False
    fields = cast(dict[str, object], body)
    err = fields.get("error")
    if isinstance(err, dict):
        err_fields = cast(dict[str, object], err)
        err_type = err_fields.get("type")
        msg = err_fields.get("message")
        return (
            (err_type is None or err_type in {"invalid_request_error", "billing_error"})
            and isinstance(msg, str)
            and any(phrase in msg.casefold() for phrase in _QUOTA_ERROR_PHRASES)
        )
    msg = fields.get("message")
    return isinstance(msg, str) and any(
        phrase in msg.casefold() for phrase in _QUOTA_ERROR_PHRASES
    )


def denial_from_body(
    status: int, body: object, *, retry_after_s: float | None = None,
) -> ProviderQuotaOrAuthError | None:
    if status == 401 or status == 402 or status == 403 or status == 429:
        return ProviderQuotaOrAuthError(status, retry_after_s=retry_after_s)
    if status == 400 and _is_quota_error_body(body):
        return ProviderQuotaOrAuthError(402)
    return None


def denial_from_response(response: httpx.Response) -> ProviderQuotaOrAuthError | None:
    status = response.status_code
    if status == 401 or status == 402 or status == 403 or status == 429:
        return ProviderQuotaOrAuthError(status, retry_after_s=_retry_after(response.headers.get("retry-after")))
    if status == 400:
        try:
            raw = response.content
        except httpx.ResponseNotRead:
            return None
        if _is_quota_error_body(raw):
            return ProviderQuotaOrAuthError(402)
    return None


def denial_from_exception(exc: BaseException) -> ProviderQuotaOrAuthError | None:
    if isinstance(exc, ProviderQuotaOrAuthError):
        return exc
    response = getattr(exc, "response", None)
    if isinstance(response, httpx.Response):
        denial = denial_from_response(response)
        if denial is not None:
            return denial
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return denial_from_body(status, getattr(exc, "body", None))
    return None


def _json_fields(value: object) -> dict[str, object]:
    return cast(dict[str, object], value) if isinstance(value, dict) else {}


def _token_count(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _completion_provider(url: httpx.URL, *, ollama: bool) -> str:
    if ollama:
        return "ollama"
    if url.path.rstrip("/").endswith("/v1/messages"):
        return "anthropic"
    host = url.host.rstrip(".")
    if host == "openrouter.ai" or host.endswith(".openrouter.ai"):
        return "openrouter"
    return "ollama" if url.port == 11434 else "openai_compatible"


def _completion_usage(
    response: httpx.Response,
    endpoint: str,
    payload: dict[str, object],
    *,
    route: LLMRoute | None,
    scope: RequestScope | None,
    ref: str | None,
    ollama_compat: bool,
) -> LLMUsageReport | None:
    body = _json_fields(response.json())
    usage = _json_fields(body.get("usage"))
    native_ollama = "prompt_eval_count" in body or "eval_count" in body
    if not usage and not native_ollama:
        return None
    prompt_details = _json_fields(usage.get("prompt_tokens_details"))
    input_tokens = usage.get("input_tokens", usage.get("prompt_tokens", body.get("prompt_eval_count")))
    output_tokens = usage.get("output_tokens", usage.get("completion_tokens", body.get("eval_count")))
    cost = usage.get("cost")
    model = route.model if route else payload.get("model")
    return LLMUsageReport(
        account_id=scope.account_id if scope else "default",
        purpose=scope.purpose if scope else "background",
        provider=route.provider if route else _completion_provider(
            httpx.URL(endpoint), ollama=ollama_compat or native_ollama,
        ),
        model=model if isinstance(model, str) else "",
        credential_ref=ref,
        route_id=route.route_id if route else "",
        input_tokens=_token_count(input_tokens),
        output_tokens=_token_count(output_tokens),
        cache_creation_tokens=_token_count(usage.get("cache_creation_input_tokens")),
        cache_read_tokens=_token_count(usage.get("cache_read_input_tokens", prompt_details.get("cached_tokens"))),
        reported_cost_usd=(
            float(cost) if isinstance(cost, int | float) and not isinstance(cost, bool) and math.isfinite(cost) else None
        ),
    )


async def _post_with_stale_retry(
    http: httpx.AsyncClient,
    endpoint: str,
    payload: dict[str, object],
    *,
    headers: dict[str, str] | None,
    before_send: Callable[[], Awaitable[None]],
) -> httpx.Response:
    async with AsyncExitStack() as stack:
        active_http = http
        posted: httpx.Response | None = None
        for stale_retry in (False, True):
            if stale_retry:
                await before_send()
                active_http = await stack.enter_async_context(_new_client())
            probe = _LLMAttempt()
            token = _llm_attempt.set(probe)
            try:
                posted = await active_http.post(
                    endpoint, json=payload, headers=headers,
                    extensions={"trace": probe.trace},
                )
            except httpx.TransportError:
                if not stale_retry and probe.retryable_stale_before_write:
                    continue
                raise
            finally:
                _llm_attempt.reset(token)
            break
        assert posted is not None
        return posted


async def _open_stream_with_stale_retry(
    stack: AsyncExitStack,
    http: httpx.AsyncClient,
    endpoint: str,
    payload: dict[str, object],
    *,
    headers: dict[str, str] | None,
    close_deadline: list[float | None],
    before_send: Callable[[], Awaitable[None]],
) -> tuple[httpx.Response, httpx.AsyncClient]:
    active_http = http
    opened: httpx.Response | None = None
    for stale_retry in (False, True):
        if stale_retry:
            close_deadline[0] = None
            await before_send()
            active_http = await stack.enter_async_context(_new_client())
        probe = _LLMAttempt()
        token = _llm_attempt.set(probe)
        try:
            opened = await stack.enter_async_context(_shielded_stream(
                active_http,
                "POST",
                endpoint,
                json=payload,
                headers=headers,
                close_deadline=close_deadline,
                extensions={"trace": probe.trace},
            ))
        except httpx.TransportError:
            if not stale_retry and probe.retryable_stale_before_write:
                continue
            raise
        finally:
            _llm_attempt.reset(token)
        break
    assert opened is not None
    return opened, active_http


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
            if scope.before_send is not None:
                await asyncio.to_thread(scope.before_send)

    key = _client_key(route, endpoint, headers, ref, ollama_compat)
    async with _http_client(key) as client:
        http = client.http
        for attempt in range(2):
            await before_send()
            response = await _post_with_stale_retry(
                http, endpoint, payload, headers=headers, before_send=before_send,
            )
            if ollama_compat and rejects_reasoning_effort(response):
                fallback_payload = dict(payload)
                fallback_payload.pop("reasoning_effort", None)
                await before_send()
                response = await _post_with_stale_retry(
                    http, endpoint, fallback_payload, headers=headers, before_send=before_send,
                )
            denial = denial_from_response(response)
            if denial is None:
                response.raise_for_status()
                try:
                    report = _completion_usage(
                        response, endpoint, payload, route=route, scope=scope, ref=ref, ollama_compat=ollama_compat,
                    )
                    if report is not None:
                        await asyncio.to_thread(report_llm_usage, report)
                except Exception:
                    pass
                return response
            delay = denial.retry_after_s
            remaining = scope.deadline - asyncio.get_running_loop().time() if scope and scope.deadline else 0.0
            if (
                attempt == 0
                and not (route is not None and route.credential_pool)
                and denial.status == 429
                and delay is not None
                and delay <= 5
                and delay < remaining
            ):
                await asyncio.sleep(delay)
                continue
            await client.report_denial(ref, generation, denial)
            raise denial
    raise AssertionError("Completion attempt did not settle")


async def record_stream_usage(
    endpoint: str,
    payload: dict[str, object],
    *,
    route: LLMRoute | None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_creation_tokens: int = 0,
    cache_read_tokens: int = 0,
    reported_cost_usd: float | None = None,
    ollama_compat: bool = False,
) -> None:
    scope = _request_scope.get()
    ref = route.credential_ref if route else default_credential_ref("llm")
    model = route.model if route else payload.get("model")
    cost = (
        float(reported_cost_usd)
        if reported_cost_usd is not None and math.isfinite(reported_cost_usd)
        else None
    )
    report = LLMUsageReport(
        account_id=scope.account_id if scope else "default",
        purpose=scope.purpose if scope else "background",
        provider=route.provider if route else _completion_provider(
            httpx.URL(endpoint), ollama=ollama_compat,
        ),
        model=model if isinstance(model, str) else "",
        credential_ref=ref,
        route_id=route.route_id if route else "",
        input_tokens=_token_count(input_tokens),
        output_tokens=_token_count(output_tokens),
        cache_creation_tokens=_token_count(cache_creation_tokens),
        cache_read_tokens=_token_count(cache_read_tokens),
        reported_cost_usd=cost,
    )
    try:
        await asyncio.to_thread(report_llm_usage, report)
    except Exception:
        pass


@asynccontextmanager
async def open_completion_stream(
    endpoint: str,
    payload: dict[str, object],
    headers: dict[str, str] | None,
    *,
    route: LLMRoute | None,
    ollama_compat: bool = False,
) -> AsyncGenerator[httpx.Response]:
    """Open an SSE completion stream through the pooled route-bound HTTP client."""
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

    request_payload = dict(payload)
    close_deadline: list[float | None] = [None]
    key = _client_key(route, endpoint, headers, ref, ollama_compat)
    async with _http_client(key, close_deadline=close_deadline) as client:
        http = client.http
        for attempt in range(2):
            close_deadline[0] = None
            await before_send()
            async with AsyncExitStack() as stack:
                response, active_http = await _open_stream_with_stale_retry(
                    stack,
                    http,
                    endpoint,
                    request_payload,
                    headers=headers,
                    close_deadline=close_deadline,
                    before_send=before_send,
                )
                if response.status_code == 400:
                    await response.aread()
                    if ollama_compat and rejects_reasoning_effort(response):
                        fallback_payload = dict(request_payload)
                        fallback_payload.pop("reasoning_effort", None)
                        await before_send()
                        close_deadline[0] = None
                        retry_response, _ = await _open_stream_with_stale_retry(
                            stack,
                            active_http,
                            endpoint,
                            fallback_payload,
                            headers=headers,
                            close_deadline=close_deadline,
                            before_send=before_send,
                        )
                        if retry_response.status_code == 400:
                            await retry_response.aread()
                        retry_denial = denial_from_response(retry_response)
                        if retry_denial is not None:
                            await client.report_denial(ref, generation, retry_denial)
                            raise retry_denial
                        retry_response.raise_for_status()
                        yield retry_response
                        return
                denial = denial_from_response(response)
                if denial is None:
                    response.raise_for_status()
                    yield response
                    return
                delay = denial.retry_after_s
                remaining = (
                    scope.deadline - asyncio.get_running_loop().time()
                    if scope and scope.deadline
                    else 0.0
                )
                if (
                    attempt == 0
                    and not (route is not None and route.credential_pool)
                    and denial.status == 429
                    and delay is not None
                    and delay <= 5
                    and delay < remaining
                ):
                    retry_delay = delay
                else:
                    await client.report_denial(ref, generation, denial)
                    raise denial
            await asyncio.sleep(retry_delay)
    raise AssertionError("Streaming completion attempt did not settle")
