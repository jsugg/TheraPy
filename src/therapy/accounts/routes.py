"""Sign-in, sign-out and invitation routes under ``/api/auth``."""

from __future__ import annotations

import hmac
import logging
import os
import re
import secrets
import sqlite3
import threading
from collections.abc import Awaitable, Callable
from contextlib import closing
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Annotated, Final
from urllib.parse import urlencode, urlsplit

import anyio.to_thread
from fastapi import APIRouter, BackgroundTasks, Depends, Form, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field

from therapy.accounts import attempts, mail, oidc
from therapy.accounts.catalog import (
    ABSOLUTE_SESSION_SECONDS,
    TRANSACTION_SECONDS,
    AccountDisabled,
    EmailTaken,
    ErasePending,
    InvitationUnusable,
    LegacyRootTaken,
    NotInvited,
    PinMissing,
    ResetUnusable,
    SignedIn,
    catalog_for,
    lock_after_seconds,
)
from therapy.accounts.installation import ensure_installation_id, get_installation_id
from therapy.accounts.middleware import SESSION_COOKIE
from therapy.accounts.scope import auth_required, current_account
from therapy.accounts.unlock import (
    ALGORITHMS,
    PasskeyRejected,
    b64url,
    b64url_decode,
    hash_password,
    password_matches,
    verify_assertion,
    verify_registration,
)
from therapy.database import database_path, owner_generation
from therapy.extensions import SessionTransition, get_extensions
from therapy.server import limits

SIGN_IN_COOKIE: Final = "__Host-therapy_signin"
SIGN_IN_PAGE: Final = "/signin.html"
DEFAULT_INVITATION_DAYS: Final = 7
MAX_EMAIL: Final = 254
MIN_PASSWORD: Final = 10
MAX_PASSWORD: Final = 128
_EMAIL: Final = re.compile(r"[^@\s]+@[^@\s.]+(\.[^@\s.]+)+")
# Each password scrypt holds 32 MiB; past this many at once, answer 503.
MAX_HASHING: Final = 4
_hashing = threading.BoundedSemaphore(MAX_HASHING)
_LANGUAGES: Final = frozenset({"en", "es", "pt"})

logger = logging.getLogger(__name__)


def accounts_on() -> None:
    """Without ``THERAPY_AUTH=required`` these routes do not exist, as before accounts."""
    if not auth_required():
        raise HTTPException(status_code=404, detail="Not Found")


router = APIRouter(
    prefix="/api/auth", tags=["accounts"], dependencies=[Depends(accounts_on)]
)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class InvitationCreate(_Strict):
    days: int = Field(default=DEFAULT_INVITATION_DAYS, ge=1, le=30)


class InvitationInspect(_Strict):
    token: str = Field(min_length=1, max_length=200)


class PinBody(_Strict):
    pin: str = Field(pattern=r"^[0-9]{4,12}$")


class PinAttempt(_Strict):
    pin: str = Field(max_length=64)


class Presence(_Strict):
    visible: bool
    tab: str = Field("", max_length=64, pattern=r"^[A-Za-z0-9_-]*$")
    active: bool = False
    seq: int | None = Field(default=None, ge=0)


class PasswordSignIn(_Strict):
    # No length bounds here: a validation error would echo the password back.
    email: str
    password: str
    return_to: str | None = None


class PasswordRegistration(PasswordSignIn):
    token: str | None = None


class ResetRequest(_Strict):
    email: str = ""
    lang: str = "en"


class ResetInspect(_Strict):
    token: str = Field(min_length=1, max_length=200)


class ResetConfirm(_Strict):
    # Defaults and no bounds: a validation error would echo the password back.
    token: str = ""
    password: str = ""


class PasskeyRegistration(_Strict):
    credential_id: str = Field(max_length=1400)
    client_data_json: str = Field(max_length=4000)
    authenticator_data: str = Field(max_length=4000)
    public_key: str = Field(max_length=2000)
    algorithm: int


class PasskeyAssertion(_Strict):
    credential_id: str = Field(max_length=1400)
    client_data_json: str = Field(max_length=4000)
    authenticator_data: str = Field(max_length=4000)
    signature: str = Field(max_length=2000)


def invitation_url(token: str, base: str) -> str:
    return f"{base}{SIGN_IN_PAGE}#invite={token}"


def _safe_return(value: str | None) -> str:
    if (
        not value
        or not value.startswith("/")
        or value.startswith("//")
        or "\\" in value
    ):
        return "/"
    return value


def _failed(error: str, invitation: str | None = None) -> RedirectResponse:
    """Back to the sign-in page, with the invitation while it can still be used."""
    fragment = {"error": error} | ({"invite": invitation} if invitation else {})
    response = RedirectResponse(f"{SIGN_IN_PAGE}#{urlencode(fragment)}", status_code=302)
    response.headers["cache-control"] = "no-store"
    response.delete_cookie(SIGN_IN_COOKIE, path="/", secure=True, httponly=True)
    return response


def _session_response(
    request: Request,
    response: RedirectResponse | JSONResponse,
    account_id: str,
    method: str,
) -> None:
    """Sign this browser in to ``account_id``, ending the sign-in it had."""
    catalog = catalog_for()
    earlier = request.cookies.get(SESSION_COOKIE)
    if earlier:
        catalog.revoke_session(earlier)
    token = catalog.issue_session(account_id, method=method)
    extensions = get_extensions()
    if extensions:
        installation_id = ensure_installation_id(request, response)
        previous = current_account.get()
        signed_in = catalog.resolve_session_read_only(token)
        if signed_in is None:
            raise HTTPException(status_code=403, detail="account_unavailable")
        event = SessionTransition(
            installation_id=installation_id,
            account_id=account_id,
            session_id=signed_in.session_id,
            previous_account_id=previous.account_id if previous else None,
            previous_session_id=previous.session_id if previous else None,
        )
        for extension in extensions:
            if extension.on_sign_in_switch is not None:
                extension.on_sign_in_switch(event)
    response.headers["cache-control"] = "no-store"
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=ABSOLUTE_SESSION_SECONDS,
        path="/",
        secure=True,
        httponly=True,
        samesite="lax",
    )


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, UTC).isoformat()


def _signed_in() -> SignedIn:
    account = current_account.get()
    if account is None:
        raise HTTPException(status_code=401, detail="signed_out")
    return account


def _generation(account: SignedIn) -> str:
    directory = account.data_dir or Path(os.environ.get("THERAPY_DATA_DIR", "data"))
    path = database_path(directory)
    if not path.is_file():
        return "original"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return owner_generation(db)


@router.get("/transcript-cache")
def transcript_cache(request: Request) -> JSONResponse:
    account = _signed_in()
    installation = get_installation_id(request)
    event = SessionTransition(installation_id=installation, account_id=account.account_id,
                              session_id=account.session_id)
    headers = {"cache-control": "private, no-store"}
    if account.locked or not any(catalog_for().unlock_methods(account.account_id)) or any(
        extension.personal_device is None or not extension.personal_device(event)
        for extension in get_extensions()
    ):
        return JSONResponse({"key": None}, headers=headers)
    generation = _generation(account)
    # A new sign-in, account, installation or archive cannot decrypt an earlier tail.
    binding = "\0".join(("therapy-transcript-v1", account.account_id, installation or "", generation))
    key = hmac.digest(request.cookies[SESSION_COOKIE].encode(), binding.encode(), "sha256")
    return JSONResponse({"key": b64url(key), "owner_generation": generation,
                         "account_id": account.account_id}, headers=headers)


def _is_personal_device(account: SignedIn, request: Request | None) -> bool | None:
    if request is None:
        return None
    extensions = get_extensions()
    if not extensions:
        return None
    installation = get_installation_id(request)
    event = SessionTransition(
        installation_id=installation,
        account_id=account.account_id,
        session_id=account.session_id,
    )
    return not any(
        extension.personal_device is None or not extension.personal_device(event)
        for extension in extensions
    )


def _account_completed_turns(account: SignedIn) -> int:
    directory = account.data_dir or Path(os.environ.get("THERAPY_DATA_DIR", "data"))
    path = database_path(directory)
    if not path.is_file():
        return 0
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            row = db.execute("SELECT COUNT(*) FROM turns WHERE role = 'assistant'").fetchone()
            return int(row[0]) if row is not None else 0
    except sqlite3.Error:
        return 0


def _me_body(
    account: SignedIn, *, locked: bool, request: Request | None = None
) -> dict[str, object]:
    catalog = catalog_for()
    pin_set, _ = catalog.unlock_methods(account.account_id)
    passkeys = [b64url(raw) for raw in catalog.passkey_ids(account.account_id)]
    personal_device = _is_personal_device(account, request)
    body: dict[str, object] = {
        "mode": "required",
        "signed_in": True,
        "account_id": account.account_id,
        "owner_generation": _generation(account),
        "owner": account.is_owner,
        "locked": locked,
        "pin_set": pin_set,
        "passkeys": len(passkeys),
        "passkey_ids": passkeys,
        "recently_unlocked": account.recently_unlocked and not locked,
        "lock_after_seconds": lock_after_seconds(),
    }
    if personal_device is not None:
        body["personal_device"] = personal_device
        if personal_device and not pin_set and not passkeys:
            body["completed_turns"] = _account_completed_turns(account)
    return body


@router.get("/me")
def me(request: Request) -> JSONResponse:
    account = current_account.get()
    if account is None:
        return JSONResponse({"detail": "signed_out"}, status_code=401)
    return JSONResponse(
        _me_body(account, locked=account.locked, request=request),
        headers={"cache-control": "no-store"},
    )


@router.post("/presence")
def presence(request: Request, body: Presence) -> JSONResponse:
    """The app went to the background or came back; the answer says if it is locked."""
    account = _signed_in()
    unlocked = catalog_for().presence(
        account.session_id,
        visible=body.visible,
        tab=body.tab,
        active=body.active,
        seq=body.seq,
    )
    return JSONResponse(
        _me_body(account, locked=not unlocked, request=request), headers={"cache-control": "no-store"}
    )


@router.post("/lock")
def lock() -> dict[str, bool]:
    catalog_for().lock(_signed_in().session_id)
    return {"locked": True}


@router.put("/pin")
def set_pin(body: PinBody) -> dict[str, bool]:
    try:
        catalog_for().set_pin(_signed_in().session_id, body.pin)
    except PermissionError:
        raise HTTPException(status_code=423, detail="locked") from None
    return {"pin_set": True}


@router.post("/unlock/pin")
def unlock_with_pin(body: PinAttempt, request: Request) -> JSONResponse:
    account = _signed_in()
    outcome = catalog_for().unlock_with_pin(account.session_id, body.pin)
    if outcome.state == "unlocked":
        return JSONResponse({"unlocked": True})
    if outcome.state == "wait":
        return JSONResponse(
            {"detail": "wait", "retry_after": outcome.retry_after},
            status_code=429,
            headers={"retry-after": str(outcome.retry_after)},
        )
    if outcome.state == "no_pin":
        return JSONResponse({"detail": "no_pin"}, status_code=409)
    if outcome.state == "signed_out":
        _notify_sign_out(request, account)
        response = JSONResponse({"detail": "signed_out"}, status_code=401)
        response.delete_cookie(SESSION_COOKIE, path="/", secure=True, httponly=True)
        return response
    return JSONResponse({"detail": "wrong_pin"}, status_code=403)


def _relying_party(request: Request) -> tuple[str, str]:
    """This site's origin and WebAuthn relying-party id (its host name)."""
    base = oidc.public_url() or str(request.base_url)
    parts = urlsplit(base)
    return f"{parts.scheme}://{parts.netloc}", parts.hostname or ""


def _rejected() -> HTTPException:
    return HTTPException(status_code=400, detail="passkey_rejected")


@router.post("/passkeys/options")
def passkey_options(request: Request) -> dict[str, object]:
    """What the page needs to register this device's fingerprint or face."""
    account = _signed_in()
    catalog = catalog_for()
    _, rp_id = _relying_party(request)
    return {
        "challenge": catalog.new_challenge(account.session_id, "register"),
        "rp_id": rp_id,
        # An authenticator keeps one passkey per user handle and may sync it to other
        # devices: a handle of its own keeps each device's registration apart.
        "user_id": b64url(secrets.token_bytes(32)),
        "algorithms": list(ALGORITHMS),
        # Read by pages opened before every device had its own registration.
        "exclude": [],
    }


@router.post("/passkeys", status_code=201)
def register_passkey(body: PasskeyRegistration, request: Request) -> dict[str, int]:
    account = _signed_in()
    catalog = catalog_for()
    challenge = catalog.take_challenge(account.session_id, "register")
    origin, rp_id = _relying_party(request)
    if challenge is None or body.algorithm not in ALGORITHMS:
        raise _rejected()
    try:
        credential_id = b64url_decode(body.credential_id)
        public_key = b64url_decode(body.public_key)
        count = verify_registration(
            client_data_json=b64url_decode(body.client_data_json),
            authenticator_data=b64url_decode(body.authenticator_data),
            credential_id=credential_id,
            public_key=public_key,
            algorithm=body.algorithm,
            challenge=challenge,
            origin=origin,
            rp_id=rp_id,
        )
        catalog.add_passkey(
            account.session_id, credential_id, public_key, body.algorithm, count
        )
    except (PasskeyRejected, ValueError):
        raise _rejected() from None
    except PermissionError:
        raise HTTPException(status_code=423, detail="locked") from None
    return {"passkeys": catalog.unlock_methods(account.account_id)[1]}


@router.delete("/passkeys/{credential_id}")
def remove_passkey(credential_id: str) -> dict[str, int]:
    """Turn fingerprint or face off for the device that registered ``credential_id``."""
    account = _signed_in()
    catalog = catalog_for()
    try:
        removed = catalog.remove_passkey(account.session_id, b64url_decode(credential_id))
    except PinMissing:
        raise HTTPException(status_code=409, detail="no_pin") from None
    except PermissionError:
        raise HTTPException(status_code=423, detail="locked") from None
    except PasskeyRejected:
        removed = False
    if not removed:
        raise HTTPException(status_code=404, detail="no_passkey")
    return {"passkeys": catalog.unlock_methods(account.account_id)[1]}


@router.post("/unlock/passkey/options")
def unlock_options(request: Request) -> dict[str, object]:
    account = _signed_in()
    catalog = catalog_for()
    allow = catalog.passkey_ids(account.account_id)
    if not allow:
        raise HTTPException(status_code=409, detail="no_passkey")
    _, rp_id = _relying_party(request)
    return {
        "challenge": catalog.new_challenge(account.session_id, "unlock"),
        "rp_id": rp_id,
        "allow": [b64url(raw) for raw in allow],
    }


@router.post("/unlock/passkey")
def unlock_with_passkey(body: PasskeyAssertion, request: Request) -> dict[str, bool]:
    account = _signed_in()
    catalog = catalog_for()
    challenge = catalog.take_challenge(account.session_id, "unlock")
    origin, rp_id = _relying_party(request)
    try:
        credential_id = b64url_decode(body.credential_id)
        stored = catalog.passkey(account.account_id, credential_id)
        if challenge is None or stored is None:
            raise PasskeyRejected("unknown")
        count = verify_assertion(
            client_data_json=b64url_decode(body.client_data_json),
            authenticator_data=b64url_decode(body.authenticator_data),
            signature=b64url_decode(body.signature),
            public_key=stored.public_key,
            algorithm=stored.algorithm,
            challenge=challenge,
            origin=origin,
            rp_id=rp_id,
            stored_sign_count=stored.sign_count,
        )
        catalog.unlock_with_passkey(account.session_id, credential_id, count)
    except (PasskeyRejected, PermissionError):
        raise _rejected() from None
    return {"unlocked": True}


@router.post("/google/start")
def google_start(
    invite: Annotated[str | None, Form(max_length=200)] = None,
    return_to: Annotated[str | None, Form(max_length=2000)] = None,
) -> RedirectResponse:
    """Begin a Google sign-in; a form post keeps the invitation out of every URL."""
    provider = oidc.google()
    if provider is None:
        return _failed("not_configured", invite)
    browser = secrets.token_urlsafe(32)
    nonce = secrets.token_urlsafe(24)
    verifier = oidc.new_verifier()
    state = catalog_for().begin_transaction(
        provider="google",
        browser=browser,
        nonce=nonce,
        verifier=verifier,
        invitation=invite or None,
        return_to=_safe_return(return_to),
    )
    try:
        location = oidc.authorization_url(
            provider, state=state, nonce=nonce, verifier=verifier
        )
    except Exception:
        return _failed("provider_unreachable", invite)
    response = RedirectResponse(location, status_code=302)
    response.headers["cache-control"] = "no-store"
    response.set_cookie(
        SIGN_IN_COOKIE,
        browser,
        max_age=TRANSACTION_SECONDS,
        path="/",
        secure=True,
        httponly=True,
        samesite="lax",
    )
    return response


@router.get("/google/callback")
def google_callback(
    request: Request,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
) -> RedirectResponse:
    browser = request.cookies.get(SIGN_IN_COOKIE)
    catalog = catalog_for()
    transaction = (
        catalog.take_transaction(state, browser=browser) if state and browser else None
    )
    if transaction is None:
        return _failed("expired")
    if error is not None or not code:
        return _failed("cancelled", transaction.invitation)
    provider = oidc.google()
    if provider is None:
        return _failed("not_configured", transaction.invitation)
    try:
        identity = oidc.redeem(
            provider, code=code, verifier=transaction.verifier, nonce=transaction.nonce
        )
        account_id = catalog.sign_in_with_provider(
            identity.issuer,
            identity.subject,
            identity.email,
            invitation=transaction.invitation,
        )
    except oidc.SignInFailed:
        return _failed("sign_in_failed", transaction.invitation)
    except NotInvited:
        return _failed("not_invited")
    except (AccountDisabled, ErasePending):
        return _failed("account_disabled")
    except InvitationUnusable as exc:
        return _failed(f"invitation_{exc.state}")
    except LegacyRootTaken:
        return _failed("invitation_used")
    response = RedirectResponse(transaction.return_to, status_code=302)
    response.delete_cookie(SIGN_IN_COOKIE, path="/", secure=True, httponly=True)
    _session_response(request, response, account_id, "google")
    return response


def _refused(status: int, detail: str, retry_after: int | None = None) -> JSONResponse:
    headers = {"cache-control": "no-store"}
    if retry_after is not None:
        headers["retry-after"] = str(retry_after)
    return JSONResponse({"detail": detail}, status_code=status, headers=headers)


def _email_problem(email: str) -> str | None:
    if len(email) > MAX_EMAIL or not _EMAIL.fullmatch(email):
        return "invalid_email"
    return None


def _password_problem(password: str) -> str | None:
    if len(password) < MIN_PASSWORD:
        return "password_too_short"
    if len(password) > MAX_PASSWORD:
        return "password_too_long"
    return None


def _credentials_problem(email: str, password: str) -> str | None:
    return _email_problem(email) or _password_problem(password)


@cache
def _proxies() -> limits.Limits:
    return limits.load(os.environ)


def _client_key(request: Request) -> str:
    return "client:" + _proxies().client_key(request.scope)


def _signed_in_by_password(
    request: Request, account_id: str, return_to: str | None
) -> JSONResponse:
    response = JSONResponse({"ok": True, "redirect": _safe_return(return_to)})
    _session_response(request, response, account_id, "password")
    return response


@router.post("/register")
def register(body: PasswordRegistration, request: Request) -> JSONResponse:
    """Create an account with an email address and a password, from an invitation."""
    email = body.email.strip().lower()
    problem = _credentials_problem(email, body.password)
    if problem is not None:
        return _refused(400, problem)
    client = _client_key(request)
    wait = attempts.reserve(client)
    if wait is not None:
        return _refused(429, "too_many_attempts", wait)
    try:
        return _register(body, request, email, client)
    finally:
        attempts.release(client)


def _register(
    body: PasswordRegistration, request: Request, email: str, client: str
) -> JSONResponse:
    if not body.token or len(body.token) > 200:
        return _refused(403, "not_invited")
    catalog = catalog_for()
    # Checked again, atomically, on creation; this spares a stranger's scrypt.
    state = catalog.inspect_invitation(body.token)
    if state != "pending":
        attempts.failed(client)
        return _refused(403, f"invitation_{state}")
    if not _hashing.acquire(blocking=False):
        return _refused(503, "busy", 1)
    try:
        password = hash_password(body.password)
    finally:
        _hashing.release()
    try:
        account_id = catalog.register_with_password(
            email, password, invitation=body.token
        )
    except NotInvited:
        return _refused(403, "not_invited")
    except InvitationUnusable as exc:
        attempts.failed(client)
        return _refused(403, f"invitation_{exc.state}")
    except LegacyRootTaken:
        return _refused(403, "invitation_used")
    except EmailTaken:
        attempts.failed(client)
        return _refused(409, "email_unavailable")
    return _signed_in_by_password(request, account_id, body.return_to)


@router.post("/sign-in")
def sign_in_with_password(body: PasswordSignIn, request: Request) -> JSONResponse:
    """Wrong password, unknown address, switched-off account: one answer for all."""
    email = body.email.strip().lower()
    problem = _credentials_problem(email, body.password)
    if problem is not None:
        return _refused(400, problem)
    by_email = "email:" + email
    client = _client_key(request)
    wait = attempts.reserve(by_email, client)
    if wait is not None:
        return _refused(429, "too_many_attempts", wait)
    try:
        catalog = catalog_for()
        account = catalog.password_account(email)
        if not _hashing.acquire(blocking=False):
            return _refused(503, "busy", 1)
        try:
            matches = password_matches(
                body.password, None if account is None else account.password
            )
        finally:
            _hashing.release()
        if account is None or not matches or account.disabled:
            attempts.failed(by_email, client)
            return _refused(401, "invalid_credentials")
        attempts.succeeded(by_email)
    finally:
        attempts.release(by_email, client)
    catalog.note_password_use(account.account_id)
    return _signed_in_by_password(request, account.account_id, body.return_to)


@router.get("/signin-options")
def signin_options() -> JSONResponse:
    return JSONResponse(
        {"password_reset_available": mail.mail_configured()},
        headers={"cache-control": "no-store"},
    )


@router.post("/password-reset/request")
def request_password_reset(
    body: ResetRequest, request: Request, background: BackgroundTasks
) -> JSONResponse:
    """The same answer for every address; only an active password account gets mail.

    The lookup and the send run after the answer, so its timing says nothing
    about the address either.
    """
    email = body.email.strip().lower()
    if _email_problem(email) is not None:
        return _refused(400, "invalid_email")
    if not mail.mail_configured():
        return _refused(503, "password_reset_unavailable")
    keys = ("reset-email:" + email, "reset-" + _client_key(request))
    wait = attempts.reserve(*keys)
    if wait is not None:
        return _refused(429, "too_many_attempts", wait)
    try:
        attempts.failed(*keys)
    finally:
        attempts.release(*keys)
    lang = body.lang if body.lang in _LANGUAGES else "en"
    base = oidc.public_url()
    if base is None:
        return _refused(503, "password_reset_unavailable")
    background.add_task(_send_password_reset, email, base, lang)
    return JSONResponse({"ok": True}, headers={"cache-control": "no-store"})


def _send_password_reset(email: str, base: str, lang: str) -> None:
    try:
        token = catalog_for().create_password_reset(email)
        if token is not None:
            mail.send_reset_link(email, f"{base}{SIGN_IN_PAGE}#reset={token}", lang)
    except Exception as error:
        logger.warning("password reset not sent: %s", type(error).__name__)


@router.post("/password-reset/inspect")
def inspect_password_reset(body: ResetInspect, request: Request) -> JSONResponse:
    client = _client_key(request)
    wait = attempts.reserve(client)
    if wait is not None:
        return _refused(429, "too_many_attempts", wait)
    try:
        state = catalog_for().inspect_password_reset(body.token)
        if state == "invalid":
            attempts.failed(client)
    finally:
        attempts.release(client)
    return JSONResponse({"state": state}, headers={"cache-control": "no-store"})


@router.post("/password-reset/confirm")
def confirm_password_reset(body: ResetConfirm, request: Request) -> JSONResponse:
    """Set the new password from a reset link, end every sign-in, and sign in here."""
    problem = _password_problem(body.password)
    if problem is not None:
        return _refused(400, problem)
    client = _client_key(request)
    wait = attempts.reserve(client)
    if wait is not None:
        return _refused(429, "too_many_attempts", wait)
    try:
        catalog = catalog_for()
        # Checked again, atomically, on use; this spares a stranger's scrypt.
        state = catalog.inspect_password_reset(body.token) if body.token else "invalid"
        if state != "valid":
            if state == "invalid":
                attempts.failed(client)
            return _refused(400, f"reset_{state}")
        if not _hashing.acquire(blocking=False):
            return _refused(503, "busy", 1)
        try:
            password = hash_password(body.password)
        finally:
            _hashing.release()
        try:
            account_id, email = catalog.complete_password_reset(body.token, password)
        except ResetUnusable as exc:
            return _refused(400, f"reset_{exc.state}")
    finally:
        attempts.release(client)
    attempts.succeeded("email:" + email)
    return _signed_in_by_password(request, account_id, None)


def _notify_sign_out(request: Request, previous: SignedIn | None) -> None:
    if previous is not None and (extensions := get_extensions()):
        event = SessionTransition(
            installation_id=get_installation_id(request),
            account_id=previous.account_id,
            session_id=previous.session_id,
        )
        for extension in extensions:
            if extension.on_sign_out is not None:
                extension.on_sign_out(event)


@router.post("/sign-out")
def sign_out(request: Request) -> JSONResponse:
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        catalog_for().revoke_session(token)
    _notify_sign_out(request, current_account.get())
    response = JSONResponse({"signed_out": True})
    response.delete_cookie(SESSION_COOKIE, path="/", secure=True, httponly=True)
    return response


@router.post("/invitations/inspect")
async def inspect_invitation(body: InvitationInspect) -> dict[str, str]:
    state = await anyio.to_thread.run_sync(catalog_for().inspect_invitation, body.token)
    return {"state": state}


@router.get("/invitations")
def list_invitations() -> dict[str, object]:
    return {
        "invitations": [
            {
                "id": row.id,
                "owner": row.owner,
                "state": row.state,
                "created_at": _iso(row.created_at),
                "expires_at": _iso(row.expires_at),
            }
            for row in catalog_for().invitations()
        ]
    }


@router.post("/invitations")
def create_invitation(body: InvitationCreate, request: Request) -> dict[str, str]:
    token, invitation = catalog_for().create_invitation(
        ttl_seconds=body.days * 24 * 3600
    )
    base = oidc.public_url() or str(request.base_url).rstrip("/")
    return {
        "id": invitation.id,
        "url": invitation_url(token, base),
        "expires_at": _iso(invitation.expires_at),
    }


@router.delete("/invitations/{invitation_id}")
def revoke_invitation(invitation_id: str) -> dict[str, str]:
    if not catalog_for().revoke_invitation(invitation_id):
        raise HTTPException(status_code=404, detail="Invitation not found")
    return {"revoked": invitation_id}


@router.get("/accounts")
def list_accounts(request: Request) -> dict[str, object]:
    status = getattr(request.app.state, "erase_recovery", None)
    return {
        "accounts": [
            {
                "id": row.id,
                "owner": row.owner,
                "disabled": row.disabled,
                "emails": list(row.emails),
                "created_at": _iso(row.created_at),
                "erase": "interrupted"
                if row.erase_interrupted or row.erase_pending
                else None,
            }
            for row in catalog_for().accounts()
        ],
        **({"erase_recovery": status} if status is not None else {}),
    }


_on_disable: list[Callable[[str], Awaitable[None]]] = []
_on_enable: list[Callable[[str], None]] = []


def on_disable(evict: Callable[[str], Awaitable[None]]) -> Callable[[], None]:
    """Run ``evict`` with each account switched off; returns what removes it."""
    _on_disable.append(evict)
    return lambda: _on_disable.remove(evict)


def on_enable(resume: Callable[[str], None]) -> Callable[[], None]:
    """Run ``resume`` with each account switched back on; returns what removes it."""
    _on_enable.append(resume)
    return lambda: _on_enable.remove(resume)


@router.post("/accounts/{account_id}/disable")
async def disable_account(account_id: str) -> dict[str, str]:
    """Switch an invited account off: every session and call it has ends now."""
    try:
        await anyio.to_thread.run_sync(catalog_for().disable_account, account_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Account not found") from None
    except ValueError:
        raise HTTPException(
            status_code=409, detail="The owner's account cannot be disabled"
        ) from None
    for evict in tuple(_on_disable):
        await evict(account_id)
    return {"disabled": account_id}


@router.post("/accounts/{account_id}/enable")
async def enable_account(account_id: str) -> dict[str, str]:
    """Switch an invited account the owner disabled back on."""
    try:
        await anyio.to_thread.run_sync(catalog_for().enable_account, account_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Account not found") from None
    except ErasePending:
        raise HTTPException(status_code=409, detail="erase_pending") from None
    for resume in tuple(_on_enable):
        resume(account_id)
    return {"enabled": account_id}
