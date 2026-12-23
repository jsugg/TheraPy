"""The real app, accounts on, behind a real socket in this process.

For browser tests that need the server's own answers: sign-in, the lock and its clock,
WebAuthn checks. The lifespan stays off, so no model or worker starts.
"""

from __future__ import annotations

import ipaddress
import socket
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from threading import Thread

import pytest
import uvicorn
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from tests.utils.accounts_mode import accounts_required
from therapy.accounts.catalog import Catalog, catalog_for
from therapy.accounts.unlock import hash_password
from therapy.memory.store import MemoryStore

EMAIL = "person@example.test"
PASSWORD = "a long enough password"


class Clock:
    """The server's clock, ahead of the real one by what a test adds."""

    ahead = 0.0

    def __call__(self) -> float:
        return time.time() + self.ahead


@dataclass
class ServedApp:
    url: str
    account_id: str
    catalog: Catalog
    clock: Clock

    def registrations(self) -> int:
        return self.catalog.unlock_methods(self.account_id)[1]

    def has_pin(self) -> bool:
        return self.catalog.unlock_methods(self.account_id)[0]


def _certificate(directory: Path) -> tuple[Path, Path]:
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.now(UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(
            x509.SubjectAlternativeName(
                [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
            ),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    key_file, certificate_file = directory / "key.pem", directory / "certificate.pem"
    key_file.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    certificate_file.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    return key_file, certificate_file


@contextmanager
def served_app(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, *, tls: Path | None = None
) -> Generator[ServedApp]:
    """Serve one account on ``localhost``; ``tls`` is where a browser that wants HTTPS gets its key."""
    from therapy.server import app as app_mod

    clock = Clock()
    catalog = catalog_for(data_dir)
    monkeypatch.setattr(catalog, "_now", clock)
    invitation, _ = catalog.create_invitation(ttl_seconds=3600)
    account_id = catalog.register_with_password(EMAIL, hash_password(PASSWORD), invitation=invitation)
    account_root = catalog.account_root(account_id)
    assert account_root is not None
    MemoryStore(account_root).set_profile(name="Ana", birthday=date(1990, 5, 17))
    key, certificate = _certificate(tls) if tls is not None else (None, None)
    with accounts_required(monkeypatch), socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        server = uvicorn.Server(
            uvicorn.Config(
                app_mod.app, lifespan="off", log_level="warning",
                ssl_keyfile=key, ssl_certfile=certificate,
            )
        )
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        while not server.started:
            assert thread.is_alive(), "the server did not start"
            time.sleep(0.02)
        scheme = "https" if tls is not None else "http"
        try:
            yield ServedApp(f"{scheme}://localhost:{listener.getsockname()[1]}", account_id, catalog, clock)
        finally:
            server.should_exit = True
            thread.join(10)
            app_mod.app.openapi_schema = None
