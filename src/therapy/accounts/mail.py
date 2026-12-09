"""Password-reset email, sent over SMTP with TLS.

Configured from the environment: ``THERAPY_SMTP_HOST`` (default
``smtp.gmail.com``), ``THERAPY_SMTP_PORT`` (587 upgrades with STARTTLS; 465
connects over TLS), ``THERAPY_SMTP_USER``, ``THERAPY_SMTP_PASSWORD_FILE`` (a
file holding the password, read for each send) and ``THERAPY_SMTP_FROM``
(default: the user). Links need ``THERAPY_PUBLIC_URL`` too.
"""

from __future__ import annotations

import logging
import os
import smtplib
import ssl
from dataclasses import dataclass
from email.message import EmailMessage
from pathlib import Path
from typing import Final

from therapy.accounts import oidc

DEFAULT_HOST: Final = "smtp.gmail.com"
DEFAULT_PORT: Final = 587
TLS_PORT: Final = 465
TIMEOUT_SECONDS: Final = 15

logger = logging.getLogger(__name__)

_RESET: Final = {
    "en": (
        "Reset your TheraPy password",
        "Someone asked to reset the password of your TheraPy account.\n\n"
        "To choose a new password, open this link:\n\n{link}\n\n"
        "The link works once and expires in 30 minutes.\n"
        "If you did not ask for this, ignore this email; your password stays as it is.\n",
    ),
    "es": (
        "Restablece tu contraseña de TheraPy",
        "Alguien pidió restablecer la contraseña de tu cuenta de TheraPy.\n\n"
        "Para elegir una contraseña nueva, abre este enlace:\n\n{link}\n\n"
        "El enlace sirve una sola vez y caduca en 30 minutos.\n"
        "Si no lo pediste tú, ignora este correo; tu contraseña no cambia.\n",
    ),
    "pt": (
        "Redefina sua senha do TheraPy",
        "Alguém pediu para redefinir a senha da sua conta do TheraPy.\n\n"
        "Para escolher uma nova senha, abra este link:\n\n{link}\n\n"
        "O link funciona uma vez e expira em 30 minutos.\n"
        "Se não foi você, ignore este e-mail; sua senha continua a mesma.\n",
    ),
}


@dataclass(frozen=True, slots=True)
class SmtpSettings:
    host: str
    port: int
    user: str
    password_file: Path
    sender: str


def _password(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return ""


def settings() -> SmtpSettings | None:
    """The SMTP settings, or ``None`` until every one needed is present."""
    user = os.getenv("THERAPY_SMTP_USER", "").strip()
    password_file = os.getenv("THERAPY_SMTP_PASSWORD_FILE", "").strip()
    if not user or not password_file or oidc.public_url() is None:
        return None
    path = Path(password_file)
    if not _password(path):
        return None
    try:
        port = int(os.getenv("THERAPY_SMTP_PORT", "").strip() or DEFAULT_PORT)
    except ValueError:
        return None
    return SmtpSettings(
        host=os.getenv("THERAPY_SMTP_HOST", "").strip() or DEFAULT_HOST,
        port=port,
        user=user,
        password_file=path,
        sender=os.getenv("THERAPY_SMTP_FROM", "").strip() or user,
    )


def mail_configured() -> bool:
    return settings() is not None


def reset_message(sender: str, to: str, link: str, lang: str) -> EmailMessage:
    subject, body = _RESET.get(lang, _RESET["en"])
    message = EmailMessage()
    message["From"] = sender
    message["To"] = to
    message["Subject"] = subject
    message.set_content(body.format(link=link))
    return message


def deliver(config: SmtpSettings, message: EmailMessage) -> None:
    """Send ``message``; the password is sent only after TLS is up."""
    context = ssl.create_default_context()
    password = _password(config.password_file)
    if config.port == TLS_PORT:
        with smtplib.SMTP_SSL(
            config.host, config.port, timeout=TIMEOUT_SECONDS, context=context
        ) as smtp:
            smtp.login(config.user, password)
            smtp.send_message(message)
        return
    with smtplib.SMTP(config.host, config.port, timeout=TIMEOUT_SECONDS) as smtp:
        smtp.starttls(context=context)
        smtp.login(config.user, password)
        smtp.send_message(message)


def send_reset_link(to: str, link: str, lang: str) -> bool:
    """Email the reset link; a failure is logged by kind only, never with the link."""
    config = settings()
    if config is None:
        logger.warning("password reset email not sent: SMTP is not configured")
        return False
    try:
        deliver(config, reset_message(config.sender, to, link, lang))
    except (OSError, smtplib.SMTPException) as error:
        logger.warning("password reset email not sent: %s", type(error).__name__)
        return False
    return True
