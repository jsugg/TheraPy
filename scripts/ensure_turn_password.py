"""Provision TURN credentials and check the Compose model before startup."""

import fcntl
import json
import os
import secrets
import stat
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import cast

PASSWORD = "THERAPY_TURN_PASSWORD"
PUBLIC_PASSWORD = "therapy-local"
RELAYS = ("turn", "turn2")
ENV_CHECK = """services:
  check:
    image: scratch
    environment:
      THERAPY_TURN_PASSWORD: ${THERAPY_TURN_PASSWORD:-}
      COMPOSE_FILE: ${COMPOSE_FILE:-}
      COMPOSE_PATH_SEPARATOR: ${COMPOSE_PATH_SEPARATOR:-}
"""


def dotenv_config(
    compose: list[str], *, environment: Mapping[str, str] | None = None, cwd: Path | None = None
) -> tuple[list[str], tuple[Path, ...]]:
    env = os.environ if environment is None else environment
    base = Path() if cwd is None else cwd.absolute()
    directory = Path.cwd() if cwd is None else base
    options: dict[str, list[str]] = {"--env-file": [], "--file": [], "--project-directory": []}
    parser: list[str] = []
    args = iter(compose)
    for arg in args:
        name, _, value = arg.partition("=")
        if name == "-f" or (arg.startswith("-f") and not arg.startswith("--")):
            name, value = "--file", arg[2:].removeprefix("=")
        if name in options:
            options[name].append(value or next(args))
        else:
            parser.append(arg)

    env_files = options["--env-file"]
    if not env_files and (configured := env.get("COMPOSE_ENV_FILES")):
        env_files = configured.split(",")
    if env_files:
        return parser, tuple(base / file for file in env_files)
    if env.get("COMPOSE_DISABLE_ENV_FILE", "").casefold() in {"1", "t", "true"}:
        return parser, ()
    if options["--project-directory"]:
        project = base / options["--project-directory"][-1]
    elif options["--file"]:
        project = (base / options["--file"][0]).parent
    else:
        primary = directory / ".env"
        selection = dict(env)
        dotenv = primary.read_bytes() if primary.is_file() else b""
        if b"COMPOSE_FILE" in dotenv or b"COMPOSE_PATH_SEPARATOR" in dotenv:
            selection = read_dotenv(parser, (primary,), environment=env, cwd=cwd)
        if model := selection.get("COMPOSE_FILE"):
            separator = selection.get("COMPOSE_PATH_SEPARATOR") or os.pathsep
            secondary = (directory / model.split(separator, 1)[0]).parent / ".env"
            if secondary != primary and secondary.is_file():
                return parser, (secondary, primary)
        return parser, (primary,)
    return parser, (project / ".env",)


def read_dotenv(
    compose: list[str], files: tuple[Path, ...], *,
    environment: Mapping[str, str] | None = None, cwd: Path | None = None,
) -> dict[str, str]:
    env = dict(os.environ if environment is None else environment)
    for key in (PASSWORD, "COMPOSE_ENV_FILES", "COMPOSE_DISABLE_ENV_FILE"):
        env.pop(key, None)
    flags = [arg for file in files if file.is_file() for arg in ("--env-file", str(file))]
    if not flags:
        return env
    result = subprocess.run(
        [*compose, *flags, "-f", "-", "config", "--format", "json"],
        input=ENV_CHECK,
        cwd=cwd,
        text=True,
        capture_output=True,
        check=True,
        env=env,
    )
    return json.loads(result.stdout)["services"]["check"]["environment"]


def has_password(compose: list[str], files: tuple[Path, ...]) -> bool:
    return bool(read_dotenv(compose, files).get(PASSWORD))


def ensure_password(compose: list[str], files: tuple[Path, ...] = (Path(".env"),)) -> None:
    if not files:
        return
    target = files[-1].resolve()
    if has_password(compose, files):
        for path in files:
            if path.is_file() and path.stat().st_mode & 0o044:
                print(f"Warning: TURN dotenv {str(path)!r} is group- or world-readable.", file=sys.stderr)
                break
        return

    exists = target.exists()
    original = target.read_bytes() if exists else b""
    mode = stat.S_IMODE(target.stat().st_mode) if exists else 0o600
    separator = b"\n" if original and not original.endswith(b"\n") else b""
    if exists:
        target.chmod(0o600)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".env.turn-", delete=False) as temp:
            temp_path = Path(temp.name)
            os.fchmod(temp.fileno(), 0o600)
            temp.write(original + separator + f"{PASSWORD}={secrets.token_hex(16)}\n".encode())
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp_path, target)
    except OSError:
        if exists:
            target.chmod(mode)
        raise
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


class InvalidCredential(ValueError):
    """A value-free reason to refuse to start or restart the stack."""


class CredentialCheckUnavailable(ValueError):
    """A query failed or its response could not establish credential evidence."""


def string_list(value: object) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in cast("list[object]", value)):
        raise CredentialCheckUnavailable
    return cast("list[str]", value)


def validated_password(compose: list[str], service: str, env: dict[str, str]) -> str:
    try:
        result = subprocess.run(
            [*compose, "config", "--format", "json"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        services = json.loads(result.stdout)["services"]
        credentials: dict[str, str | None] = {}
        relay_users: dict[str, list[str]] = {}
        for name in (service, *RELAYS):
            config = services[name]
            environment = config.get("environment")
            if environment is not None and not isinstance(environment, dict):
                raise CredentialCheckUnavailable
            variables = cast("dict[object, object]", environment) if environment is not None else {}
            value = variables.get(PASSWORD)
            if value is not None and not isinstance(value, str):
                raise CredentialCheckUnavailable
            credentials[name] = value
            if name in RELAYS:
                command = string_list(config.get("command"))
                relay_users[name] = [arg for arg in command if arg.startswith("--user=")]
    except subprocess.CalledProcessError as exc:
        if f"required variable {PASSWORD} is missing" in (exc.stderr or ""):
            raise InvalidCredential("The TURN credential is missing from the Compose model.") from None
        raise CredentialCheckUnavailable from None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise CredentialCheckUnavailable from None

    password = credentials[service]
    if not password:
        raise InvalidCredential("The app's TURN credential is missing from the Compose model.")
    if password == PUBLIC_PASSWORD:
        raise InvalidCredential("The Compose model uses the public sample TURN credential.")
    for relay in RELAYS:
        relay_password = credentials[relay]
        users = relay_users[relay]
        if not relay_password:
            raise InvalidCredential(f"The TURN credential for {relay} is missing from the Compose model.")
        if relay_password == PUBLIC_PASSWORD or users == [f"--user=therapy:{PUBLIC_PASSWORD}"]:
            raise InvalidCredential(f"The Compose model for {relay} uses the public sample TURN credential.")
        if relay_password != password or users != [f"--user=therapy:{password}"]:
            raise InvalidCredential(f"The Compose model for {relay} disagrees with the app's TURN credential.")
    return password


def validate_existing_containers(
    compose: list[str], service: str, password: str, env: dict[str, str]
) -> None:
    try:
        app = subprocess.run(
            [*compose, "ps", "--all", "--quiet", service],
            capture_output=True, text=True, check=True, env=env,
        )
        relays = subprocess.run(
            [*compose, "ps", "--status", "running", "--quiet", *RELAYS],
            capture_output=True, text=True, check=True, env=env,
        )
        containers = list(dict.fromkeys(app.stdout.split() + relays.stdout.split()))
        if not containers:
            return
        inspected = subprocess.run(
            ["docker", "inspect", "--format", "{{json .Config.Env}}", *containers],
            capture_output=True, text=True, check=True, env=env,
        )
        settings = inspected.stdout.splitlines()
        if len(settings) != len(containers):
            raise CredentialCheckUnavailable
        credentials: list[str] = []
        for setting in settings:
            parsed: object = json.loads(setting)
            variables = [] if parsed is None else string_list(parsed)
            entries: dict[str, str] = {}
            for variable in variables:
                name, separator, value = variable.partition("=")
                if not name or not separator or name in entries:
                    raise CredentialCheckUnavailable
                entries[name] = value
            credentials.append(entries.get(PASSWORD, ""))
    except (OSError, subprocess.CalledProcessError, ValueError, TypeError, AttributeError):
        raise CredentialCheckUnavailable from None

    for credential in credentials:
        if not credential:
            raise InvalidCredential("An existing container is missing its TURN credential.")
        if credential == PUBLIC_PASSWORD:
            raise InvalidCredential("An existing container uses the public sample TURN credential.")
        if credential != password.replace("$$", "$"):
            raise InvalidCredential("An existing container's TURN credential disagrees with the Compose model.")


def run_redacted(command: list[str], env: dict[str, str], password: str | None) -> int:
    result = subprocess.run(command, capture_output=True, check=False, env=env)
    # With no verified credential, do not replay diagnostics that could contain it.
    if password:
        credentials = (os.fsencode(password), os.fsencode(password.replace("$$", "$")))
        for stream, output in ((sys.stdout, result.stdout), (sys.stderr, result.stderr)):
            if output:
                for credential in credentials:
                    output = output.replace(credential, b"***")
                stream.write(output.decode("utf-8", errors="replace"))
    return result.returncode if result.returncode >= 0 else 128 - result.returncode


def recover_existing(compose: list[str], service: str, env: dict[str, str]) -> int:
    password = None
    try:
        password = validated_password(compose, service, env)
        validate_existing_containers(compose, service, password, env)
    except CredentialCheckUnavailable:
        print("The TURN credential check could not run. Attempting the app restart.", file=sys.stderr)
        try:
            return run_redacted([*compose, "restart", service], env, password)
        except OSError as exc:
            return 127 if isinstance(exc, FileNotFoundError) else 1
    return run_redacted([*compose, "restart", service], env, password)


def main() -> int:
    action, service, *compose = sys.argv[1:]
    description = "the Compose dotenv configuration"
    env = os.environ.copy()
    if not env.get(PASSWORD):
        env.pop(PASSWORD, None)
    try:
        # VPS recovery restarts only the existing app. Its service may have a read-only
        # checkout, and restarting a container cannot change the credentials it received.
        if action == "recover-existing":
            return recover_existing(compose, service, env)

        parser, files = dotenv_config(compose)
        description = ", ".join(repr(str(file)) for file in files) or "no dotenv file (COMPOSE_DISABLE_ENV_FILE)"
        target = (files[-1] if files else Path(".env")).resolve()
        lock = target.with_name(f".env.turn-lock.{target.name}")
        with lock.open("a") as locked:
            fcntl.flock(locked, fcntl.LOCK_EX)
            ensure_password(parser, files)
            password = validated_password(compose, service, env)

            if action == "rebuild":
                status = run_redacted([*compose, "build", "--no-cache", service], env, password)
                if status:
                    return status
            flags = {
                "up": ["--build"],
                "rebuild": ["--no-build"],
                "restart": ["--no-build", "--force-recreate"],
                "recover": ["--no-build"],
            }[action]
            return run_redacted([*compose, "up", "-d", *flags, service, *RELAYS], env, password)
    except InvalidCredential as exc:
        print(f"Refusing to start TURN. {exc} Check {PASSWORD} in {description}.", file=sys.stderr)
        return 1
    except (OSError, subprocess.CalledProcessError, StopIteration, ValueError, KeyError, TypeError):
        print(f"Could not prepare or start Compose with {description}.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
