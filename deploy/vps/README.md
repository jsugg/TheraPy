# VPS preparation

This slice supplies an offline configuration gate and a Linux hostwatch unit.
It does not install services or make the development Compose stack safe for public
exposure. Keep personal data on the current host until authentication, encryption
at rest, production port bindings and backup restore have been verified.

Run the gate as the account that owns the deployment's private files, using the
Python environment installed from `uv.lock`:

```sh
.venv/bin/python scripts/validate_vps_config.py --env-file /etc/therapy/vps.env
```

Exit 0 means the local checks passed. Exit 2 rejects configuration. Diagnostics
name settings without printing their values. The environment file must be an
absolute path to an owner-readable, nonempty regular file with no group/other
permissions. It accepts unquoted `NAME=value` assignments and full-line comments.
LF and CRLF line endings are accepted; bare carriage returns are rejected.
Whitespace, quotes, inline `#`, duplicate assignments, expansion, backticks and
backslash escapes are rejected to avoid differences from Compose parsing.
Runtime environment variables take precedence. Use the same effective values for
the gate and deployment. This script does not export them or start Compose.

| Setting | Requirement |
| --- | --- |
| `THERAPY_AUTH` | `required`, using the existing account middleware |
| `THERAPY_GOOGLE_CLIENT_ID` | Nonempty Google OIDC client ID |
| `THERAPY_GOOGLE_CLIENT_SECRET_FILE` | Nonempty UTF-8 secret file, private to its owner |
| `THERAPY_GOOGLE_ISSUER` | If set, `https://accounts.google.com` |
| `THERAPY_PUBLIC_URL` | HTTPS origin matching an exact certificate SAN, with no credentials, query or fragment |
| `THERAPY_TURN_PASSWORD` | Explicit value of at least 32 characters |
| `THERAPY_LLM` | `anthropic` or `openrouter`; VPS prep defaults to hosted inference |
| `ANTHROPIC_API_KEY` / `OPENROUTER_API_KEY` | Nonempty key for the selected provider |
| `THERAPY_DATA_DIR` | Absolute host path; owner-only tree, directories with owner read/write/search, readable regular files |
| `THERAPY_VPS_BACKUP_TARGET` | `ssh://user@host/absolute/path`; cannot name localhost, a loopback/unspecified IP or the public origin host, including abbreviated/octal/hex IPv4, equivalent IPv6 and IPv4-mapped literals |
| `THERAPY_VPS_TLS_CERT_FILE` | Certificate-only PEM chain, currently valid leaf certificate, not writable by group/other; no embedded keys or other material |
| `THERAPY_VPS_TLS_KEY_FILE` | Owner-only unencrypted PEM key matching the certificate |

All checked paths must belong to the validating user. Ancestors must belong to
root or that user, including sticky directories. Symlinks, special files and
non-sticky writable parent directories are rejected. Empty regular files inside
the data tree are allowed, including an empty SQLite WAL. Host path checks do not
verify the container mount mapping.

The three `THERAPY_VPS_*` TLS/backup settings are gate inputs, not application
settings. The backup check validates destination syntax only. It does not resolve
DNS, detect aliases of this host, connect, schedule backups or prove restore. The
TLS check verifies local key matching, dates and exact SAN membership; it does not
verify CA trust, renewal or the externally served certificate. Encryption at rest
and its reboot/unlock procedure remain separate deployment prerequisites.

## Hostwatch service

Install the checkout at `/opt/therapy` with its Python 3.12+ virtual environment
and Docker Compose CLI plugin 2.24.0 or later. Compose supports
`COMPOSE_ENV_FILES` from 2.23.0, and the shipped model also uses optional
`env_file` entries that require 2.24.0. The interpreter must live outside `/home` and
`/root`, which the unit hides. Create a dedicated non-root `therapy` account and
group. Provision a dedicated rootless Docker daemon with its socket at
`/run/therapy-docker/docker.sock`, accessible to that account, and its own service
restart policy. Keep the account out of the rootful Docker group. A rootful Docker
socket would defeat the unit's privilege boundary.

Install `deploy/systemd/therapy-hostwatch.service` only after those prerequisites
are ready. Systemd creates the private `/var/lib/therapy-hostwatch` state directory.
Keep `/opt/therapy` and `/etc/therapy/docker` read-only to the supervisor. Hostwatch
uses `COMPOSE_ENV_FILES=/etc/therapy/vps.env` to read the same file as the VPS
validator. Make that file readable to the `therapy` account. Hostwatch probes
loopback port 8000 and runs `docker compose --project-name therapy restart therapy`
on the dedicated daemon.
The same restart command runs if the daemon initially fails its health check.
Recovery only restarts existing containers and never creates or recreates them
from the checkout's development configuration. Align the production Compose
project and host port with these values.

`--provider rootless-docker` disables OrbStack commands. It cannot repair a hung
Docker daemon; the daemon's own service manager must recover it. Access to the
rootless socket controls that daemon's containers, so dedicate it to this stack.
The existing macOS defaults remain available when the provider option is omitted.

Next, integrate these artifacts with the production Compose overlay and run the
authentication, encrypted-storage, TLS and backup-restore checks on the chosen VPS.
