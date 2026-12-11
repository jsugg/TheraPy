from __future__ import annotations

import configparser
import datetime as dt
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

ROOT = Path(__file__).resolve().parents[3]
VALIDATOR = ROOT / "scripts/validate_vps_config.py"


@pytest.fixture
def config(tmp_path: Path) -> dict[str, str]:
    secret = tmp_path / "oauth-secret"
    secret.write_text("synthetic-oauth-secret")
    secret.chmod(0o600)
    data = tmp_path / "data"
    data.mkdir(mode=0o700)
    (data / "audio.wav").write_bytes(b"synthetic")
    (data / "audio.wav").chmod(0o600)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "therapy.example")])
    now = dt.datetime.now(dt.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(days=1))
        .not_valid_after(now + dt.timedelta(days=30))
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName("therapy.example")]), False
        )
        .sign(key, hashes.SHA256())
    )
    cert_path = tmp_path / "tls.crt"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    cert_path.chmod(0o644)
    key_path = tmp_path / "tls.key"
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    key_path.chmod(0o600)
    return {
        "THERAPY_AUTH": "required",
        "THERAPY_PUBLIC_URL": "https://therapy.example",
        "THERAPY_GOOGLE_CLIENT_ID": "synthetic-client-id",
        "THERAPY_GOOGLE_CLIENT_SECRET_FILE": str(secret),
        "THERAPY_TURN_PASSWORD": "synthetic-turn-password-with-32-chars",
        "THERAPY_LLM": "anthropic",
        "ANTHROPIC_API_KEY": "synthetic-provider-key",
        "THERAPY_DATA_DIR": str(data),
        "THERAPY_VPS_BACKUP_TARGET": "ssh://backup@backup.example/srv/therapy",
        "THERAPY_VPS_TLS_CERT_FILE": str(cert_path),
        "THERAPY_VPS_TLS_KEY_FILE": str(key_path),
    }


def validate(
    config: dict[str, str],
    tmp_path: Path,
    mode: int = 0o600,
    *,
    line_ending: str = "\n",
) -> subprocess.CompletedProcess[str]:
    env_file = tmp_path / "vps.env"
    env_file.write_bytes(
        "".join(f"{key}={value}{line_ending}" for key, value in config.items()).encode(
            "utf-8"
        )
    )
    env_file.chmod(mode)
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("THERAPY_", "ANTHROPIC_", "OPENROUTER_"))
    }
    return subprocess.run(
        [sys.executable, str(VALIDATOR), "--env-file", str(env_file)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_valid_vps_config_passes(config: dict[str, str], tmp_path: Path) -> None:
    result = validate(config, tmp_path)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "name",
    [
        "THERAPY_AUTH",
        "THERAPY_PUBLIC_URL",
        "THERAPY_GOOGLE_CLIENT_ID",
        "THERAPY_GOOGLE_CLIENT_SECRET_FILE",
        "THERAPY_TURN_PASSWORD",
        "THERAPY_LLM",
        "ANTHROPIC_API_KEY",
        "THERAPY_DATA_DIR",
        "THERAPY_VPS_BACKUP_TARGET",
        "THERAPY_VPS_TLS_CERT_FILE",
        "THERAPY_VPS_TLS_KEY_FILE",
    ],
)
def test_missing_required_setting_fails_closed(
    config: dict[str, str], tmp_path: Path, name: str
) -> None:
    del config[name]
    result = validate(config, tmp_path)
    assert result.returncode == 2
    assert name in result.stderr


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("THERAPY_AUTH", "legacy"),
        ("THERAPY_PUBLIC_URL", "http://therapy.example"),
        ("THERAPY_PUBLIC_URL", "https://user:password@therapy.example"),
        ("THERAPY_PUBLIC_URL", "https://therapy.example/other"),
        ("THERAPY_PUBLIC_URL", "https://wrong.example"),
        ("THERAPY_TURN_PASSWORD", "therapy-local"),
        ("THERAPY_LLM", "unknown"),
        ("THERAPY_VPS_BACKUP_TARGET", "/srv/local-copy"),
        ("THERAPY_VPS_BACKUP_TARGET", "ssh://backup@therapy.example/srv/backup"),
        ("THERAPY_VPS_BACKUP_TARGET", "ssh://backup@127.0.0.1/srv/backup"),
        ("THERAPY_VPS_BACKUP_TARGET", "ssh://backup@localhost/srv/backup"),
        ("THERAPY_VPS_BACKUP_TARGET", "ssh://user:password@backup.example/srv/backup"),
    ],
)
def test_unsafe_settings_fail_closed(
    config: dict[str, str], tmp_path: Path, name: str, value: str
) -> None:
    config[name] = value
    result = validate(config, tmp_path)
    assert result.returncode == 2
    assert name in result.stderr


@pytest.mark.parametrize(
    "name",
    [
        "THERAPY_GOOGLE_CLIENT_SECRET_FILE",
        "THERAPY_VPS_TLS_KEY_FILE",
        "THERAPY_DATA_DIR",
    ],
)
@pytest.mark.parametrize("mode", [0o644, 0o660, 0o777])
def test_exposed_private_paths_fail_closed(
    config: dict[str, str], tmp_path: Path, name: str, mode: int
) -> None:
    Path(config[name]).chmod(mode)
    result = validate(config, tmp_path)
    assert result.returncode == 2
    assert name in result.stderr


def test_exposed_nested_data_fails_closed(
    config: dict[str, str], tmp_path: Path
) -> None:
    Path(config["THERAPY_DATA_DIR"], "audio.wav").chmod(0o644)
    result = validate(config, tmp_path)
    assert result.returncode == 2
    assert "THERAPY_DATA_DIR" in result.stderr


@pytest.mark.parametrize(
    "name",
    [
        "THERAPY_GOOGLE_CLIENT_SECRET_FILE",
        "THERAPY_VPS_TLS_KEY_FILE",
        "THERAPY_VPS_TLS_CERT_FILE",
        "THERAPY_DATA_DIR",
    ],
)
def test_missing_paths_fail_closed(
    config: dict[str, str], tmp_path: Path, name: str
) -> None:
    config[name] = str(tmp_path / "missing")
    result = validate(config, tmp_path)
    assert result.returncode == 2
    assert name in result.stderr


@pytest.mark.parametrize(
    "name",
    [
        "THERAPY_GOOGLE_CLIENT_SECRET_FILE",
        "THERAPY_VPS_TLS_KEY_FILE",
        "THERAPY_VPS_TLS_CERT_FILE",
    ],
)
def test_empty_files_fail_closed(
    config: dict[str, str], tmp_path: Path, name: str
) -> None:
    Path(config[name]).write_text("")
    result = validate(config, tmp_path)
    assert result.returncode == 2
    assert name in result.stderr


def test_symlinked_data_fails_closed(config: dict[str, str], tmp_path: Path) -> None:
    Path(config["THERAPY_DATA_DIR"], "link").symlink_to(tmp_path)
    result = validate(config, tmp_path)
    assert result.returncode == 2
    assert "THERAPY_DATA_DIR" in result.stderr


def test_environment_file_must_be_private(
    config: dict[str, str], tmp_path: Path
) -> None:
    result = validate(config, tmp_path, 0o644)
    assert result.returncode == 2
    assert "env-file" in result.stderr


def test_invalid_tls_pair_fails_closed(config: dict[str, str], tmp_path: Path) -> None:
    Path(config["THERAPY_VPS_TLS_KEY_FILE"]).write_text("invalid-private-key")
    result = validate(config, tmp_path)
    assert result.returncode == 2
    assert "THERAPY_VPS_TLS_KEY_FILE" in result.stderr


def test_validator_does_not_echo_secret_values(
    config: dict[str, str], tmp_path: Path
) -> None:
    config["THERAPY_AUTH"] = "synthetic-secret-never-log"
    result = validate(config, tmp_path)
    assert result.returncode == 2
    assert "synthetic-secret-never-log" not in result.stdout + result.stderr


def test_hostwatch_unit_is_hardened() -> None:
    path = ROOT / "deploy/systemd/therapy-hostwatch.service"
    assert path.is_file(), "missing hostwatch systemd unit"
    unit = configparser.ConfigParser(interpolation=None, strict=False)
    unit.read(path)
    service = unit["Service"]
    for name, value in {
        "User": "therapy",
        "Group": "therapy",
        "NoNewPrivileges": "yes",
        "ProtectSystem": "strict",
        "ProtectHome": "yes",
        "PrivateTmp": "yes",
        "PrivateDevices": "yes",
        "ProtectKernelTunables": "yes",
        "ProtectKernelModules": "yes",
        "ProtectControlGroups": "yes",
        "RestrictSUIDSGID": "yes",
        "CapabilityBoundingSet": "",
        "AmbientCapabilities": "",
        "UMask": "0077",
        "MemoryMax": "128M",
        "Restart": "on-failure",
        "RestartSec": "15s",
        "StateDirectory": "therapy-hostwatch",
        "StateDirectoryMode": "0700",
        "ReadWritePaths": "/var/lib/therapy-hostwatch",
        "WorkingDirectory": "/opt/therapy",
        "TasksMax": "32",
    }.items():
        assert service[name] == value, name
    assert "--provider rootless-docker" in service["ExecStart"]
    assert "--notify none" in service["ExecStart"]
    assert "sudo" not in path.read_text()
    assert service.get("SupplementaryGroups", "") == ""
    assert (
        "Environment=DOCKER_HOST=unix:///run/therapy-docker/docker.sock"
        in path.read_text()
    )
    assert unit["Unit"]["StartLimitIntervalSec"] == "300"
    assert unit["Unit"]["StartLimitBurst"] == "5"


def test_rootless_hostwatch_uses_compose_without_macos_commands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts.hostwatch import StackWatch, main

    watchers: list[StackWatch] = []

    def capture(watcher: StackWatch) -> None:
        watchers.append(watcher)

    monkeypatch.setattr(StackWatch, "watch_forever", capture)
    try:
        result = main(["--provider", "rootless-docker", "--notify", "none"])
    except SystemExit:
        pytest.fail("hostwatch has no rootless-docker provider")
    assert result == 0
    assert len(watchers) == 1
    assert watchers[0].provider_restart_cmds == []
    assert watchers[0].container_cmd == [
        sys.executable,
        str(ROOT / "scripts/ensure_turn_password.py"),
        "recover-existing",
        "therapy",
        "docker",
        "compose",
        "--project-name",
        "therapy",
    ]
    assert watchers[0].post_restart_cmd == watchers[0].container_cmd


def test_empty_private_data_files_are_valid(
    config: dict[str, str], tmp_path: Path
) -> None:
    empty = Path(config["THERAPY_DATA_DIR"], "database.sqlite3-wal")
    empty.touch(mode=0o600)
    result = validate(config, tmp_path)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "issuer", ["http://accounts.google.com", "https://untrusted.example"]
)
def test_untrusted_oidc_issuer_is_rejected(
    config: dict[str, str], tmp_path: Path, issuer: str
) -> None:
    config["THERAPY_GOOGLE_ISSUER"] = issuer
    result = validate(config, tmp_path)
    assert result.returncode == 2
    assert "THERAPY_GOOGLE_ISSUER" in result.stderr


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("THERAPY_PUBLIC_URL", "https://therapy.example:invalid"),
        ("THERAPY_VPS_BACKUP_TARGET", "ssh://backup@backup.example:invalid/srv/backup"),
        ("THERAPY_VPS_BACKUP_TARGET", "ssh://backup@therapy.example./srv/backup"),
        ("THERAPY_VPS_BACKUP_TARGET", "ssh://backup@localhost./srv/backup"),
    ],
)
def test_malformed_or_local_urls_are_rejected(
    config: dict[str, str], tmp_path: Path, name: str, value: str
) -> None:
    config[name] = value
    result = validate(config, tmp_path)
    assert result.returncode == 2
    assert name in result.stderr


@pytest.mark.parametrize(
    "name",
    [
        "THERAPY_GOOGLE_CLIENT_SECRET_FILE",
        "THERAPY_VPS_TLS_KEY_FILE",
        "THERAPY_DATA_DIR",
    ],
)
def test_symlinked_private_paths_fail_closed(
    config: dict[str, str], tmp_path: Path, name: str
) -> None:
    link = tmp_path / "symlink"
    link.symlink_to(config[name], target_is_directory=name == "THERAPY_DATA_DIR")
    config[name] = str(link)
    result = validate(config, tmp_path)
    assert result.returncode == 2
    assert name in result.stderr


def test_writable_parent_fails_closed(config: dict[str, str], tmp_path: Path) -> None:
    tmp_path.chmod(0o777)
    try:
        result = validate(config, tmp_path)
        assert result.returncode == 2
        assert "env-file" in result.stderr
    finally:
        tmp_path.chmod(0o700)


@pytest.mark.parametrize(
    "line",
    [
        "not-an-assignment",
        "THERAPY_AUTH=required\nTHERAPY_AUTH=legacy",
        "THERAPY_AUTH=$(id)",
        "THERAPY_AUTH='unterminated",
    ],
)
def test_malformed_environment_file_fails_closed(tmp_path: Path, line: str) -> None:
    path = tmp_path / "bad.env"
    path.write_text(line)
    path.chmod(0o600)
    result = subprocess.run(
        [sys.executable, str(VALIDATOR), "--env-file", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "env-file" in result.stderr


@pytest.mark.parametrize("case", ["expired", "future", "missing-san", "wrong-key"])
def test_tls_certificate_checks_fail_closed(
    config: dict[str, str], tmp_path: Path, case: str
) -> None:
    key = serialization.load_pem_private_key(
        Path(config["THERAPY_VPS_TLS_KEY_FILE"]).read_bytes(), password=None
    )
    assert isinstance(key, rsa.RSAPrivateKey)
    now = dt.datetime.now(dt.UTC)
    before = now - dt.timedelta(days=30)
    after = now + dt.timedelta(days=30)
    if case == "expired":
        after = now - dt.timedelta(days=1)
    if case == "future":
        before = now + dt.timedelta(days=1)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "therapy.example")])
    builder = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(before)
        .not_valid_after(after)
    )
    if case != "missing-san":
        builder = builder.add_extension(
            x509.SubjectAlternativeName([x509.DNSName("therapy.example")]), False
        )
    cert = builder.sign(key, hashes.SHA256())
    Path(config["THERAPY_VPS_TLS_CERT_FILE"]).write_bytes(
        cert.public_bytes(serialization.Encoding.PEM)
    )
    if case == "wrong-key":
        other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        Path(config["THERAPY_VPS_TLS_KEY_FILE"]).write_bytes(
            other.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
    result = validate(config, tmp_path)
    assert result.returncode == 2
    assert "THERAPY_VPS_TLS_" in result.stderr


def test_openrouter_config_passes(config: dict[str, str], tmp_path: Path) -> None:
    config["THERAPY_LLM"] = "openrouter"
    del config["ANTHROPIC_API_KEY"]
    config["OPENROUTER_API_KEY"] = "synthetic-provider-key"
    result = validate(config, tmp_path)
    assert result.returncode == 0, result.stderr


def test_runtime_environment_overrides_file(
    config: dict[str, str], tmp_path: Path
) -> None:
    validate(config, tmp_path)
    result = subprocess.run(
        [sys.executable, str(VALIDATOR), "--env-file", str(tmp_path / "vps.env")],
        env={**os.environ, "THERAPY_AUTH": "legacy"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "THERAPY_AUTH" in result.stderr


@pytest.mark.parametrize(
    "name",
    [
        "THERAPY_GOOGLE_CLIENT_SECRET_FILE",
        "THERAPY_VPS_TLS_KEY_FILE",
        "THERAPY_DATA_DIR",
    ],
)
def test_relative_paths_fail_closed(
    config: dict[str, str], tmp_path: Path, name: str
) -> None:
    config[name] = "relative/path"
    result = validate(config, tmp_path)
    assert result.returncode == 2
    assert name in result.stderr


def test_wrong_owner_fails_closed(
    config: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.validate_vps_config import InvalidConfig
    from scripts.validate_vps_config import validate as validate_config

    uid = os.geteuid()
    monkeypatch.setattr(os, "geteuid", lambda: uid + 1)
    with pytest.raises(InvalidConfig, match="THERAPY_GOOGLE_CLIENT_SECRET_FILE"):
        validate_config(config)


def test_backup_cannot_target_public_origin_ip(
    config: dict[str, str], tmp_path: Path
) -> None:
    config["THERAPY_PUBLIC_URL"] = "https://203.0.113.10"
    config["THERAPY_VPS_BACKUP_TARGET"] = "ssh://backup@203.0.113.10/srv/backup"
    result = validate(config, tmp_path)
    assert result.returncode == 2
    assert "THERAPY_VPS_BACKUP_TARGET" in result.stderr


@pytest.mark.parametrize("setting", ["THERAPY_AUTH", "VPS_LABEL"])
def test_r130_rejects_ambiguous_compose_hash_values(
    config: dict[str, str], tmp_path: Path, setting: str
) -> None:
    config[setting] = "required#legacy" if setting == "THERAPY_AUTH" else "alpha#beta"
    result = validate(config, tmp_path)
    assert result.returncode == 2
    assert "env-file" in result.stderr


@pytest.mark.parametrize(
    "value",
    [
        "'req'uired",
        '"req"uired',
        "required # comment",
        "required\u0085#legacy",
        "required\u2028#legacy",
    ],
)
def test_r130_rejects_shell_tokenization_in_auth(
    config: dict[str, str], tmp_path: Path, value: str
) -> None:
    config["THERAPY_AUTH"] = value
    result = validate(config, tmp_path)
    assert result.returncode == 2
    assert "env-file" in result.stderr


def test_r130_rootless_daemon_failure_never_recreates_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts.hostwatch import StackWatch, main

    watchers: list[StackWatch] = []

    def capture(watcher: StackWatch) -> None:
        watchers.append(watcher)

    monkeypatch.setattr(StackWatch, "watch_forever", capture)
    assert main(["--provider", "rootless-docker"]) == 0
    watcher = watchers[0]
    calls: list[tuple[list[str], float]] = []

    def record(command: list[str], timeout: float) -> bool:
        calls.append((command, timeout))
        return command != watcher.daemon_check_cmd

    watcher.runner = record
    assert watcher.recover() == "provider"
    assert calls == [
        (watcher.daemon_check_cmd, 15),
        (
            [
                sys.executable,
                str(ROOT / "scripts/ensure_turn_password.py"),
                "recover-existing",
                "therapy",
                "docker",
                "compose",
                "--project-name",
                "therapy",
            ],
            300,
        ),
    ]


@pytest.mark.parametrize("mode", [0o755, 0o1777])
def test_r130_rejects_foreign_owned_parent(
    config: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: int
) -> None:
    from scripts.validate_vps_config import InvalidConfig
    from scripts.validate_vps_config import validate as validate_config

    original_lstat = Path.lstat

    def foreign_parent(path: Path) -> os.stat_result:
        info = original_lstat(path)
        if path == tmp_path:
            fields = list(info)
            fields[0] = stat.S_IFDIR | mode
            fields[4] = os.geteuid() + 1
            return os.stat_result(fields)
        return info

    monkeypatch.setattr(Path, "lstat", foreign_parent)
    with pytest.raises(InvalidConfig, match="THERAPY_GOOGLE_CLIENT_SECRET_FILE"):
        validate_config(config)


def test_r130_accepts_root_owned_sticky_parent(
    config: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.validate_vps_config import validate as validate_config

    original_lstat = Path.lstat

    def trusted_parent(path: Path) -> os.stat_result:
        info = original_lstat(path)
        if path == tmp_path:
            fields = list(info)
            fields[0] = stat.S_IFDIR | 0o1777
            fields[4] = 0
            return os.stat_result(fields)
        return info

    monkeypatch.setattr(Path, "lstat", trusted_parent)
    validate_config(config)


@pytest.mark.parametrize(
    ("origin", "backup"),
    [
        ("[2001:db8::42]", "[2001:0db8:0000:0000:0000:0000:0000:0042]"),
        ("203.0.113.10", "[::ffff:203.0.113.10]"),
        ("[::ffff:cb00:710a]", "203.0.113.10"),
        ("therapy.example", "[::ffff:127.0.0.1]"),
        ("therapy.example", "[::ffff:0.0.0.0]"),
    ],
)
def test_r130_rejects_equivalent_or_local_backup_ips(
    config: dict[str, str], tmp_path: Path, origin: str, backup: str
) -> None:
    config["THERAPY_PUBLIC_URL"] = f"https://{origin}"
    config["THERAPY_VPS_BACKUP_TARGET"] = f"ssh://backup@{backup}/srv/therapy"
    result = validate(config, tmp_path)
    assert result.returncode == 2
    assert "THERAPY_VPS_BACKUP_TARGET" in result.stderr


@pytest.mark.parametrize("position", ["before", "after"])
def test_r130_rejects_private_key_in_readable_certificate(
    config: dict[str, str], tmp_path: Path, position: str
) -> None:
    cert_path = Path(config["THERAPY_VPS_TLS_CERT_FILE"])
    cert = cert_path.read_bytes()
    key = Path(config["THERAPY_VPS_TLS_KEY_FILE"]).read_bytes()
    cert_path.write_bytes(key + cert if position == "before" else cert + key)
    assert stat.S_IMODE(cert_path.stat().st_mode) == 0o644
    result = validate(config, tmp_path)
    assert result.returncode == 2
    assert "THERAPY_VPS_TLS_CERT_FILE" in result.stderr


def test_r130_accepts_certificate_only_chain(
    config: dict[str, str], tmp_path: Path
) -> None:
    leaf_key = serialization.load_pem_private_key(
        Path(config["THERAPY_VPS_TLS_KEY_FILE"]).read_bytes(), password=None
    )
    assert isinstance(leaf_key, rsa.RSAPrivateKey)
    root_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    root_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Synthetic root")])
    leaf_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "therapy.example")])
    now = dt.datetime.now(dt.UTC)
    root_cert = (
        x509.CertificateBuilder()
        .subject_name(root_name)
        .issuer_name(root_name)
        .public_key(root_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(days=1))
        .not_valid_after(now + dt.timedelta(days=30))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), True)
        .sign(root_key, hashes.SHA256())
    )
    leaf_cert = (
        x509.CertificateBuilder()
        .subject_name(leaf_name)
        .issuer_name(root_name)
        .public_key(leaf_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(days=1))
        .not_valid_after(now + dt.timedelta(days=30))
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName("therapy.example")]), False
        )
        .sign(root_key, hashes.SHA256())
    )
    Path(config["THERAPY_VPS_TLS_CERT_FILE"]).write_bytes(
        leaf_cert.public_bytes(serialization.Encoding.PEM)
        + root_cert.public_bytes(serialization.Encoding.PEM)
    )
    result = validate(config, tmp_path)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("line_ending", ["\n", "\r\n", "\r"])
def test_r130b_compose_label_line_endings(
    config: dict[str, str], tmp_path: Path, line_ending: str
) -> None:
    config["VPS_LABEL_A"] = "alpha"
    config["VPS_LABEL_B"] = "beta"
    result = validate(config, tmp_path, line_ending=line_ending)
    if line_ending == "\r":
        assert result.returncode == 2
        assert "env-file" in result.stderr
    else:
        assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("setting", ["THERAPY_AUTH", "VPS_LABEL_A"])
def test_r130b_bare_cr_cannot_split_a_value(
    config: dict[str, str], tmp_path: Path, setting: str
) -> None:
    first = "required" if setting == "THERAPY_AUTH" else "alpha"
    config[setting] = f"{first}\rVPS_LABEL_B=beta"
    result = validate(config, tmp_path)
    assert result.returncode == 2
    assert "env-file" in result.stderr


@pytest.mark.parametrize(
    ("origin", "backup"),
    [
        ("192.0.2.1", "192.0.513"),
        ("192.0.513", "192.0.2.1"),
        ("10.0.0.1", "10.1"),
        ("10.1", "10.0.0.1"),
        ("192.0.2.1", "3221225985"),
        ("192.0.2.1", "0xc0000201"),
        ("192.0.2.1", "0300.0.2.1"),
        ("therapy.example", "127.1"),
        ("therapy.example", "2130706433"),
        ("therapy.example", "0"),
    ],
)
def test_r130b_rejects_equivalent_or_local_numeric_ipv4(
    config: dict[str, str], tmp_path: Path, origin: str, backup: str
) -> None:
    config["THERAPY_PUBLIC_URL"] = f"https://{origin}"
    config["THERAPY_VPS_BACKUP_TARGET"] = f"ssh://backup@{backup}/srv/therapy"
    result = validate(config, tmp_path)
    assert result.returncode == 2
    assert "THERAPY_VPS_BACKUP_TARGET" in result.stderr


def test_r130b_accepts_distinct_numeric_ipv4_backup(
    config: dict[str, str], tmp_path: Path
) -> None:
    config["THERAPY_VPS_BACKUP_TARGET"] = "ssh://backup@192.0.513/srv/therapy"
    result = validate(config, tmp_path)
    assert result.returncode == 0, result.stderr
