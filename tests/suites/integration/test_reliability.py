"""Reliability regressions: TURN config and deployment wiring."""

import socket
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from tests.utils.type_contracts import HttpTestClient


@pytest.fixture
def released_warming_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the startup warming gate open for these content assertions.

    In test mode the gate releases asynchronously, after `_bring_the_voice_gateway_up`
    finishes importing the voice stack (gate m34). `_prewarm_done` is a module global,
    so whether an ice-config request sees 503 depends on whether any earlier test in
    this xdist worker already let that task finish — a scheduling race, not a fact
    about TURN config (gate m37). Same pin as `test_server_observability`.
    """
    from therapy.server import app as app_module

    monkeypatch.setattr(app_module, "_prewarm_done", True)


@pytest.mark.usefixtures("released_warming_gate")
def test_ice_config_defaults(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("THERAPY_TURN_PASSWORD", raising=False)
    response = client.get("/api/ice-config")
    assert response.status_code == 200
    config = response.json()
    assert config["username"] == "therapy"
    assert config["credential"] == "therapy-local"
    assert config["port"] == 3478


@pytest.mark.usefixtures("released_warming_gate")
def test_ice_config_env_override(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THERAPY_TURN_PASSWORD", "s3cret")
    monkeypatch.setenv("THERAPY_TURN_PORT", "3479")
    config = client.get("/api/ice-config").json()
    assert config["credential"] == "s3cret"
    assert config["port"] == 3479


@pytest.mark.usefixtures("released_warming_gate")
def test_turn_probe_reports_unreachable_without_blocking_ice_config(
    client: HttpTestClient,
    monkeypatch: pytest.MonkeyPatch,
    free_port: Callable[[], int],
) -> None:
    port = free_port()
    monkeypatch.setenv("THERAPY_TURN_PROBE_HOST", "127.0.0.1")
    monkeypatch.setenv("THERAPY_TURN_PORT", str(port))

    readiness = client.get("/ready")
    ice_config = client.get("/api/ice-config")

    assert readiness.status_code == 200
    assert readiness.json()["checks"]["turn"] == "unreachable"
    assert "127.0.0.1" not in readiness.text
    assert str(port) not in readiness.text
    assert ice_config.status_code == 200
    assert ice_config.json()["port"] == port


def test_turn_probe_reports_ready_for_listening_socket(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = int(listener.getsockname()[1])
        monkeypatch.setenv("THERAPY_TURN_PROBE_HOST", "127.0.0.1")
        monkeypatch.setenv("THERAPY_TURN_PORT", str(port))

        readiness = client.get("/ready")

    assert readiness.status_code == 200
    assert readiness.json()["checks"]["turn"] == "ready"
    assert "127.0.0.1" not in readiness.text
    assert str(port) not in readiness.text


def test_compose_declares_reliability_and_turn(repo_root: Path) -> None:
    compose = (repo_root / "compose.yaml").read_text()
    # Restart policies + healthcheck keep the stack self-recovering, and the
    # property is "every service has one", not any particular number of them.
    # This counted to a literal 5 until `turn2` was added and the count said 6:
    # the test failed for naming a total the design never fixed, while the thing
    # it protects was never broken. Ask each service directly so adding the next
    # relay or exporter cannot make this stale again -- and so a service that
    # genuinely ships with no restart policy still fails here.
    assert compose.count("restart: unless-stopped") == compose.count("mem_limit:")
    services = yaml.safe_load(compose)["services"]
    unsupervised = [n for n, v in services.items() if v.get("restart") != "unless-stopped"]
    assert not unsupervised, f"services with no restart policy: {unsupervised}"
    assert "healthcheck" in compose
    assert "/health" in compose
    assert "stop_grace_period" in compose
    # TURN relay for clients that can't reach container host candidates.
    assert "coturn" in compose
    assert "3478:3478/udp" in compose
    assert "--lt-cred-mech" in compose


def _e2e_harness_source(repo_root: Path) -> str:
    """The e2e fixtures and the isolated-server launcher they share."""
    return "".join(
        (repo_root / path).read_text()
        for path in ("tests/suites/e2e/conftest.py", "tests/utils/isolated_server.py")
    )


def test_e2e_embeddings_use_the_container_model_cache(repo_root: Path) -> None:
    """Model weights stay in the named cache; E2E scratch holds only evidence."""
    compose = (repo_root / "compose.yaml").read_text()
    harness = _e2e_harness_source(repo_root)

    assert "- model-cache:/root/.cache" in compose
    assert (
        '_CONTAINER_EMBEDDINGS_CACHE = "/root/.cache/therapy/embeddings"'
        in harness
    )
    assert '"THERAPY_EMBEDDINGS_CACHE_DIR": _CONTAINER_EMBEDDINGS_CACHE' in harness
    assert "_shared-models" not in harness


def test_e2e_event_correlation_pins_tracing(repo_root: Path) -> None:
    """Isolated servers must emit the span IDs used to pair server events."""
    harness = _e2e_harness_source(repo_root)

    assert '"THERAPY_OTEL_ENABLED": "1"' in harness


def test_turn_has_real_healthcheck_and_metrics_without_username_labels(
    repo_root: Path,
) -> None:
    """TURN needs a behavior healthcheck and a 9641 scrape path,
    and must never emit per-username metric labels."""
    compose = (repo_root / "compose.yaml").read_text()
    # A real TURN ALLOCATE, not a STUN binding and not a port-open check. This
    # asserted `turnutils_stunclient` until the healthcheck was upgraded to an
    # allocation probe, at which point the test failed because the check had
    # become stronger — the name of a tool was standing in for the property that
    # actually matters. Both halves are named here so the property is the thing
    # asserted: the client that can allocate, and the success marker the probe
    # waits for, which is what makes the check able to fail at all.
    assert "turnutils_uclient" in compose
    assert "clnet_allocate: rtv=0" in compose
    assert "--prometheus" in compose
    assert "--prometheus-username-labels" not in compose

    collector = (repo_root / "deploy/observability/collector.yaml").read_text()
    assert "prometheus/turn" in collector
    assert "turn:9641" in collector
    assert "{key: username, action: delete}" in collector
    # The scrape must feed the BROAD pipeline (denylist applied).
    import re

    metrics_broad = re.search(r"metrics/broad:\n(?:\s+.+\n)+", collector)
    assert metrics_broad is not None
    assert "prometheus/turn" in metrics_broad.group(0)
    assert "attributes/broad_denylist" in metrics_broad.group(0)


def test_turn_healthchecks_allocate_with_the_relay_password(repo_root: Path) -> None:
    services = yaml.safe_load((repo_root / "compose.yaml").read_text())["services"]
    relays = [
        name
        for name, spec in services.items()
        if any("THERAPY_TURN_PASSWORD" in str(arg) for arg in spec.get("command", []))
    ]
    assert relays
    for name in relays:
        assert "THERAPY_TURN_PASSWORD" in str(services[name]["healthcheck"]["test"])
        assert services[name].get("environment", {}).get("THERAPY_TURN_PASSWORD") == (
            "${THERAPY_TURN_PASSWORD:?set THERAPY_TURN_PASSWORD (run make up once)}"
        ), name


def test_reliability_dashboard_has_relay_and_supervision_panels(
    repo_root: Path,
) -> None:
    import json

    dashboard = json.loads(
        (repo_root / "deploy/observability/dashboards/reliability.json").read_text()
    )
    titles = [panel["title"] for panel in dashboard["panels"]]
    assert "TURN relay up" in titles
    assert any("STUN bindings" in title for title in titles)
    assert any("Process uptime" in title for title in titles)


def test_compose_caps_memory_per_service(repo_root: Path) -> None:
    # Uncapped containers exhaust the Docker VM under load; a wedged VM
    # hangs the docker CLI and every port-forward (hypervisor stall,
    # observed 2026-07-10). Caps convert that into a container OOM-kill
    # that the restart policy recovers from. One cap per service -- named as
    # that property rather than as a count, which went stale the moment `turn2`
    # arrived and reported a design change as a defect.
    services = yaml.safe_load((repo_root / "compose.yaml").read_text())["services"]
    uncapped = [name for name, spec in services.items() if not spec.get("mem_limit")]
    assert not uncapped, f"services running without a memory cap: {uncapped}"


def test_dockerfile_runs_watchdog(repo_root: Path) -> None:
    assert "watchdog.py" in (repo_root / "Dockerfile").read_text()


def test_the_stall_dumper_ships_with_the_runtime(repo_root: Path) -> None:
    """The supervisor's dump needs py-spy where it runs: a runtime dependency."""
    import tomllib

    project = tomllib.loads((repo_root / "pyproject.toml").read_text())["project"]
    assert any(
        str(dependency).startswith("py-spy") for dependency in project["dependencies"]
    )


def test_the_supervised_e2e_server_starts_as_the_image_does(repo_root: Path) -> None:
    """The AC-15 lane tests the supervisor where it ships: the image's own CMD."""
    import ast
    import json
    import re

    image = re.search(r"^CMD (\[.*\])$", (repo_root / "Dockerfile").read_text(), re.M)
    harness = re.search(
        r"^_SUPERVISOR_COMMAND = (\(.*\))$", _e2e_harness_source(repo_root), re.M
    )
    assert image is not None
    assert harness is not None
    assert ast.literal_eval(harness.group(1)) == tuple(json.loads(image.group(1)))


def test_ice_config_answers_while_the_voice_stack_is_still_importing(
    client: HttpTestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TURN credentials do not depend on the warm-up, so they must not wait on it.

    The handler reads environment variables. It was nonetheless gated on
    `_prewarm_done`, to keep a client off a loop that a model prewarm had
    frozen. The 2026-08-30 canonical gate measured what that costs when the
    loop is NOT frozen: `app.ready` at 07:16:29.556, every `/api/ice-config`
    from 07:16:30.740 to 07:16:40.803 refused with 503 in under 45 ms
    (`handler_exec_ms` 0.03-0.44), the voice stack finishing its import at
    07:16:42.185 -- and the browser giving up 1.4 s before that, having spent
    five connect attempts on a config the server could have returned instantly.

    The gate cannot help in the case it was written for either: a frozen loop
    cannot run this handler to refuse. The client's own 5 s fetch timeout is
    what covers that, and it already treats the timeout as a real error.

    Observation window: one request, gate pinned shut, no warm-up running.
    """
    from therapy.server import app as app_module

    monkeypatch.setattr(app_module, "_prewarm_done", False)

    response = client.get("/api/ice-config")

    assert response.status_code == 200, (
        "ICE config refused while the voice stack was still importing; the "
        "browser cannot start a connect it will be allowed to finish"
    )
    assert response.json()["username"] == "therapy"
