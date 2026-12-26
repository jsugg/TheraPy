"""Server launcher: observability bootstrap BEFORE the app imports.

`python -m therapy.server` configures JSON stdout logging, the third-party
logger policy, and the owned OTel provider first, then imports/serves the
FastAPI app. Pipecat's `setup_tracing()` is never called — it obtains
tracers from the provider installed here.

Uvicorn's access log is off: it prints concrete paths/queries (leak audit
item 12); broad FastAPI spans replace it in O2.
"""

from __future__ import annotations

import logging
import os

from therapy.control_format import check_compatibility
from therapy.server import announce_e2e_startup, report_e2e_boot_phase


def main() -> int:
    check_compatibility()
    announce_e2e_startup()
    report_e2e_boot_phase("bootstrap")
    from therapy import __version__
    from therapy.observability.config import ObservabilityConfig
    from therapy.observability.logging import configure_stdout_json_logging, emit_event
    from therapy.observability.telemetry import initialize as initialize_telemetry

    config = ObservabilityConfig.from_env()

    import importlib.metadata as metadata

    pipecat_version = "not-installed"
    genai_schema = "none"
    try:
        pipecat_version = metadata.version("pipecat-ai")
    except Exception:
        pass
    try:
        genai_schema = metadata.version("opentelemetry-semantic-conventions")
    except Exception:
        pass

    configure_stdout_json_logging(
        level=config.log_level,
        service_version=__version__,
        environment=config.environment,
        resource={
            "pipecat.version": pipecat_version,
            "capture.mode": config.capture_mode.value,
            "capture.backend": config.interaction_backend,
            "schema.genai": genai_schema,
            "capture.enabled": str(config.capture_mode.value != "disabled").lower(),
            "config.fingerprint": config.fingerprint(),
        },
    )
    otel_on = initialize_telemetry(config, service_version=__version__)
    # Read once and reported, rather than read where it is used. A log that never
    # says where its writer was listening cannot be matched to a failure that
    # names only a port, and several servers of this repository run at the same
    # time: the container's, and one per test that wants its own. Correlating
    # them by anything else has already been wrong once.
    uds = os.environ.get("THERAPY_UDS", "").strip()
    host = os.environ.get("THERAPY_HOST", "0.0.0.0")
    port = 0 if uds else int(os.environ.get("THERAPY_PORT", "8000"))
    emit_event(
        "app.starting",
        severity=logging.INFO,
        component="server",
        operation="bootstrap",
        outcome="success" if otel_on or not config.otel_enabled else "error",
        listening_on=uds if uds else f"{host}:{port}",
    )

    report_e2e_boot_phase("app imports")
    import uvicorn

    from therapy.observability.telemetry import shutdown as shutdown_telemetry
    from therapy.voice.stream_ingest import WS_MAX_SIZE

    try:
        if uds:
            uvicorn.run(
                "therapy.server.app:app",
                uds=uds,
                proxy_headers=False,
                access_log=False,
                server_header=False,
                ws_max_size=WS_MAX_SIZE,
                log_config=None,
            )
        else:
            uvicorn.run(
                "therapy.server.app:app",
                host=host,
                port=port,
                proxy_headers=False,
                access_log=False,
                ws_max_size=WS_MAX_SIZE,
                log_config=None,
            )
    finally:
        # Torn down by whoever built it. The app's lifespan cannot: it is not
        # always the process, and flushing providers it does not own cancels
        # the shutdown of anything hosting it.
        shutdown_telemetry()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
