"""Small extension used by app startup and worker bootstrap tests."""

from therapy.extensions import Extension, ExtensionRouteDescriptor, WorkerPolicy


def status() -> dict[str, str]:
    return {"status": "running"}


def create_extension() -> Extension:
    return Extension(
        routes=(ExtensionRouteDescriptor("GET", "/api/extra/status", "extra_status", status),),
    )


def create_worker_policy() -> WorkerPolicy:
    return WorkerPolicy()
