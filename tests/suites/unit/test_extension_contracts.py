import pytest

from therapy.extensions import CapturePolicy, Extension


def test_metadata_only_capture_contract_has_fixed_fields() -> None:
    policy = CapturePolicy(metadata_only=True, template_id="synthetic")
    assert policy.envelope(policy_revision="r1", outcome="completed", timing_ms=35) == {
        "template_id": "synthetic",
        "schema_version": 1,
        "policy_revision": "r1",
        "outcome": "completed",
        "timing_ms": 35,
    }


def test_extension_defaults_leave_policy_unmodified() -> None:
    extension = Extension()
    assert extension.reply_policy is None
    assert extension.qualify_reply is None
    assert extension.routes == ()


def test_worker_bootstrap_only_invokes_worker_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.utils import synthetic_extension
    from therapy import extensions

    def fail_if_called() -> None:
        raise AssertionError("Worker called the server factory")

    monkeypatch.setenv("THERAPY_EXTENSIONS", synthetic_extension.__name__)
    monkeypatch.setattr(synthetic_extension, "create_extension", fail_if_called)
    monkeypatch.setattr(extensions, "_worker_policies", ())
    policies = extensions.load_worker_policy_extensions()
    assert policies == (extensions.WorkerPolicy(),)
    assert policies == extensions.worker_policies()
