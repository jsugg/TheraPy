from dataclasses import replace

import pytest

from therapy import inference_routing as routing
from therapy.extensions import STTRoute, TTSRoute, WorkerPolicy


def test_speech_alternate_keeps_the_voice_and_rechecks_both_stamps(monkeypatch: pytest.MonkeyPatch) -> None:
    original = TTSRoute("elevenlabs", api_key="original", credential_ref="primary", route_id="voice",
                        route_stamp="a", credential_generation="first", credential_pool=True,
                        voices={"luna": "luna_pt"}, retention_policy="standard")
    alternate = replace(original, api_key="reserve", credential_ref="reserve", credential_generation="second", route_stamp="b")
    valid = {"a", "b"}
    paused: set[str] = set()
    policy = WorkerPolicy(is_route_current=lambda account, slot, stamp: account == "owner" and stamp in valid,
                          is_credential_available=lambda slot, ref, gen: ref not in paused)
    monkeypatch.setattr(routing.extensions, "_worker_policies", (policy,))
    for candidate in (alternate, original, replace(alternate, model="other"), replace(alternate, voices={}),
                      replace(alternate, retention_policy="zero_retention"), replace(alternate, credential_pool=False),
                      replace(alternate, api_key=None), replace(alternate, route_id="different")):
        def resolve(_: str, value: TTSRoute = candidate) -> TTSRoute:
            return value

        monkeypatch.setattr(routing, "resolve_tts", resolve)
        result = routing.alternate_tts_route("owner", original)
        assert result is (alternate if candidate is alternate else None)
    def preferred(_: str) -> TTSRoute:
        return alternate

    monkeypatch.setattr(routing, "resolve_tts", preferred)
    assert routing.alternate_tts_route("someone-else", original) is None
    assert routing.alternate_tts_route("owner", replace(original, credential_pool=False)) is None
    paused.add("reserve")
    assert routing.alternate_tts_route("owner", original) is None
    paused.clear()
    for stamp in ("a", "b"):
        valid.remove(stamp)
        assert routing.alternate_tts_route("owner", original) is None
        valid.add(stamp)


def test_stt_alternate_checks_the_capture_path(monkeypatch: pytest.MonkeyPatch) -> None:
    first = STTRoute("elevenlabs", api_key="one", credential_ref="primary", credential_generation="first",
                     route_stamp="one", credential_pool=True, retention_policy="standard")
    second = replace(first, api_key="two", credential_ref="reserve", credential_generation="second", route_stamp="two")
    def preferred(_: str) -> STTRoute:
        return second

    monkeypatch.setattr(routing, "resolve_stt", preferred)
    policy = WorkerPolicy(is_route_current=lambda account, slot, stamp: slot == "batch_stt")
    monkeypatch.setattr(routing.extensions, "_worker_policies", (policy,))
    assert routing.alternate_stt_route("owner", first) is None
    assert routing.alternate_stt_route("owner", first, "batch_stt") == second
