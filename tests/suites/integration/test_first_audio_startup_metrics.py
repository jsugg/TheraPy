import pytest
from pipecat.pipeline.worker import PipelineParams

from tests.suites.integration import test_first_audio_belongs_to_its_context as context
from tests.suites.integration.test_first_audio_belongs_to_its_context import (
    _samples,  # pyright: ignore[reportPrivateUsage]
    _ScriptedSynthesis,  # pyright: ignore[reportPrivateUsage]
    _through_worker,  # pyright: ignore[reportPrivateUsage]
    _voice,  # pyright: ignore[reportPrivateUsage]
)
from tests.utils.type_contracts import MetricCall
from therapy.inference.client import InferenceUnavailable, SynthesisStream
from therapy.inference.protocol import Frame as ServiceFrame


@pytest.mark.parametrize("fails_before_pcm", [True, False], ids=["failed", "immediate"])
def test_worker_startup_metrics_do_not_count_as_first_audio(
    monkeypatch: pytest.MonkeyPatch,
    metric_calls: list[MetricCall],
    fails_before_pcm: bool,
) -> None:
    def worker_params(**settings: bool | int) -> PipelineParams:
        return PipelineParams(enable_metrics=True)

    monkeypatch.setattr(context, "PipelineParams", worker_params)

    class Synthesis(_ScriptedSynthesis):
        def synthesize(self, text: str, **kwargs: str) -> SynthesisStream:
            stream = super().synthesize(text, **kwargs)
            if fails_before_pcm:
                deliver = stream.deliver

                def fail(frame: ServiceFrame) -> None:
                    if frame.header["type"] == "done":
                        deliver(InferenceUnavailable("synthesize"))
                    else:
                        deliver(frame)

                monkeypatch.setattr(stream, "deliver", fail)
            return stream

    sizes = [] if fails_before_pcm else [2_400]
    voice = _voice(monkeypatch, Synthesis([sizes], [100.25]))
    pcm = _through_worker(voice, "One sentence.")

    assert bool(pcm) is not fails_before_pcm
    assert [call[1] for call in _samples(metric_calls)] == (
        [] if fails_before_pcm else [0.0]
    )
