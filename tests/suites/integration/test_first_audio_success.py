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
from therapy.inference.client import SynthesisStream
from therapy.inference.protocol import Frame as ServiceFrame


def test_first_audio_waits_past_nonempty_zero_pcm(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    def worker_params(**settings: bool | int) -> PipelineParams:
        return PipelineParams(enable_metrics=True, send_initial_empty_metrics=False)

    monkeypatch.setattr(context, "PipelineParams", worker_params)

    class SilentThenAudible(_ScriptedSynthesis):
        def synthesize(self, text: str, **kwargs: str) -> SynthesisStream:
            stream = super().synthesize(text, **kwargs)
            deliver = stream.deliver
            silent = len(self.requests) == 1

            def deliver_pcm(frame: ServiceFrame) -> None:
                if silent and frame.header["type"] == "audio":
                    frame = ServiceFrame(
                        header=frame.header, payload=bytes(len(frame.payload))
                    )
                deliver(frame)

            monkeypatch.setattr(stream, "deliver", deliver_pcm)
            return stream

    voice = _voice(monkeypatch, SilentThenAudible([[2_400], [2_400]], [100.0]))
    silent, audible = _through_worker(voice, "First sentence. Second sentence.")

    assert len(silent.audio) == 4_800
    assert not any(silent.audio)
    assert any(audible.audio)
    assert silent.context_id == audible.context_id
    assert [call[1] for call in _samples(metric_calls)] == [1.25]
