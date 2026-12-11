from types import SimpleNamespace
from typing import Any, cast

import pytest

from tests.suites.dom import device_repress_input as subject
from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom


@pytest.mark.parametrize('rate',[44100,48000])
@pytest.mark.parametrize(('gap','expected'), [(None,(872,24512)), (1,(1000,24640))])
def test_hands_free_samples_map_through_the_independent_input_journal(
    monkeypatch: pytest.MonkeyPatch, gap: int | None, expected: tuple[int, int], rate: int,
) -> None:
    app = _journal(monkeypatch,gap,rate)
    assert subject.expected_device_span(app,'A') == (*expected,'epoch')


@pytest.mark.parametrize('rate',[44100,48000])
def test_a_gap_inside_the_owned_input_cannot_be_mapped_as_contiguous(monkeypatch: pytest.MonkeyPatch, rate: int) -> None:
    app = _journal(monkeypatch,100,rate)
    with pytest.raises(AssertionError,match='owned input is not contiguous'):
        subject.expected_device_span(app,'A')


@pytest.mark.parametrize('rate',[44100,48000])
def test_the_physical_origin_must_match_the_independent_raw_origin(monkeypatch: pytest.MonkeyPatch, rate: int) -> None:
    app = _journal(monkeypatch,None,rate)
    subject.observed_device_input(app)['detector'][0]['first'] = 384
    with pytest.raises(AssertionError,match='input origin differs'):
        subject.expected_device_span(app,'A')


def _journal(monkeypatch: pytest.MonkeyPatch, gap: int | None, rate: int) -> AppHarness:
    blocks=[{'stamp':512+i*128+(128 if gap is not None and i>=gap else 0),
             'length':128,'sourceEpoch':'epoch'} for i in range(260)]
    inputs: list[dict[str, Any]]=[{'type':'arm','id':'A','pressSample':round(0.4*rate)+360},
            {'type':'release','id':'A','releaseSample':24000}]
    def render_inputs(app: object) -> list[dict[str, Any]]:
        return inputs

    def render_sources(app: object, include_pcm: bool = False) -> list[dict[str, Any]]:
        return [{'sourceEpoch':'epoch','source':1,'frames':[b['stamp'] for b in blocks],
                 'lengths':[128]*len(blocks)}]

    def observed_device_input(app: object) -> dict[str, Any]:
        return observation

    def evaluate(*args: object) -> dict[str, Any]:
        return {'schedule':{'rate':rate}}

    monkeypatch.setattr(subject,'render_inputs',render_inputs)
    monkeypatch.setattr(subject,'render_sources',render_sources)
    observation: dict[str, Any] = {'detector':[{'edge':'onset','sample':round(0.4*rate)+360,
                                'first':512,'epoch':'epoch'}], 'raw':blocks}
    monkeypatch.setattr(subject,'observed_device_input',observed_device_input)
    return cast(AppHarness, SimpleNamespace(page=SimpleNamespace(evaluate=evaluate)))
