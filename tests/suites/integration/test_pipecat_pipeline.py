import asyncio
import io
import json
import urllib.request
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import cast

import pytest

# `make test` routes this file to the container, which is the supported runtime
# for the realtime stack. The guard below is for a machine that does not have
# that stack at all: without it, collection fails rather than skips. It is NOT
# what keeps this off the host — the host can import pipecat, at deliberately
# older pins (onnxruntime 1.23.2, numba 0.62.1, numpy 2.3.5), so a host run here
# would answer for a stack that is not the shipped one.
from therapy.dialogue.dispatch import reply_fallback, unavailable_reply
from therapy.dialogue.policy import build_system_prompt
from therapy.dialogue.reply_warmth import wake_the_reply_model as prewarm_llm
from therapy.integrations.pipecat.pipeline import (
    LANGUAGE_ENUM,
    generate_session_artifacts,
    make_llm_service,
)
from therapy.knowledge.distill import DistillResult
from therapy.knowledge.user_model import UserModel
from therapy.perception.stt import SUPPORTED_LANGUAGES


def test_language_enum_covers_supported_set() -> None:
    assert set(LANGUAGE_ENUM) == set(SUPPORTED_LANGUAGES)


@pytest.mark.parametrize(
    ("delay", "reply", "passes"),
    [
        (15.0, "Verde.", True),
        (15.01, "Verde.", False),
        (54.76, "Verde.", False),
        (1.0, unavailable_reply("pt"), False),
        (1.0, reply_fallback("pt"), False),
        (1.0, " ", False),
    ],
)
def test_first_spoken_answer_requires_timely_audio_and_a_real_reply(
    monkeypatch: pytest.MonkeyPatch, delay: float, reply: str, passes: bool
) -> None:
    import numpy as np

    from tests.scripts import verify_voice_text_loop as loop

    obs = loop.Observations()

    async def finish_speech(mic: loop.UserAudioTrack) -> float:
        obs.transcripts.extend(
            [
                {"role": "user", "language": "pt", "text": "Qual é a cor da grama?"},
                {"role": "assistant", "language": "pt", "text": reply},
            ]
        )
        obs.voiced_at.extend([9.9, 10.0 + delay])
        return 10.0

    monkeypatch.setattr(loop, "wait_speech_end", finish_speech)
    results: list[str] = []
    asyncio.run(
        loop.spoken_turn(
            "pt", np.zeros(960, dtype=np.int16), loop.UserAudioTrack(), obs, results,
            expect_user="pt", expect_reply="pt",
        )
    )
    assert ("MISMATCH" not in results[0]) is passes, results


def test_llm_factory_rejects_unknown_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THERAPY_LLM", "clippy")
    with pytest.raises(ValueError, match="clippy"):
        make_llm_service()


def test_llm_factory_openrouter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("THERAPY_LLM", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    service = make_llm_service()
    assert type(service).__name__ == "OpenRouterLLMService"


@pytest.mark.parametrize(
    ("provider", "credential"),
    [("ollama", None), ("openrouter", "OPENROUTER_API_KEY")],
)
def test_a_spoken_reply_is_capped_at_something_i_would_sit_through(
    monkeypatch: pytest.MonkeyPatch, provider: str, credential: str | None
) -> None:
    """The point: I am waiting out loud for every word of this.

    The persona already asks for a few sentences rather than paragraphs, and a
    small local model politely ignores it: measured on this machine, one turn
    took forty-six seconds to generate, which was five sixths of everything I
    waited between letting go of the button and being answered. Asking is not
    enforcement. The ceiling is well above any reply the persona would actually
    write, so it never truncates a good answer — it only stops a bad one from
    running away with my evening.
    """
    monkeypatch.setenv("THERAPY_LLM", provider)
    if credential is not None:
        monkeypatch.setenv(credential, "test-key")

    # Pipecat keeps the resolved settings privately; read them the way the rest
    # of this suite reads its other unexported seams, rather than sending a real
    # request to a real model to find out what it was asked for.
    settings = vars(make_llm_service()).get("_settings")
    ceiling = getattr(settings, "max_tokens", None)

    assert ceiling, f"{provider} was left free to talk at me for as long as it likes"
    assert ceiling <= 320, (
        f"{provider} may write {ceiling} tokens at me, which is minutes of "
        "synthesis for a reply I asked to be a few sentences"
    )


def test_a_local_spoken_reply_spends_its_budget_on_words_not_hidden_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A thinking model reasons first, and every reasoning token counts against
    the reply ceiling while none of them are ever spoken.

    Measured 2026-10-10 on the default local model: the captured request came
    back as 254 reasoning chunks and no words at all, so the owner heard the
    "I lost my words" fallback after forty seconds of their CPU.
    """
    from openai import NOT_GIVEN
    from pipecat.services.ollama.llm import OLLamaLLMService

    monkeypatch.setenv("THERAPY_LLM", "ollama")

    service = make_llm_service()
    assert isinstance(service, OLLamaLLMService)
    request = cast(
        "dict[str, object]",
        service.build_chat_completion_params(  # pyright: ignore[reportUnknownMemberType]
            {"messages": [], "tools": NOT_GIVEN, "tool_choice": NOT_GIVEN}
        ),
    )

    assert request.get("reasoning_effort") == "none", (
        "the local reply request leaves the model free to reason before it "
        f"speaks: reasoning_effort={request.get('reasoning_effort')!r}"
    )


def test_a_local_spoken_reply_is_sampled_not_greedy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A greedy decode answers different turns with the same words.

    On a phone test (2026-12-07) at temperature zero, three Portuguese turns
    that said different things were each answered "Entendo. Estou aqui para
    ajudar. Como posso apoiar você hoje?", and two English turns got the same
    "I'm not sure what you mean by" template.
    """
    from openai import NOT_GIVEN
    from pipecat.services.ollama.llm import OLLamaLLMService

    monkeypatch.setenv("THERAPY_LLM", "ollama")

    service = make_llm_service()
    assert isinstance(service, OLLamaLLMService)
    request = cast(
        "dict[str, object]",
        service.build_chat_completion_params(  # pyright: ignore[reportUnknownMemberType]
            {"messages": [], "tools": NOT_GIVEN, "tool_choice": NOT_GIVEN}
        ),
    )

    temperature = request.get("temperature")
    assert isinstance(temperature, float)
    assert temperature > 0, (
        f"the local reply request decodes greedily: temperature={temperature!r}"
    )
    assert request.get("reasoning_effort") == "none"


def _record_llm_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> list[urllib.request.Request]:
    """Catch whatever the warm-up puts on the wire, and answer it with nothing."""
    sent: list[urllib.request.Request] = []

    @contextmanager
    def fake_urlopen(
        request: urllib.request.Request, timeout: float | None = None
    ) -> Generator[io.BytesIO]:
        del timeout
        sent.append(request)
        yield io.BytesIO(b"{}")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return sent


@pytest.mark.parametrize(
    ("model", "suffix"),
    [
        ("pedrolucas/smollm3:3b-q4_k_m", "\n/no_think"),
        ("therapy-smollm3-capped:latest", "\n/no_think"),
        ("therapy-gemma4-e4b-capped:latest", ""),
    ],
)
def test_warming_the_model_reads_the_persona_it_will_be_asked_to_answer_as(
    monkeypatch: pytest.MonkeyPatch, model: str, suffix: str
) -> None:
    """The point: a warm-up that warms the wrong thing saves nobody anything.

    What costs the fourteen seconds is reading the weights into memory and
    reading the persona through them, and the second half is only reusable if
    it is the same persona word for word — the model keeps what it has already
    read and picks up from where the next prompt stops matching. So the warm-up
    sends the real thing and asks for a single token back, because the reply is
    not the point.
    """
    monkeypatch.setenv("THERAPY_LLM", "ollama")
    monkeypatch.setenv("THERAPY_LLM_MODEL", model)
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://model-host:11434/v1")
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    sent = _record_llm_requests(monkeypatch)

    prewarm_llm()

    assert len(sent) == 1, "the warm-up did not reach the model exactly once"
    assert sent[0].full_url == "http://model-host:11434/api/chat", (
        f"the warm-up went to {sent[0].full_url}, not the model I actually use"
    )
    payload = sent[0].data
    assert isinstance(payload, bytes), "the warm-up sent no body to warm anything with"
    body = cast("Mapping[str, object]", json.loads(payload))
    messages = cast("Sequence[Mapping[str, object]]", body.get("messages", []))
    # SmolLM3 consumes the directive before rendering the persona. The staging
    # relay forwards messages but strips native options such as "think".
    assert body["model"] == model
    assert messages[0] == {"role": "system", "content": build_system_prompt() + suffix}
    options = cast("Mapping[str, object]", body.get("options", {}))
    assert options.get("num_predict") == 1, (
        f"the warm-up asked for {options.get('num_predict')} tokens of a reply "
        "nobody will ever read"
    )


def test_the_warmed_model_is_not_left_to_expire_between_things_i_say(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The point: a warm-up that wears off is a warm-up I pay for twice.

    Ollama evicts a model that has gone five minutes without a request, and
    applies that default to every request that does not name a `keep_alive` of
    its own. A session where I think for a few minutes before answering is an
    ordinary session, not an idle one — and the old warm-up, sent through the
    OpenAI-compatible surface that has no such field, let the weights go in the
    middle of it. What I said next cost 17.3s to the first word instead of 1.0s.
    So the warm-up pins the model, and pins it as a number: Ollama reads a
    string as a duration and answers a bare "-1" with `400 missing unit`.
    """
    monkeypatch.setenv("THERAPY_LLM", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://model-host:11434/v1")
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    sent = _record_llm_requests(monkeypatch)

    prewarm_llm()

    payload = sent[0].data
    assert isinstance(payload, bytes), "the warm-up sent no body at all"
    body = cast("Mapping[str, object]", json.loads(payload))
    keep_alive = body.get("keep_alive")
    assert keep_alive == -1, (
        f"the warm-up asked to keep the model for {keep_alive!r}, so the weights "
        "go five minutes into a session and I wait for a cold model again"
    )
    assert isinstance(keep_alive, int), (
        f"keep_alive went out as {type(keep_alive).__name__}; Ollama parses a "
        'string as a duration and rejects "-1" with 400'
    )
    assert not isinstance(keep_alive, bool), (
        "keep_alive went out as a bool, which json writes as true/false"
    )


@pytest.mark.parametrize("provider", ["anthropic", "openrouter"])
def test_a_model_i_am_billed_for_is_not_warmed(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    """The point: there is nothing to warm on a machine that is not mine.

    A hosted model has no weights to read into my memory and no wait to save;
    a warm-up request there is a request I pay for and throw away, every time
    the server restarts.
    """
    monkeypatch.setenv("THERAPY_LLM", provider)
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    sent = _record_llm_requests(monkeypatch)

    prewarm_llm()

    assert sent == [], f"the {provider} model was sent a warm-up it charges for"


def test_llm_factory_uses_deterministic_external_boundary_in_test_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")

    assert type(make_llm_service()).__name__ == "DeterministicTestLLM"


def test_summary_failure_does_not_block_other_finalization_artifacts(
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    async def broken_summary(_turns: Sequence[Mapping[str, object]]) -> str:
        calls.append("summary")
        raise RuntimeError("summary unavailable")

    async def distill(
        _model: UserModel,
        _turns: Sequence[Mapping[str, object]],
        _session_id: str,
    ) -> DistillResult:
        calls.append("distill")
        return DistillResult(run_id="run", promoted_nodes=[7])

    async def recap(_turns: Sequence[Mapping[str, object]]) -> str:
        calls.append("recap")
        return "Useful recap"

    async def title(_turns: Sequence[Mapping[str, object]]) -> str:
        calls.append("title")
        return "Useful title"

    artifacts = asyncio.run(
        generate_session_artifacts(
            [{"role": "user", "text": "hello"}],
            UserModel(tmp_path),
            "s1",
            summarize=broken_summary,
            distill=distill,
            recap=recap,
            title=title,
        )
    )

    assert calls == ["summary", "distill", "recap", "title"]
    assert artifacts.summary is None
    assert artifacts.distillation.promoted_nodes == [7]
    assert artifacts.recap == "Useful recap"
    assert artifacts.title == "Useful title"
