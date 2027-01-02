"""Waking the model that writes the replies, with no voice stack in sight.

Main is the one process that wakes it (the workers rely on that, C2 §6.4), and
main hosts no conversation, so nothing here may import pipecat: that import costs
seconds and hundreds of megabytes in a process that has no use for it, and the
replies must not go cold for want of it (a cold model is 17.3 s to the first
token against 1.0 s).
"""

from __future__ import annotations

import os

from therapy import llm_defaults

#: What the warm-up says to the model. Anything would do — the reply is thrown
#: away — but a plausible opening keeps the warm-up on the same ground as the
#: conversation it is warming.
_LLM_PREWARM_UTTERANCE = "Hello."
#: A cold model reads gigabytes off disk before it answers anything; this is
#: long enough for that on a slow machine and short enough that a model which is
#: not there at all is given up on rather than waited for.
LLM_PREWARM_TIMEOUT_S = 180.0
#: How long Ollama keeps the weights in memory after a reply. Ollama's own
#: default is five minutes, and it applies that default to every request that
#: does not say otherwise — including the ones the OpenAI-compatible surface
#: sends, which has no field to say otherwise with. So the startup warm-up
#: worked and then quietly expired: five idle minutes into a session the model
#: was evicted, and the next thing the owner said paid the cold cost again.
#: Measured on the shipped model, that cost is 17.3s to the first token against
#: 1.0s warm — the single largest contributor to the wait between speaking and
#: being answered. "-1" pins the weights for the life of the Ollama process,
#: which is what a dedicated local assistant wants; override for a host that
#: shares its memory with something else.
_LLM_KEEP_LOADED = os.environ.get("THERAPY_LLM_KEEP_LOADED", "-1")


def _keep_loaded() -> int | str:
    """`_LLM_KEEP_LOADED` in the shape Ollama will actually accept.

    Ollama reads `keep_alive` as seconds when it is a number and as a Go
    duration when it is a string, and the two are not interchangeable: a bare
    "-1" arrives as a string and comes back `400 time: missing unit in
    duration`, which would fail the warm-up at startup for every host that took
    the default. Numbers are therefore sent as numbers — negative meaning "for
    as long as Ollama runs" — and anything else is passed through for the
    duration spellings ("24h", "30m") that only work as text.
    """
    try:
        return int(_LLM_KEEP_LOADED)
    except ValueError:
        return _LLM_KEEP_LOADED


def ollama_endpoint() -> tuple[str, str]:
    """Where the local model answers, and which model that is."""
    return (
        os.environ.get("OLLAMA_BASE_URL", llm_defaults.OLLAMA_BASE_URL),
        os.environ.get("THERAPY_LLM_MODEL") or llm_defaults.OLLAMA_MODEL,
    )


def _ollama_native_root(base_url: str) -> str:
    """The Ollama-native root behind the OpenAI-compatible base URL.

    Everything the pipeline sends goes through `/v1`, because that is the
    surface pipecat's service speaks. Ollama's own `/api` sits beside it on the
    same host and carries the fields `/v1` has no room for — `keep_alive` being
    the one that decides whether a warmed model is still warm a few minutes
    later.
    """
    root = base_url.rstrip("/")
    return root[: -len("/v1")] if root.endswith("/v1") else root


def wake_the_reply_model() -> None:
    """Have the model read the persona once before anyone is waiting on it.

    A local model pays for its first reply twice over: reading its weights into
    memory, and reading the persona through them. Measured against the model
    this ships with, that is fourteen seconds for a prompt that costs a third of
    a second every time after — it keeps what it has already read and picks up
    from wherever the next prompt stops matching, so the persona is only paid
    for once as long as it arrives unchanged.

    Nothing warmed it before, so the owner paid both halves in the middle of the
    first thing they said: they let go of the button and sat through a model
    load. Sending the real persona here, from a worker thread at startup, moves
    that payment to a moment when nobody is waiting. The single token asked for
    in return is the smallest reply that still makes the model read everything
    in front of it; nobody reads the token.

    Warming alone was not enough, and for a long time this looked like it was.
    Ollama unloads a model that has gone five minutes without a request, and
    every request that does not name its own `keep_alive` accepts that default —
    which is every request the OpenAI-compatible `/v1` surface can send, the one
    this warm-up used to use and the one the pipeline still speaks. So the warm
    model was evicted mid-session, and the first thing said after a quiet spell
    paid the cold cost over again: 17.3s to the first token against 1.0s warm,
    measured on this host. Asking for the warm-up through Ollama's native `/api`
    buys the field that fixes it — the weights stay put, and `/v1` traffic
    afterwards does not reset the reprieve.

    Local models only. A hosted one has no weights on this machine and no wait
    to save, so warming it would only spend the owner's money on a reply that is
    thrown away — once per restart, forever.
    """
    if os.environ.get("THERAPY_TEST_MODE") == "1":
        return
    if os.environ.get("THERAPY_LLM", "anthropic") != "ollama":
        return
    import json
    import urllib.request

    from therapy.dialogue.policy import build_system_prompt

    base_url, model = ollama_endpoint()
    prompt = build_system_prompt()
    family = model.rsplit("/", 1)[-1].split(":", 1)[0].lower()
    if family in {"smollm3", "therapy-smollm3-capped"}:
        # SmolLM3 renders reasoning mode before the persona. Match the live
        # reasoning_effort="none" even through relays that drop native "think".
        prompt += "\n/no_think"
    request = urllib.request.Request(
        f"{_ollama_native_root(base_url)}/api/chat",
        data=json.dumps(
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": _LLM_PREWARM_UTTERANCE},
                ],
                # The native surface spells the reply cap this way, and takes
                # the one field the whole warm-up now hangs on.
                "options": {"num_predict": 1},
                "keep_alive": _keep_loaded(),
                "stream": False,
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    from therapy.server import report_e2e_warm_phase

    report_e2e_warm_phase("reply I/O")
    with urllib.request.urlopen(request, timeout=LLM_PREWARM_TIMEOUT_S) as response:
        response.read()
