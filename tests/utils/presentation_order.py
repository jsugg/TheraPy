"""Seed the AC-3 race: a reply archived between two utterances sent together."""

from __future__ import annotations

from therapy.memory import MemoryStore

__all__ = [
    "FIRST_REPLY",
    "FIRST_WORDS",
    "INSERTION_ORDER",
    "SECOND_REPLY",
    "SECOND_WORDS",
    "SENT_ORDER",
    "seed_reply_between_two_utterances",
]

FIRST_WORDS = "I finally called my sister."
SECOND_WORDS = "She did not pick up."
FIRST_REPLY = "How did it feel to reach out?"
SECOND_REPLY = "That silence can sting."

#: The conversation as the person sent it: both utterances precede either reply.
SENT_ORDER = (FIRST_WORDS, SECOND_WORDS, FIRST_REPLY, SECOND_REPLY)
#: The rows as the store inserted them: the first reply beat the second decode.
INSERTION_ORDER = (FIRST_WORDS, FIRST_REPLY, SECOND_WORDS, SECOND_REPLY)

_PCM = b"\x01\x00" * 8


def seed_reply_between_two_utterances(store: MemoryStore, session_id: str) -> None:
    """Accept two utterances, then archive the first reply before the second's words.

    Both intakes are durable before either is decoded, and intakes are worked
    strictly in ordinal order, so the second utterance's user row is inserted
    only after the first reply's row. Replies are text so each intake turns
    terminal at commit and releases the ordinal fence for the next one.
    """
    exchange = (
        ("utterance-1", FIRST_WORDS, FIRST_REPLY),
        ("utterance-2", SECOND_WORDS, SECOND_REPLY),
    )
    for client_turn_id, _, _ in exchange:
        store.accept_voice_intake(session_id, client_turn_id, _PCM, 16_000)
    for client_turn_id, words, reply in exchange:
        [claim] = store.claim_pending_voice_intakes(
            session_id, claimant="ordered-worker", limit=1
        )
        assert claim.client_turn_id == client_turn_id
        assert claim.claim_token is not None
        store.add_turn_once(
            session_id,
            "user",
            "voice",
            "en",
            words,
            client_turn_id=client_turn_id,
            voice_intake_claim=claim.claim_token,
        )
        store.commit_voice_reply(
            session_id,
            [client_turn_id],
            {client_turn_id: claim.claim_token},
            "text",
            "en",
            reply,
        )
