"""Is this transcript this utterance — and not that one?

AC-3 asks whether every completed utterance produces exactly one user message,
in the correct conversation, in send order. It does not ask whether the
recogniser got every word right, and on 2026-08-14 the owner ruled recogniser
accuracy out of AC-3's gate after a loaded run failed on a single word ("ver"
for "hablar") while every property AC-3 names held: two messages on every
surface, both acknowledged, in order, decoded from complete audio the server
logged in full. Whisper's word accuracy under CPU contention is not something
this app can fix, so asserting it made the gate depend on a variable the system
under test does not own. Decode accuracy is tracked in the follow-up register.

What replaces word-for-word equality is discrimination. A transcript must recall
most of the utterance it came from, and must recall it clearly better than it
recalls any other utterance in the same run. That still fails on every way AC-3
can actually break — a coalesced pair, a swapped pair, an orphaned turn, a
truncated recording, two messages carrying the same words — and stops failing
only on the one thing AC-3 never asked for.

This lives in its own module because AC-3 is gated by more than one test. The
two-utterance ordering test and the network-flap test are the same acceptance
criterion, and a criterion whose two gates disagree about what counts as the
same utterance is the defect the ruling exists to remove.
"""

from __future__ import annotations

from collections.abc import Sequence

# Calibrated, not chosen. Against the real fixture sentences, a floor of 0.7
# fails a transcript missing three of a thirteen-word utterance, while the
# one-word decode slip that produced the loaded-7 red (recall 0.92) and a
# two-word slip (0.85) both pass. A floor of 0.6 let an eight-of-thirteen
# truncation through, which is real message loss and must stay red. The margin
# keeps a transcript from claiming an utterance it merely resembles.
# Evidence table: VERIFICATION.md, "AC-3 — gate predicate replaced".
IDENTITY_FLOOR = 0.7
IDENTITY_MARGIN = 0.2

_PUNCTUATION = str.maketrans("", "", "¿?¡!,.;:")


def words_of(text: str) -> list[str]:
    """Words as spoken, with recogniser punctuation and casing set aside."""
    return text.translate(_PUNCTUATION).casefold().split()


def word_recall(heard: str, said: str) -> float:
    """Fraction of the spoken words that survived into this transcript.

    Multiset, not set: a repeated word has to survive as many times as it was
    said, so a transcript holding one instance of a word the utterance says
    twice cannot score as though it held both.
    """
    said_words = words_of(said)
    if not said_words:
        return 0.0
    remaining: dict[str, int] = {}
    for word in words_of(heard):
        remaining[word] = remaining.get(word, 0) + 1
    kept = 0
    for word in said_words:
        if remaining.get(word, 0) > 0:
            remaining[word] -= 1
            kept += 1
    return kept / len(said_words)


def identity_scores(
    observed: Sequence[str], expected: Sequence[str]
) -> list[list[float]]:
    """Every transcript's recall against every utterance, for the gate record.

    Printed with the gate assertion and in every failure message, because the
    loaded-7 red had to be diagnosed by reconstructing exactly this from server
    logs after the fact.
    """
    return [[word_recall(heard, said) for said in expected] for heard in observed]


def is_the_utterance(
    observed: Sequence[str], expected: Sequence[str], index: int
) -> bool:
    """This transcript recalls its own utterance, and recalls it clearly best.

    With a single expected utterance there is nothing to discriminate against
    and the floor carries the whole test, which is the right answer rather than
    a degenerate one: the only thing a lone transcript can fail to be is a
    complete rendering of the one thing that was said.
    """
    row = [word_recall(observed[index], said) for said in expected]
    mine = row[index]
    if mine < IDENTITY_FLOOR:
        return False
    return all(
        mine - theirs >= IDENTITY_MARGIN
        for other, theirs in enumerate(row)
        if other != index
    )


def transcripts_identify(observed: Sequence[str], expected: Sequence[str]) -> bool:
    """Each transcript is its own utterance, and is not any of the others."""
    if len(observed) != len(expected):
        return False
    return all(
        is_the_utterance(observed, expected, index) for index in range(len(expected))
    )
