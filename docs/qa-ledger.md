# QA ledger

Defects that reached the owner, the test added for each one, and the review check that was missing (see AGENTS.md).

## 2026-12-14: a long push-to-talk message was transcribed only up to about 35 s (ElevenLabs Scribe)

- **Seen:** a 49.25 s voice message (stored turn 292) was stored and archived in full, but its transcript ended mid-sentence after 31 words.
- **Cause:** `scribe_v3_live` commits on its own once about 35 s of audio is uncommitted, even with `commit_strategy=manual`, and a single session can then hold several committed segments. `ScribeSession` returned on the first committed transcript and closed the socket, so everything after it was lost. This happened on both paths: the whole-recording `transcribe` and the live `LiveScribe` tee.
- **Why the tests missed it:** the stand-in server (`tests/utils/scribe_server.py`) committed only when told to, which encoded our own assumption. Every streaming fixture was about 20 s long, below the server's limit.
- **Tests added** (`tests/suites/unit/test_scribe_stt.py`): 49, 70 and 120 s recordings and a 49 s live turn, run against a stand-in that commits on its own at 35 s, sends the two messages of a segment in either order, and throttles a commit that has nothing left to commit. The tests check that every segment's text reaches the transcript once and in order, that no commit carries more than 25 s, and that each window ends at its quietest 100 ms. Two more tests cover Scribe committing on its own inside a window and a release right after it does.
- **Missing review check:** for a streaming third-party API, test inputs longer than every server-side limit (segment, buffer, session). The stand-in must reproduce what the live service was seen to do at those limits, not only the documented happy path.
