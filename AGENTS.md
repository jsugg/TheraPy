# Engineering and QA standard

Owner directive, 2026-12-03. Read it before any work in this repository; the owner should never have to repeat it.

We shipped defects a user notices in seconds: Android recordings with crackles and 10 ms dropouts, voice messages labelled 0:00, a duration label sticking out of its bubble on a phone. Development and QA both failed, QA most of all. QA exists to catch exactly this before it ships.

## Done means what the user hears and sees

- Done is the user's experience on every supported platform, not what the code reports. A green test that cannot observe the defect proves nothing.
- Before building or certifying, list the platforms and paths the change touches (browser, OS, capture path, phone and desktop widths) and how each one is verified. A path without verification is a gap you report, never silence.
- Fallback paths are product paths: same quality bar, same tests.
- Inputs that cannot produce the field failure (a fake microphone, an idle desktop, an in-page track) do not certify audio quality on their own.

## Tests

- Every fix starts with a test that fails on the unfixed code for the defect the user sees.
- Tests check the output: the stored and played audio (no inserted silence, no dropped or repeated blocks, no splices, real silence kept, correct duration), the rendered layout at 320 to 414 px (each element inside its own container, not only inside the viewport), and the labels the user reads.
- Show each check failing on a deliberate mutation of the defect it guards.
- Never weaken an assertion, narrow coverage or skip a lane to get green.

## Reviews

- A reviewer hunts for what the builder missed: platforms not listed, fallback paths, phone layouts, timing edges, tests that pass with the bug present. Checking only the brief's list is not a review.
- A reviewer runs the feature the way a user would on the affected platform class and looks at the result.
- Classify every finding before requesting changes: **P0** (user-visible defect, audio/UI failure, data loss/corruption, privacy/security breach, crash in normal use) and **P1** (plausible race, restart, or disconnect failure in real use) block merge; **P2** (artificial fault-injection or extreme synthetic tail edges) should be logged as a follow-up rather than blocking the PR.
- Most PRs need 1-2 external review rounds (initial review, then a scoped check of those fixes). Going to 3-5 rounds is a judgement call reserved for genuine P0/P1 complexity in the change, not for chasing P2 edges or patching regressions in an earlier review patch.
- Do not introduce a new persistence or coordination surface (new marker directory, background thread, global registry, or lock) mid-review. Reuse an existing primitive, defer the edge as P2, or step back and redesign cleanly; when a feature genuinely needs new durable state, verify fencing, cross-process visibility, erase/restore, growth bounds, I/O errors, and resource lifetime up front.
- Verify small localized review fixes with deterministic tests and CI rather than repeating full re-reviews on tiny diffs.

## Pull requests

- Merge pull requests with regular merge commits by default (`method: "merge"`), preserving bisectable history and stacked-PR ancestry.
- Never squash-merge unless the owner explicitly asks for it on a specific PR.

## When a defect reaches the owner

It is a process failure. Add the test that would have caught it and the review check that was missing, and record both in the ledger (`docs/qa-ledger.md`).
