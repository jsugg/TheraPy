# QA ledger

Defects that reached the owner, the test added for each one, and the review check that was missing (see AGENTS.md).

## 2026-12-14: a long push-to-talk message was transcribed only up to about 35 s (ElevenLabs Scribe)

- **Seen:** a 49.25 s voice message (stored turn 292) was stored and archived in full, but its transcript ended mid-sentence after 31 words.
- **Cause:** `scribe_v3_live` commits on its own once about 35 s of audio is uncommitted, even with `commit_strategy=manual`, and a single session can then hold several committed segments. `ScribeSession` returned on the first committed transcript and closed the socket, so everything after it was lost. This happened on both paths: the whole-recording `transcribe` and the live `LiveScribe` tee.
- **Why the tests missed it:** the stand-in server (`tests/utils/scribe_server.py`) committed only when told to, which encoded our own assumption. Every streaming fixture was about 20 s long, below the server's limit.
- **Tests added** (`tests/suites/unit/test_scribe_stt.py`): 49, 70 and 120 s recordings and a 49 s live turn, run against a stand-in that commits on its own at 35 s, sends the two messages of a segment in either order, and throttles a commit that has nothing left to commit. The tests check that every segment's text reaches the transcript once and in order, that no commit carries more than 25 s, and that each window ends at its quietest 100 ms. Two more tests cover Scribe committing on its own inside a window and a release right after it does.
- **Missing review check:** for a streaming third-party API, test inputs longer than every server-side limit (segment, buffer, session). The stand-in must reproduce what the live service was seen to do at those limits, not only the documented happy path.

## 2026-12-14: erasure kept matching HTML originals and deleted unrelated ones (Companion Memory R22 to R24)

- **Seen:** for ten one-word HTML worksheets checked in Chromium, Firefox and WebKit at 320 to 1024 px, a `never_store` rule kept three originals that showed the word and deleted seven that hid it (R24 P1 #2). R22 and R23 failed the same way on other worksheets.
- **Cause:** erasure decided from a Python emulation of browser CSS (cascade layers, `@supports`, media queries, selectors, custom properties). Each round fixed the examples found and the next review found new ones.
- **Contract change (owner-approved 1A):** an HTML original matches a rule when the rule's words appear in any unit of its source text: every text node whatever its styles or `hidden` state, including `template`, `noscript`, closed `details`, `title` and `textarea`; readable attributes (`alt`, `title`, `placeholder`, `value`, `label`, `aria-*` text, `abbr`, description and social `meta`); CSS `content:` strings; JSON-LD string values. Script code, style rules, comments, tag and attribute names, `class`, `id`, links and `data-*` never match. Units never join, so `<p>Car</p><p>pet</p>` does not match "Carpet". Paragraphs come from document structure only. `ERASURE_TEXT_VERSION` and `HTML_BLOCK_PRODUCER_VERSION` are separate, the preview approval binds the erasure version, and the confirmation sheet says HTML files are checked against all of their text, including hidden text.
- **Tests added:** `test_r25_source_text_erasure_version_split_and_preview_binding` (the R24 worksheets, match and survival controls checked on disk and in the export, paragraphs as erasure units, version split, preview count and binding) and `test_never_store_preview_says_html_files_are_checked_against_all_their_text` (EN/ES/PT at 320 px). Earlier rounds' CSS-visibility expectations now state the source-text contract.
- **Missing review check:** when fixes to a heuristic keep producing new counterexamples, stop and question the approach before certifying another revision.

## 2026-12-14: a deferred Delete from an older tab removed a different restored file (R24 P1 #1)

- **Cause:** HTTP Delete treated the document token as optional, so an R23 tab's tokenless Delete removed whatever a restore had put at that ID. A same-byte re-upload under the same clock also kept its token.
- **Contract change:** `DELETE /api/research/{id}` requires `expected_document_token`. A missing or stale token returns 409 and changes nothing; an unknown ID returns 404. Every upload and re-upload records a new `document_incarnation`, which the token includes. The CLI delete is unchanged.
- **Tests added:** frozen-clock re-upload, stale and tokenless Delete, absent ID and a successful Delete in `test_r25_document_tokens_provenance_ambiguity_and_linear_placement`; a successful Delete in the browser, checked in the list, on disk and in the export (`test_research_editor_and_delete_refuse_a_document_replaced_by_restore`).
- **Missing review check:** run a frozen older client against the new server for every destructive action, not only for Save.

## 2026-12-14: a newly shown paragraph displaced an earlier correction (R24 P1 #3)

- **Cause:** corrections saved before `generated_text` existed were placed proportionally inside unequal runs of changed paragraphs, overwriting an unrelated paragraph, and the placement rescanned the run for every correction.
- **Fix:** a correction replaces a paragraph only when the text it replaced is known (recorded, or rebuilt by the frozen release-base extractor when it reproduces every other stored paragraph) or when both runs have the same length. Otherwise every new paragraph is kept and the correction follows as its own paragraph under a new anchor. Placement is a single pass.
- **Tests added:** two real edits before export, then upgrade and restore with a paragraph revealed before and after the correction; release-base recovery and its rejection; R23-style corrections beside an inserted paragraph; 600 against 1,200 corrections within 2.5 times the traced work.
- **Missing review check:** make a real correction through the API before export in every migration test, so provenance is not seeded by hand.

## 2026-12-14: reversed names that differ only by accents confirmed the wrong person (R24 P1 #4)

- **Cause:** the role check only recognized capitalized names and split `A. Peña` at the initial's period.
- **Fix:** any word spelled two ways that fold to the same letters, outside a closed list of Spanish and Portuguese function words, must appear in the same order in the claim and the reply, for delivery and for receipts recorded by earlier builds. Sentences no longer split after titles or initials.
- **Tests added:** `test_r25_accent_distinguished_people_never_confirm_each_other` (lower-case, initialed and titled names, NFC and NFD, EN/ES/PT, aligned, reversed, earlier receipts, single-name accent drift).
- **Missing review check:** vary case, initials and normalization form for every name-matching fixture.

## 2026-12-14: a long filename ran past its recovery button on phones (R24 P2 #5)

- **Fix:** draft buttons, document titles and detail lines wrap unbroken names.
- **Tests added:** `test_a_draft_named_for_a_long_filename_stays_inside_its_button` (320, 414 and 1024 px; every text fragment inside the button, the button inside its row, no page overflow, the draft opens and selects).
- **Missing review check:** measure the text's own rectangles, not only the control's box.

## Open: a restore leaves the previous generation's research files on disk

Found while adding the successful-Delete check; present on the R24 candidate too. Each restore writes its files to a new `research/sources/.restore-*` directory and never removes the files the replaced database referenced, so deleted or replaced originals stay on disk after a later Delete. Exports and the library do not show them. Needs its own fix and test.
