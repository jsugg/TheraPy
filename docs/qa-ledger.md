# QA ledger

## Wave 0 supported upgrade sources

Wave 0 supports upgrades from shipped `main` and restores of its backups. Unreleased intermediate branch commits are outside this contract.

| Defect | Regression check | Review and mutation check |
| --- | --- | --- |
| A missing key let graph writes bypass shipped deletion digests and create a replacement key. Restore could activate an archive with digests and no key. | `test_shipped_graph_tombstones_block_writes_until_original_key_returns` and `test_restore_shipped_graph_tombstones_requires_archived_key` cover schema v7 from `3924bb9e`. The graph remains readable, a deleted node and endpoint-stable edge stay suppressed after recovery, and invalid backup uploads preserve the destination. | Remove the missing-key guard from admission, then separately from key creation. Each mutation must fail the write or unchanged-state assertion. Bypass key validation for archives with tombstones and require the restore rejection assertion to fail. |
| Restore could pair current deletion digests with a different 32-byte key. | `test_restore_rejects_same_length_wrong_key_before_opening_destination` flips one key byte and expects HTTP 422 before the destination is opened. `test_restore_keyless_fresh_graph_stays_lazy_until_first_keyed_write` covers fresh archives. | Skip the archive fingerprint comparison and require the same-length substitution test to fail. Older backups have no fingerprint, so their included 32-byte key is the available evidence. |

## Wave 0 R25

| R24 defect and root cause | Regression check | Review check |
| --- | --- | --- |
| An older writer accepted text under an active rule and removed the rule without changing the purge watermark. The seal tracked no user-turn watermark. | `test_r25_older_writer_invalidates_current_turn_watermark` checks CLI export, HTTP export and HTTP retry as independent first entries. | Let the current build seal first, then let the older executable accept and withdraw on the same volume. Verify the first response and another retry. |
| Live repair and restore trusted observations an older writer had already materialized. | `test_r25_rechecks_previously_materialized_observations` checks inbox-first repair, linked and unlinked rows, missing archive key rejection, the warning, transcript, WAV bytes, and the unrelated source link. | Upgrade a native database after the old exporter has written its inbox. Restore that export into a fresh volume and retry the protected turn. |
| Model construction replaced a missing key before historical repair. A same-length replacement could also pass key validation. | `test_r25_missing_key_stays_missing_during_repair`, `test_r25_replacement_key_is_created_after_repair` and `test_r25_same_length_key_change_reconciles_or_refuses` exercise read-first paths, a boundary write rollback after key creation, and both established and legacy keys. | Delete the key before the first graph read, direct retry and startup. Repeat the graph read with test mode disabled. Flip one bit before and after identity was established, then restore the original bytes. |
| A seal watermark larger than the data let repair skip current history. | `test_r25_impossible_seal_watermark_rechecks_all_events` injects ahead and negative values in both watermark columns. | Change one watermark in a current-version seal. Require reconciliation of the affected observation and preservation of the unrelated link and audio. |
| Full repair after a legitimate current write could misread an old unknown withdrawal. | `test_r25_current_writer_keeps_post_withdrawal_observation_through_restore` checks text, voice, session deletion and a backup round trip. | Accept a matching turn after an old rule was removed and after sealing. Confirm its source link persists through export and restore. |

## Wave 0 R24

| Defect | Regression check | Review check |
| --- | --- | --- |
| A matching version-2 seal let pending turns bypass historical purges with unknown withdrawal times. | Seed a seal that covers the purge. Check the withheld turn, archive warning, and empty inbox after retries. Require the unrelated observation and its source link. | Replay native R18 to R20 volumes on first export and first HTTP retry, including with startup recovery bypassed. |
| A key read error marked pending turns recorded and advanced the seal. | Remove read permission from an existing tombstone key. Require CLI exit 1 and HTTP 500 with the turn pending and seal unadvanced. Restore permissions and verify recovery on export and HTTP retry. | Compare the turn and seal after each failed request. Check the recovered observation's source link. |

## Wave 0 R23

| Defect | Regression check | Review check |
| --- | --- | --- |
| Repair published turns accepted during an older privacy rule. R20 backup restore lost the withheld state. | Recover only turns after a known withdrawal. Withhold exact and whitespace matches when the withdrawal time is unknown. Restore an R20 backup and check the warning, transcript, audio and empty inbox after retry. Reject an unsealed R19 backup with a missing observation. | Interrupt acceptance before, during and after a rule. Check the inbox on first export and first retry in separate histories. |
| First upgrade marked unrelated pending turns recorded without writing an observation. | Remove the seal and withdrawal column from a knowledge schema 7 volume. Check the recovered observation and its source link on first export and first HTTP retry. | Start from a native R14 database with its own pending marker. |
| The memory CLI parsed arguments before checking the control format and hid the error. | Invoke export and `--help` on a format-1 volume. Check exit 1, the full diagnostic and the untouched volume. | Put a tripwire on parser construction. |
| Cold export reported unreadable storage as SQLite contention. | Remove database read permission. Check HTTP 500 and CLI exit 1. Restore permission and compare exported observations. | Repeat with an exclusive SQLite lock and require the separate retry response. |

## Wave 0 R22

| Defect | Regression check | Review check |
| --- | --- | --- |
| R20 export dropped the state of an observation withheld under a legacy rule. | Restore the R20 archive into a fresh root and retry the source turn. Check the transcript, whitespace warning, and empty inbox. | Export an R21 volume through R20 before restoring it. Inspect the inbox after retry. |
| A withdrawn rule suppressed a later pending observation. | Interrupt acceptance with pending turns on both sides of a purge. Direct export and HTTP retry each recover only the later turn. | Compare timestamps with offsets and microseconds. Verify that each recovery path runs first in its own history. |
| A cold export waited 30 seconds on an exclusive rollback-journal lock. | Require a CLI retry and HTTP 503 within 5 seconds, then export the original observation after unlock. A corrupt database still reports its own error. | Use a DELETE-journal database and its first export. The WAL path leaves the format reader unblocked. |

## Wave 0 R21

| Defect | Regression check | Review check |
| --- | --- | --- |
| A linked observation satisfied a second identical recording during restore. | Restore unsealed archives with linked and unlinked row shortages. Require HTTP 422, the same generation, and all live observations and links. | Count archive rows once and reserve source links before matching. |
| A purge predating a recording excused a missing observation. | Restore an unsealed archive after two purges straddling the missing recording. Require HTTP 422 with the live export intact. | Establish that the matching purge happened at or after the turn. |
| Retention lost evidence that an older retry could have written an unowned row. | Prune the keyed retry in both AC and BD writer histories, round-trip the backup, and confirm the original rows stay unassigned. | Discard the retry row via ordinary retention before replaying the remaining turns. |
| Cold export reported SQLite contention as a migration failure. | Hold a writer before CLI and first HTTP export. Check retry output, HTTP 503, recovery after unlock, and a distinct SQLite error. | Start with cold service construction in both HTTP configurations. |
| Legacy purge digests erased an obligation when whitespace differed. | Replay literal and historical digests with spaces and tabs. Check the historical warning, durable pending evidence, and withheld observation through restore and retries. | Test both a possible exact match and a whitespace collision. |
| Long purge matching blocked new sessions. | Pause the matcher on an 8,000-character recording, create a session, then change the purge watermark. Also replay a restored generation that reuses the same event ID. Check late CJK and threefold case-folded matches. | Prove a writer can commit during matching and a changed generation or watermark forces a fresh decision. |
