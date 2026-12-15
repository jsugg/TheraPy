# QA ledger

## Wave 0 R21

| Defect | Regression check | Review check |
| --- | --- | --- |
| A linked observation satisfied a second identical recording during restore. | Restore unsealed archives with linked and unlinked row shortages. Require HTTP 422, the same generation, and all live observations and links. | Count archive rows once and reserve source links before matching. |
| A purge predating a recording excused a missing observation. | Restore an unsealed archive after two purges straddling the missing recording. Require HTTP 422 with the live export intact. | Establish that the matching purge happened at or after the turn. |
| Retention lost evidence that an older retry could have written an unowned row. | Prune the keyed retry in both AC and BD writer histories, round-trip the backup, and confirm the original rows stay unassigned. | Discard the retry row via ordinary retention before replaying the remaining turns. |
| Cold export reported SQLite contention as a migration failure. | Hold a writer before CLI and first HTTP export. Check retry output, HTTP 503, recovery after unlock, and a distinct SQLite error. | Start with cold service construction in both HTTP configurations. |
| Legacy purge digests erased an obligation when whitespace differed. | Replay literal and historical digests with spaces and tabs. Check the historical warning, durable pending evidence, and withheld observation through restore and retries. | Test both a possible exact match and a whitespace collision. |
| Long purge matching blocked new sessions. | Pause the matcher on an 8,000-character recording, create a session, then change the purge watermark. Also replay a restored generation that reuses the same event ID. Check late CJK and threefold case-folded matches. | Prove a writer can commit during matching and a changed generation or watermark forces a fresh decision. |
