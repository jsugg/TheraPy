# Nightly backup after R79

INFERRED: Install only after the closing review and the synthetic netcup2 rehearsal pass. Nothing here authorizes a live deployment. The live checkout is never used as an executable installation or modified by these commands.

VERIFIED: The producer reuses the shipped `DataSovereignty.export_json` serializer through a constructor-free reader. SQLite opens the source with `mode=ro`, copies a consistent view into memory, closes the source, and exports from that memory copy. It neither migrates storage nor starts outreach or other services. With both WAL sidecars present, use SQLite’s native read-only opening. A stopped, checkpointed WAL source with no SHM and no WAL bytes can be read with `immutable=1`. Accept that result only if the main file, its parent directory and any zero-byte WAL keep the same inode and timestamps, file sizes are unchanged, and SHM is still absent. Directory timestamps catch a writer that creates and removes sidecars between the two checks. Discard changed reads and try at most three times. Unpaired, nonempty WAL data fails as `SOURCE_UNSAFE_WAL`. A blocked reader fails as `SOURCE_SNAPSHOT_TIMEOUT`. These outcomes alert and publish nothing. The separate diagnostics file is a validated, portable SQLite image assembled in RAM. Owner and diagnostics capture times differ.

VERIFIED: The logical export contains the app's owner tables, referenced recordings/research files and exported owner keys. It omits the separate diagnostics journal, unreferenced files, embeddings/models and internal fields omitted by the app export. The journal is the second encrypted artifact. This is not a raw-volume backup. Restore applies the saved export, with the app's documented recovery normalization, and never replays later deletions. The separate deletion-recorder contract remains `army/from-cheetah/CONTROL-contract.md`; transfer receipts do not satisfy that contract by themselves.

VERIFIED: Source reserve is 12 GiB. Source DB/WAL/media and each journal snapshot have a 64 MiB bound. JSON has a 128 MiB bound and passes the shipped restore validator. The combined plaintext pair must fit 64 MiB before encryption, so its sixfold drill allowance fits the 512 MiB runtime. Growth past a bound fails and alerts before publication. These are support limits, not a retention policy. Completed ciphertext never expires.

## Owner steps

1. Approve the dedicated account, root-owned release and restricted jail, read-only source bind, sole read/search capability, private runtime, destination and receiver restrictions, and exact unit files. Approve the full before/after ACL for the recorded source inode and its undo. Decide separately on installing the ACL tools if needed.
2. In an unrecorded terminal, check that you can retrieve the age key from your password manager and paper copy. Compare the full public recipient with the installer's copy. Decrypt the synthetic canary and return only the challenge.
3. Witness the restricted-SSH pilot and the test alert arriving on your phone.
4. Personally unlock the first real restore drill in your unrecorded terminal. Record the successful result, run ID and date.
5. Review the separate timer preview after the pilot, alert and first real drill. Decide whether to enable the 03:30 and 04:30 UTC timers.

### Key and drill commands

INFERRED: Use your own workstation and an unrecorded terminal. Install age there if needed, obtain the reviewed `scripts/backup_owner_key.py`, then run:

```sh
python3 backup_owner_key.py --unrecorded-owner-workstation --public-output therapy-backup-recipient.txt
```

VERIFIED: The command generates the identity through an anonymous pipe, displays it once to you, and asks you to retrieve and type the private line from both your password manager and your paper copy. It writes only the public recipient. It creates no private-key file, temporary or permanent. It does not promise erasure of your workstation's terminal scrollback or interpreter allocations. Do not run it in an agent terminal, recorded session or on either server.

INFERRED: Give the installer only the complete `age1...` public line. Compare the full line independently. The installer pins it at root-owned `/etc/therapy-backup/recipient.txt`. Keep old private identities for old archives. Loss of the matching identity makes those archives unreadable.

INFERRED: Before any real-data export, the installer creates a synthetic canary in the exact versioned directory from the preview. Use the release name as the version unless the preview specified `--canary-version`:

```sh
/opt/therapy-backup/current/.venv/bin/python -I /opt/therapy-backup/current/scripts/backup_nightly.py canary --recipient-file /etc/therapy-backup/recipient.txt --directory /var/lib/therapy-backup/canary-KEY_VERSION
```

INFERRED: Bring only `canary.age` to your workstation with your normal fleet access. Run `python3 backup_owner_key.py --unrecorded-owner-workstation --decrypt-canary canary.age`. It reads the identity at a hidden prompt and supplies it through an anonymous pipe. Give the installer the resulting 64-character random challenge, not your identity. The installer feeds that response on stdin to `confirm-canary --directory ... --proof /etc/therapy-backup/recipient-proof.json`, then sets proof ownership root:root and mode 0644. A missing proof or a proof for another recipient stops export before data is read. Repeat this on rotation. The canary holds no conversations. The public canary digest and recipient can remain in the proof.

INFERRED: After installation, use your own ordinary SSH terminal on netcup. Do not type the identity through sudo, a session recorder, the agent, an environment variable, command argument or file. The lead first downloads one complete ciphertext run into a private directory, binds that directory read-only at `/ciphertext` in the drill unit, and starts only `therapy-backup-drill.socket`. That administrative work finishes before you type the key. Then run:

```sh
/opt/therapy-backup/current/.venv/bin/python -I /opt/therapy-backup/current/scripts/backup_nightly.py drill-connect --unrecorded-terminal
```

VERIFIED: The connector refuses noninteractive input and active unblocked swap. It protects its memory before opening the hidden prompt. A fixed 256-byte locked, non-dumpable identity buffer is sent through a local Unix socket. The socket starts an unprivileged worker with no live-source bind, no capability and no network. The worker decrypts into anonymous memory, restores only in its private `noswap` tmpfs, validates journal schema/integrity and compares restored tables/file hashes. It wipes its owned key buffer and scratch before sending `ok: true`. Manager namespace teardown removes runtime files even after SIGKILL. No claim is made that every kernel, age or Python allocation has been overwritten.

INFERRED: Expect one JSON verdict with `ok: true`. A failure is not a passed drill. The lead stops the drill socket afterwards and removes only the fetched ciphertext copy, retaining the destination archive. Run this before trusting the first real generation, monthly, and after key/format changes. Keep a dated owner-confirmed drill record separately from transfer freshness.

## Destination and receiver

VERIFIED: Primary is the owner's chosen cloud-wsl-hp. Latest check found 850 GiB available, eight CPUs, Linux WSL2, active SSH, and a WSL start time of 2026-11-23 07:55 UTC. Earlier read-only Windows configuration checks found sleep disabled and the WSL keepalive triggered at interactive logon. Recovery before Windows logon after an unattended reboot was not tested or established. No restart was performed.

INFERRED: Use one primary. Netcup2 is wiped/reserved for certification and adds no dependable sole second copy. The borrowed CI machines have no permanent custody commitment; mac-jp sleeps. A missed Cloud PC run alerts the owner. No Windows startup changes are part of this build.

INFERRED: Provision a dedicated non-root receiver account and root-owned code/config under `/opt/therapy-backup-receiver`. Give the archive filesystem a fixed 8 GiB ceiling, with a 7 GiB protocol budget including incoming/staged/completed data and a 64 MiB filesystem free-space reserve. Start with an empty root at `/home/dev/backup/therapy`, separate from SER. A dedicated filesystem, rather than only application accounting, bounds a stolen upload key. Never expire history to stay under the cap; alert and enlarge it or choose another destination. The receiver permits one session under a nonblocking flock and the forced command has an external deadline.

INFERRED: Proposed receiver setup, run later on the destination after checking/refusing existing files:

```sh
sudo useradd --system --home-dir /var/lib/therapy-backup-receiver --shell /bin/sh therapy-backup
sudo install -d -o root -g root -m 0755 /var/lib/therapy-backup-receiver
sudo install -d -o therapy-backup -g therapy-backup -m 0700 /home/dev/backup/therapy
sudo truncate -s 8G /var/lib/therapy-backup-receiver/archive.img
sudo mkfs.ext4 -F -m 0 /var/lib/therapy-backup-receiver/archive.img
sudo mount -o loop,nodev,nosuid,noexec /var/lib/therapy-backup-receiver/archive.img /home/dev/backup/therapy
sudo chown therapy-backup:therapy-backup /home/dev/backup/therapy
sudo chmod 0700 /home/dev/backup/therapy
```

INFERRED: Refuse this sequence if any account/path already exists without a reviewed migration, if the target is nonempty, if space is insufficient, or if any archive mount is absent. Add the exact mount to a new systemd mount unit and make the SSH forced command refuse a missing mount before accepting a request. Receiver public pin, interpreter, dependencies, ancestors and forced-command wrapper must all be root-owned and not writable by either upload account or developer. An absent archive mount must never fall back to the underlying unbounded directory.

INFERRED: Install one root-owned `authorized_keys` entry in the receiver's root-owned home. Keep the entry separate from other users' keys. Replace the placeholders only with the verified source tailnet address and the generated upload PUBLIC key:

```text
restrict,from="NETCUP_TAILNET_IP",command="/usr/bin/timeout --signal=KILL 615 /usr/bin/taskset -c 4-7 /usr/bin/nice -n 19 /usr/bin/ionice -c 3 /opt/therapy-backup-receiver/current/receive" ssh-ed25519 UPLOAD_PUBLIC_KEY
```

INFERRED: The root-owned `receive` wrapper checks `mountpoint -q /home/dev/backup/therapy` and invokes the installed CLI `receive --root /home/dev/backup/therapy --producer-public /etc/therapy-backup-receiver/producer.pub --max-total-bytes 7516192768 --filesystem-uuid VERIFIED_UUID --filesystem-max-bytes 8589934592`. It must not accept any requested command/path. Test actual sshd forced-command identity and the source address before a real upload. The only destination key material is the producer's public signing pin and the SSH authorized public key. The age private identity never resides there.

VERIFIED: The receiver checks the age format header, producer signature, and archive sizes and SHA-256 digests. It verifies the stored files before atomically publishing a synced marker with the run ID, sizes and digests. Status checks the marker and both archive files. An empty or mismatched marker produces a freshness alert. An identical retry can repair the marker. A post-publication sync error without the committed marker is not fresh. It never deletes/overwrites a completed different generation. A stolen upload key cannot sign a fresh pair. A fully compromised producer can; that is a different boundary. Neither hashing nor signatures prove owner decryptability. Only the owner drill does.

## Reviewed source installation and confirmation

INFERRED: Run the planner from a verified root-owned copy of the reviewed script. Use read access sufficient to inspect the source ACL. The command prints the proposal and stops:

```sh
sudo python3 /path/to/root-owned-review-copy/backup_install.py --release /opt/therapy-backup/releases/REVIEWED_HEAD --volume-parent /var/lib/docker/volumes/therapy_therapy-data --destination-ip VERIFIED_CLOUD_TAILNET_IP
```

INFERRED: The owner must confirm these exact changes before a live install: create the `therapy-backup` system account; create root-owned release/config/jail paths; bind the single Docker volume parent read-only inside the unit; grant only `CAP_DAC_READ_SEARCH` within that jail; create private runtime mounts; install the listed units and one tailnet address allow rule. The source bind, database, WAL and SHM stay read-only. SQLite 3.53.1 on netcup2 required ordinary search access to the working directory even with `CAP_DAC_READ_SEARCH`. The mode-0700 live `_data` therefore needs the approved reader-only `--x` directory ACL before installation. The jailed parent bind sees a replacement `_data` inode without remounting. A replacement mode-0700 directory must carry or reacquire the same ACL before the next active WAL backup. The producer checks that the selected source directory was not replaced during capture; if it was, that attempt fails. This is not permission to change the app's restore code.

INFERRED: After that confirmation, the installer performs the following ordered steps. Refuse every unexpected existing file/account. For an upgrade, preserve the previous symlink target, unit/config bytes and modes before changes; do not overwrite an unknown installation.

1. Copy the reviewed source archive into a NEW `/opt/therapy-backup/releases/REVIEWED_HEAD`, owned root:root. Build its environment as root with a root-owned uv cache and `UV_PYTHON_INSTALL_DIR=/opt/therapy-backup/python`, then run `uv sync --locked --no-dev --no-editable --link-mode copy --python 3.12`. The Python target stays inside the bind-mounted `/opt/therapy-backup` tree. Set `umask 022` before unpacking/building and remove group/other write permissions from the new release before activating it. A user-owned Python target or uv cache hardlink is forbidden. Check every executable/import/dependency and symlink ancestor is root-owned and has no group/other write. Compile `memory_guard.c` into that release as `memory-guard.so` with `cc -shared -fPIC -O2 -Wall -Wextra -Werror`. Confirm the installed age executable uses the dynamic loader (`readelf -l /usr/bin/age`) and prove its preload guard in the synthetic service run. Never import the live checkout or its `.env`.
2. Run `sudo useradd --system --user-group --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin therapy-backup` and root-owned `/var/lib/therapy-backup/jail`. Populate only mountpoint directories plus `/bin -> usr/bin`, `/lib -> usr/lib`, `/lib64 -> usr/lib64`. Create `/tmp` and `/var/tmp` inside the jail. Add minimal root-owned passwd/group entries for the reader inside the jail because SSH needs its UID entry. Bind `/usr`, the root-owned release tree and `/etc/therapy-backup` read-only. Mount API filesystems with `ProtectProc=invisible`. Use a private, read-only `/dev` with only null, zero and random devices bound in. Only the reader runs under its dedicated UID. Netcup uses systemd 255, so the units do not use `PrivatePIDs`. Deny file-handle/mount/debug syscalls and namespace creation. Make /tmp and /var/tmp read-only and deny access to /dev/shm; only /run/therapy-backup is writable.
3. Create root-owned `/etc/therapy-backup`. Install the confirmed public recipient/proof and verified host pin. Generate separate passwordless SSH upload and Ed25519 producer-signing credentials. These are machine service credentials, not the owner's age identity. Store source secrets root:therapy-backup mode 0640. Give the checker only its root:juan mode-0640 SSH credential copy. Install only the producer PUBLIC signing pin at the receiver. Preserve the source credentials across a code upgrade.
4. Render `therapy-nightly-backup.service` and `therapy-backup-drill@.service` with the reader's numeric UID/GID. Replace the destination placeholder with the verified tailnet IP. Add `BindReadOnlyPaths=/var/lib/docker/volumes/therapy_therapy-data:/source` and `IPAddressAllow=IP/32` for IPv4, or `/128` for IPv6, to the producer drop-in. For the drill, bind only the selected ciphertext run to `/ciphertext`. No source bind is permitted in the drill. Render freshness with the same IP and set socket ownership to the actual owner account. `MemorySwapMax=0`, `noswap` runtime, preloaded guard and `NoNewPrivileges=yes` are required, not optional fallbacks.
5. Save the successful full install preview as root-owned mode 0600 `/etc/therapy-backup/source-acl.json`. It records the directory device and inode, both full ACLs, both effective-permission tables, and the displayed mode change. The preview accepts a mask change only when every existing entry keeps the same effective permissions and the sole new effective right is search for the dedicated reader. A plain `0700` directory can become `0710` while the owning group still has effective `---`. The displayed group bits now show the ACL mask. A change that grants search to a previously masked user is refused. Netcup lacked the distribution's ACL tools during review. Ask the owner before installing that package. Apply only the exact ACL the owner approved:

   ```sh
   sudo python3 /opt/therapy-backup/releases/REVIEWED_HEAD/scripts/backup_install.py --apply-acl /etc/therapy-backup/source-acl.json --owner-confirmed
   ```

   Apply checks the recorded inode and rechecks both the ACL and mode before and after writing. Coordinate with the administrator to avoid simultaneous ACL edits. Preview again if a restore replaces `_data`.

6. Install only new unit files from this directory and their new drop-ins. Run `systemd-analyze verify` on the rendered units. Atomically switch `/opt/therapy-backup/current` using `backup_install.switch_release`, which creates a sibling link and replaces the link itself. Record the old target. Run `systemctl daemon-reload`. Leave both timers disabled.
7. Complete the synthetic canary proof and actual restricted-key pilot. Verify effective SSH options, the sole host pin, source address, receiver identity, storage cap and mount, one-session lock, write deadline, duplicate retry and signature rejection. Trigger the service's unavailable/stalled-receiver failures and observe the owner's phone notification from the actual alert/check service context. Only after the owner receives that notification and the closing review permits it, produce the first real generation and run the owner's drill. Leave both timers disabled.

8. Record the owner's witnessed pilot and phone alert and their successful first real drill. Use `ssh_pilot: true`, `phone_alert: true`, and a `first_real_drill` object containing `ok: true` and the actual `run_id` in the installation ledger. Run the second preview and stop for a separate decision:

   ```sh
   python3 /opt/therapy-backup/current/scripts/backup_install.py --preview-timers /path/to/owner-witness.json
   ```

   The preview only prints the schedule and enable command. After the owner's separate approval, record that decision and run `sudo systemctl enable --now therapy-nightly-backup.timer therapy-backup-freshness.timer`.

VERIFIED: The producer has no general network except its one allowed destination IP, no capabilities beyond read/search in the jail, and no source writes. It uses `ssh -F /dev/null`, the explicit identity, sole user pin, no global pin, no agent/control sockets or forwarding. The producer's `OnFailure` invokes a separate ordinary-user alert service. The checker bounds status to 15 seconds, leaving time for `jnet notify` and a service-level failure alert inside its 120-second service limit. A healthy status is only signed transfer freshness at the daily check, not a continuous 24-hour SLA or a decryption result.

INFERRED: Alerts use the owner's existing `jnet notify` ntfy phone route. Failure to deliver leaves the alert/check service failed; test that route at installation. A disabled timer cannot monitor itself. If the destination is down for a week, fail and alert daily, retain all existing backups, and never expire a conversation history. No persistent source plaintext backlog is created. Source ENOSPC/reserve exhaustion stops before export. Partial destination uploads do not count; incoming bytes consume the cap. Loss of the owner key makes matching archives unreadable.

## Undo and upgrade

INFERRED: Undo in reverse order, using the install ledger and exact files created. Never remove existing ciphertext history, SER files, an old owner recovery identity, an unrelated SSH entry or an earlier installation.

1. Disable/stop only the two new timers and jobs, stop the drill socket and its exact instances. Stop the new alert/check job if active. Confirm no worker or receiver session remains. This destroys private runtime mounts. Remove only the selected local drill download and abandoned ciphertext staging whose run is not needed; never delete the retained destination generation.
2. Atomically switch `current` back to the recorded old release for an upgrade. Restore the saved unit/drop-in/config bytes and modes, reload systemd, and restore the previous enabled-state ledger. For a first installation, remove the new symlink after the jobs stop. Keep the reviewed release until its ACL undo step has finished and no process uses it.
3. If this installation set the source-directory ACL, run `sudo python3 /opt/therapy-backup/releases/REVIEWED_HEAD/scripts/backup_install.py --undo-acl /etc/therapy-backup/source-acl.json --owner-confirmed` before removing the reviewed release or ledger. Undo checks the recorded inode, full post-install ACL and mode before restoring the exact old ACL and mode, with no mask entry if there was none before. A replacement directory or intervening ACL edit requires a separate review. Remove only new, unused units, jail files and source credentials. Remove the matching authorized public key on the destination. Remove the exact versioned canary directory and its `canary.age` and `challenge.json` only if the ledger shows this installation created them and no retained proof setup needs them.

4. Stop the dedicated receiver and unmount its archive filesystem only after sessions end. Preserve `archive.img`, containing all completed encrypted history, and its root-owned mount definition until the owner chooses the replacement location. Remove new receiver executable/config/account access only after preservation is independently checked. Do not remove the image or any completed backup as cleanup.
5. Delete a newly created unused system account only if the ledger shows this installation created it and no files/services need it. Remove the root uv/Python cache only when no remaining release uses it. Confirm the restored symlink, previous unit states, source hashes/permissions and absence of new temporary/private runtime files. No app restart is required.

INFERRED: A code upgrade uses a new root-owned release and atomic pointer replacement, preserves keys/proof/history, and repeats targeted tests plus a synthetic canary/drill. A key rotation is separate and requires a new owner proof before the next real export. Keep old keys and old archives indefinitely.
