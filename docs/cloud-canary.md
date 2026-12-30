# Single-match and event canary

## Non-billing rehearsal

Use an isolated disposable Git worktree. Never run the rehearsal in the configured scorer checkout. The script refuses an existing scorer database or cloud queue. Use the configured scorer's Python runtime with the disposable worktree as the current directory. Do not copy credentials, databases, cloud jobs or generated replays.

1. Include the pending backend sources and executable deployment scripts. Hydrate the required Git LFS weights and make the existing local SAM 3 checkpoint available. Copy the three reviewed camera versions, three calibration status JSON files and composite layout for 2026casnd to the disposable checkout's web/uploads directory. Check all six hand labels under data/eval/ground_truth/2026casnd_qm14.
2. In the configured checkout run `./parallax dev gpu evaluation --mode production --match 2026casnd_qm14 --jarvis-vm --json`. Verify the live on-demand IN2 L4 is still offered at $0.44/hour. Without VM mode, use a container inventory refresh and omit the VM flag on the rehearsal too. Supply neither an alternative purchase option nor a fallback provider.
3. In the disposable worktree use the absolute path of the configured scorer's Python interpreter as PYTHON. The existing launcher store must resolve the TBA key. The Jarvis CLI must already be signed in and the native confirmation must match that account.

```sh
export PATH="$HOME/.local/bin:$HOME/.deno/bin:$PATH"
"$PYTHON" -m launcher dev prepare 2026casnd_qm14
HF_HUB_OFFLINE=1 YOLO_OFFLINE=true "$PYTHON" -m scripts.cloud_canary_preflight --vm
```

The rehearsal opens an isolated loopback server on a free port. The real API loads the event, checks operator-reviewed calibration, validates the offer and persists a queue entry in a temporary directory. The rehearsal drives dispatch and worker logic in process. It reads fresh TBA data, stages archives and imports the unpacked application locally. It uses a read-only Jarvis command allowlist and intentionally interrupts both jobs at the key generation boundary. Two failed job records are expected here. Only the final PASS indicates success.

The watch receives just one real TBA result. The script first hides the video field, then reveals it on a subsequent poll and temporarily moves the cached clip aside. It verifies one submission, an actual redownload, matching bytes and no duplicate submission. It can shorten the retry delay in its disposable queue. This tests controlled arrival of an existing recording. It cannot establish when TBA or YouTube will publish a new match. The script has no paid mode.

Only the disposable rehearsal permits local checkpoint fallback when
`HF_HUB_OFFLINE=1`. It cannot register a key or start a rental. For live
checks use a separate scorer environment with Hub access and leave fallback
disabled to require a verified download before provisioning.

## Live acceptance after separate authorization

- Wait for idle compute and refresh production quotes. Use two separate pristine test databases and queues on loopback, one per standard full-match run. Keep the same recording and approved hardware for the pair. Never authorize a production watch. Do not reuse the rehearsal's failed job records.
- Submit one manual 60-minute run. Before any second rental confirm the provider has removed the first machine and its temporary key. Check the replay API and summary. Stop on failed cleanup, import failure, degraded tracking or missing final labels.
- Start a separate watch restricted to 2026casnd_qm14 using the controlled one-row TBA feed. Set backlog false, a 60-minute timer, a 44-cent compute allowance and the shortest supported watch window. Confirm one reservation maximum, no initial dispatch and one dispatch after the video arrives. Let the normal polling interval run. Stop the watch after the single result. No automatic paid retries.
- Keep an independent local monitor awake. Scope fallback cleanup to each verified account, random job name and machine ID. Intervene by 65 minutes from provisioning or sooner if cost exposure requires it. Confirm disappearance and key removal on every exit path. Native AutoPause alone has previously missed its deadline. No local cutoff can guarantee the provider invoice during connectivity loss.
- Read the returned replay and metadata, including window label aborts, request errors, lineup failures and tracker fallback. Verify six ground-truth tracks and matching recording fingerprint before evaluating with `./parallax dev evaluate --name RUN_NAME`. Record correct and incorrect IDs, coverage, sample count, final latency, rental duration, reported charges and cleanup state. Retain the successful job and replay evidence privately for planner reuse.
