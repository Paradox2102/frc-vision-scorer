# GPU planning for Jarvis Labs and Lambda Cloud

## Provider setup

Use the authenticated Jarvis Labs CLI (`jl setup`) on the scorer's PATH.
For [Lambda Cloud](https://cloud.lambda.com/), set `LAMBDA_API_KEY` in the
scorer process environment or the private root `.env` with permissions 600.
Keep credentials out of source control, shell history, logs and browser code.
Check each account with `./parallax dev gpu inference --provider jarvis`
or `./parallax dev gpu inference --provider lambda`. These checks read live
rates and capacity without creating an instance.

## Native Jarvis AutoPause

Use [Settings → AutoPause](https://jarvislabs.ai/dashboard?settings=autopause)
on the same account as `jl`. Enable it, enter **1** custom hour, save, and
reload to confirm. This affects **all instances**, even active training and
manual rentals. Runtime starts on launch or resume. A pause stops compute
billing but storage still costs money.

After verifying the dashboard, record the confirmation locally once. The
second command checks the current CLI account without changing anything.

```bash
python -m deploy.runpod.jarvis_native --confirm-one-hour
python -m deploy.runpod.jarvis_native
```

The installed CLI cannot read the dashboard timer. The confirmation stores
a hash of the account ID, the duration and the confirmation time in
`~/.config/parallax/jarvis-autopause.json`, shared by worktrees. Recheck
the dashboard if account settings change. Remove the confirmation before
disabling or changing AutoPause. A different CLI identity blocks new rentals.
Native mode takes precedence over AWS and SSH and needs neither service.

Choose a job limit of at most 60 minutes. The scorer's deadline includes
preparation. Jarvis starts its own one-hour clock at instance start, so the
two deadlines may differ. The scorer still destroys the rental on completion,
cancellation or timeout when online. Keep the originating checkout and its
private job records until release is confirmed.

On startup and every minute the scorer checks abandoned native jobs in
that checkout. It takes the original worker's exclusive lock and rereads
the job. A missing or busy lock blocks recovery. After the recorded job
deadline, the scorer destroys a matching running or paused rental. Before
the deadline, only a paused rental already marked for cleanup is eligible.
Other machine states are retried on later scans.

Recovery checks the account, random job name, GPU, spot mode and machine
ID. A lost create response requires the original public key to adopt an
ID. The scorer verifies disappearance and temporary key removal. Manual
rentals need manual cleanup. Restart the scorer when idle to load changes.

AutoPause may miss the one-hour deadline, as observed on an L4 VM. While
the scorer is offline, billing can continue until Jarvis pauses the rental
or the scorer reconnects and completes cleanup.

### Optional independent guards

Without a native confirmation, the [serverless AWS guard](../jarvis_timeout/README.md)
or the SSH guard below can enforce a separate destruction deadline. Set
`PARALLAX_JARVIS_GUARD_ARN` to use AWS instead of SSH. Failed arming blocks
rental. Neither guard changes the Jarvis account's AutoPause setting.

### Optional SSH guard

The SSH option requires an always-on Linux host independent of
the scorer, with a synchronized clock, Python 3.10+, systemd user services,
and a noninteractive `jl` login for the same account. Configure the guard
account with user lingering enabled so services survive logout. Ensure
`python3` and `jl` are on its noninteractive SSH PATH and the user service
can read the login. Verify the SSH host key independently before use.
Set `PARALLAX_JARVIS_GUARD_HOST` in the scorer process environment to that
trusted SSH alias and restart the scorer when idle. No checkout, agent
forwarding or copied scorer credentials are needed on the guard.

Check the guard without creating a rental, from the scorer environment.

```bash
ssh -oBatchMode=yes -oStrictHostKeyChecking=yes -oForwardAgent=no "$PARALLAX_JARVIS_GUARD_HOST" '
  set -eu
  test "$(loginctl show-user "$(id -u)" -p Linger --value)" = yes
  python3 --version
  systemd-run --user --quiet --collect --wait --pipe "$(command -v jl)" list --json >/dev/null
'
```

Before sending a create request, the provider checks that the independent
account sees the unique temporary key and no matching rental. It requires
acknowledgement of an active, transient service for the original job deadline.
A missing guard, failed SSH check, clock mismatch or failed launch blocks
provisioning. The scorer still releases promptly on completion or cancellation.
At timeout the guard checks the exact job name, retries destruction, confirms
absence and removes the matching provider key. It runs even after SSH disconnects.
The scorer can reconcile local files on return via the job's cleanup action.

This covers rentals created by the Parallax Jarvis provider. Existing machines
and manual CLI rentals are outside its scope. The guard must stay up through
cleanup. Rebooting it loses transient services. Jarvis outages and destruction
latency can delay release and billing can continue beyond the deadline.

## Compare providers before renting

Run from the configured scorer checkout. These commands check inventory
and cache local hand-label scores. They never submit a job or change a machine.

```bash
./parallax dev gpu inference --mode development --match 2026cur_qm8
./parallax dev gpu inference --mode production --match 2026cur_qm8
./parallax dev gpu evaluation --match 2026cur_qm8 --goal speed
./parallax dev gpu training --min-vram 48 --max-hourly 2
./parallax dev gpu inference --provider lambda --json
```

Auto checks both accounts independently. Use `--provider jarvis` or
`--provider lambda` to check only that account. The star marks the recommendation.
Only available USD offers qualify. On-demand is the default. Add `--allow-spot`
for interruptible work with a restart plan. The single-GPU memory floor is
24 GB for inference and replay generation for evaluation. Training defaults
to 48 GB as a planning assumption. Set `--min-vram` to the model and batch
requirement (at least 24 GB). Scoring an existing replay with
`./parallax dev evaluate` needs no rental.

### Choosing development or production hardware

Development is the default. It minimizes estimated compute cost or, with
`--goal speed`, elapsed time. Comparable accuracy breaks ties. Production
requires verified scores and ranks higher correct ID fraction first, then
lower wrong ID fraction, higher coverage, lower mean position error and
fewer misidentified robot-seconds. Cost or speed breaks remaining ties.
These are rankings of observed configurations. Revisions and judge memory
scheduling may differ across devices. One run is provisional.

For either mode, optional limits such as `--min-correct 0.62 --max-wrong 0.03`
require scores meeting both fractions. These are examples, not defaults.
If production or a limit requires evidence and no offer qualifies, the
planner returns no recommendation and exits 1. Training has no replay IDs
to score and ignores match results. It rejects production and ID limits.

The importer scores hand-labelled replays locally. Subsequent plans backfill
older runs from linked worktrees and refresh private, ignored summaries under
`.parallax-dev/accuracy/` when inputs, labels, replay or scorer change. The
planner reads the current checkout's ground truth and uses the same scoring
functions as `dev evaluate`. It skips failed or degraded results, alignment
warnings, missing final labels, nonstandard runs and unlabelled matches.
No scores are uploaded to providers.

Only compare like inputs. Each comparison group shares a match, recording
fingerprint, calibration, roster, processed sample count and settings except
judge memory scheduling. The planner uses the group covering the most
available devices. If several groups cover that same set, it takes medians
within each group and then across groups, giving each input equal weight.
If equally large groups cover different sets, narrow the plan with
`--match KEY` or `--provider`. Omitting `--match` uses historical labelled
matches as a reference for new events. JSON reports `accuracy.runs`,
`accuracy.processed` and the metrics separately from timing samples.
A missing score is unknown and never treated as a zero error rate.

### How the planner estimates cost

The default ranking uses the current hourly rate times median rental seconds
divided by 3600. Cloud rental times include setup and transfers between rental start and
release. Timed commands cover only the steps they run. It excludes storage, billing increments and interruption costs.
Measured offers come first. Unmeasured GPUs remain visible with no estimate.
If no eligible device has a timing, the default falls back to hourly rates.
`--goal speed` ranks measured devices by time and never falls back to price.
The command exits 1 when it cannot recommend a device.

The planner reads completed `.parallax-dev/cloud/*/job.json` records from
the current checkout and other worktrees registered with the same local Git
repository. It deduplicates job IDs and reports the sample count in
`history_samples`. History stays local. Removing a worktree removes its
cloud job snapshots from consideration. A separate clone has its own history.
A recovered replay can still contribute verified accuracy. Jobs with recorded
failures, pending key cleanup or release past the deadline contribute no rental
timing, even when the replay eventually imports successfully.

- Inference and evaluation use standard, single-match rentals with default
  options. Use `--match KEY` to restrict estimates to one recording. The
  default pools matches, so check the sample count and consider differences
  in duration, settings and software. Batch and parallel runs are excluded.
- Training uses successful `dev train` measurements and completed cloud
  records marked `"workload": "training"`. Only the requested profile
  qualifies. Omitting the profile selects only unprofiled runs.
- Estimates group regions and spot modes by provider, GPU or SKU and VRAM.
  To override an estimate for this invocation, supply measured seconds
  using the printed identifier, for example `--seconds jarvis/L4/24=1800`
  (illustrative only). Repeat for each device. Include setup and transfers.

The planner never provisions machines or changes queued jobs. On macOS,
fresh worktrees can reuse the Jarvis CLI login and Lambda Keychain entry
described in [AGENTS.md](../../AGENTS.md#gpu-selection).

### Record training times

Plan first. On an already authorized machine, wrap the existing foreground
training workflow in `dev train`. Use the device identifier of the machine
actually running the job, even if the recommendation was different. For
example, on a Jarvis A100 with 40 GB and prepared S4 data:

```bash
./parallax dev gpu training --min-vram 40 --training-profile s4-robot-v1
./parallax dev train --device jarvis/A100/40 --training-profile s4-robot-v1 -- \
  .venv/bin/python -m scripts.teacher.students.embedder train --name s4_robot --detectors robot
./parallax dev gpu training --min-vram 40 --training-profile s4-robot-v1
```

The middle command executes the supplied program from the checkout root.
It does not select hardware, rent a machine or verify the device label.
For remote jobs, run the wrapper in the scorer checkout around a blocking
SSH command or script that returns the training exit status. Include setup,
transfers and cleanup inside that script to estimate the whole rental.
A background submission measures only submission time. Changing the model,
data, batch, schedule or timed steps requires a different profile. Use a
short nonsecret name containing letters, numbers, dots, underscores or hyphens.

Only an exit status of zero publishes a timing. The recorder stores the
device, profile and elapsed seconds in private JSON files under
`parallax-training/` in the local Git common directory. Linked worktrees
share these records even after the originating worktree is removed.
Commands, credentials and output are excluded. Separate clones have separate
histories. Direct invocations outside the wrapper are not recorded.

# One reference match on Jarvis Labs

Use a dedicated Linux PyTorch container with direct SSH, a local Parallax
checkout and the Jarvis Labs CLI (`jl`, tested with 0.2.22). The runner uses
an existing container. It pauses that container after copying the result or
if the match or transfer fails. **A paused disk still costs money.** Keep the
client awake and connected. A killed client or network outage can prevent
cleanup, so set a provider-side auto-pause limit before renting.

## Prepare locally before renting

1. Install the [native application](../../docs/installation.md) and configure
   a Blue Alliance read key. Run `./parallax dev prepare 2026cur_qm8`.
2. Load Curie in the local scorer. In Calibrate, check the field overlay for
   each camera and correct or confirm each solution. Use the same broadcast
   and event layout on the remote scorer.
3. Run `uv tool install jarvislabs`, `jl setup` and `jl status`. Register the public
   half of your SSH key with Jarvis. Keep the private key and CLI token local.
4. Compare current single-GPU container rates. The filter requires 24 GB VRAM
   and 32 GB RAM. The first column is compute cost per hour in the provider's
   units. Storage is additional. Spot capacity can disappear mid-match.

```bash
.venv/bin/python deploy/runpod/jarvis.py rates
.venv/bin/python deploy/runpod/jarvis.py rates --spot
```

For example, if L4 spot capacity is available in IN2 and you accept its rate,
run `jl create --gpu L4 --region IN2 --storage 100 --spot --name parallax-qm8`.
Billing starts here. Record the machine ID. Verify the SSH host key and connect
as root using the direct IPv4 address from `jl get MACHINE_ID`. Keep the scorer
on loopback. If preparation fails, run `jl pause MACHINE_ID` yourself.

## Prepare the dedicated container

Use a fresh checkout of the same revision at `/home/frc` with the default Git
LFS files. Place the source MP4 at `data/videos/2026cur_qm8.mp4`. Copy the
confirmed `web/uploads/calibration_2026cur_*.json` and
`web/uploads/composite_layout_2026cur.json` into the same relative paths.
For an offline roster, save a JSON object with the raw TBA
`/event/2026cur`, `/event/2026cur/matches` and `/event/2026cur/teams` responses
under the keys `event`, `matches` and `teams` in
`data/local_events/2026cur.json` on the container. Alternatively, configure
a TBA read key there. Keep credentials out of the checkout sent from the Mac.

Place the approved SAM 3 weights at `/home/sam3.pt` on the container.
Run the following there. Without a Hugging Face token the optional prefetch
step may warn about gated downloads. Verify that the checkpoint resolves
and that the 24 GB profile uses base SAM 3 with local Gemma.

```bash
cd /home/frc
export FRC_WS=/home SAM3_CHECKPOINT=/home/sam3.pt
source deploy/runpod/pod_env.sh
bash deploy/runpod/bootstrap.sh --no-vllm --no-start
.venv/bin/python -c 'from web.field.sam3_checkpoint import resolve_sam3_checkpoint; print(resolve_sam3_checkpoint(multiplex=False))'
bash deploy/runpod/serve.sh start
./parallax dev run 2026cur_qm8 --name baseline --dry-run
```

## Run and review on the Mac

Use a fresh run name. Replace the machine ID and key path. The runner checks
the saved host key. Use `--known-hosts FILE` for a separate SSH trust file.
Once the SSH run starts, **any failure or timeout will pause the machine**,
including a busy scorer, so never point this at a shared instance. The default
match timeout is 90 minutes (`--minutes`), plus up to 15 minutes for the archive.

```bash
.venv/bin/python deploy/runpod/jarvis.py run MACHINE_ID 2026cur_qm8 \
  --name baseline --identity ~/.ssh/id_ed25519
jl get MACHINE_ID
.venv/bin/python deploy/runpod/jarvis.py import --name baseline
./parallax dev evaluate --name baseline
```

The private archive in `.parallax-dev/jarvis/baseline/` includes a SQLite
snapshot, replay files and job settings. When available, announcer notes and
robot height estimates are kept under the private run directory in `data/`.
Import only your own dedicated
container's results. Import verifies the local video's fingerprint, backs up
the local database, and uses the swarm importer to add the replay without
overwriting an existing one. Leave the local scorer idle on port 8004 so it
can render the annotated video if needed.

If transfer fails, the remote files remain under `/home/frc/.parallax-dev/runs/`
and `/home/frc/web/replays/` on the paused disk. Verify the local replay and
evaluation before using `jl destroy MACHINE_ID` to release that disk permanently.
Confirm the instance is absent from `jl list`.
