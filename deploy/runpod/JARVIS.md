# GPU runs from the dashboard

Use the local app on port 8004 on macOS or Linux with a working Git LFS
checkout, a configured provider, SSH, local SAM 3 weights,
a TBA key and confirmed event calibration. Allow at least 5 GB of temporary
local space per worker plus room for media, database backups and results.
Keep the Mac powered, open and online through cleanup.

## Provider setup

Open **Admin → GPU accounts** on the scorer or use **GPU accounts** in
the match dialog. Select a provider, follow **Get an API key**, paste the key
and click **Save key**. **Check access** makes a read-only account request.
It cannot prove that the account has capacity, credit or permission to rent
and terminate machines. Select the same provider in the run form and refresh
rates. A paid request requires a separate match or event-watch approval.

Studio saves an unencrypted, owner-only file under
`.parallax-dev/cloud-accounts/` in this checkout. A saved key overrides the
environment, private root `.env` and existing login or Keychain fallback.
**Remove key** restores those fallbacks. Revoke a key in the provider console
if necessary. Keep this directory private. Never copy keys to a rental,
another worktree, a frontend variable or a report. Finish all runs and
cleanup and stop that provider's watch before changing credentials.

| Provider | Alternative setting | Rental requirements |
| --- | --- | --- |
| [Jarvis Labs](https://docs.jarvislabs.ai/cli/) | `JL_API_KEY` or `jl setup` | Install the `jl` CLI on the scorer. Confirm the [timeout guard](#native-jarvis-autopause) for the same account. |
| [Lambda Cloud](https://docs.lambda.com/api/cloud) | `LAMBDA_API_KEY` or macOS Keychain | Allow listing, creating and terminating instances, managing SSH keys, and connecting over SSH. |
| [Vast.ai](https://docs.vast.ai/api-reference/creating-instances-with-api) | `VASTAI_API`, `VASTAI_API_KEY` or `VAST_API_KEY` | Allow listing offers and instances, renting, attaching an instance SSH key and destroying instances. |
| [RunPod](https://docs.runpod.io/get-started/credentials) | `RUNPOD_API` or `RUNPOD_API_KEY` | Allow catalog access and listing, creating and terminating pods. |

Vast.ai uses verified on-demand hosts with a direct SSH port. The quote
includes 120 GB of disk. Data transfers cost extra. RunPod uses Secure Cloud
on-demand pods with a 120 GB container disk and no persistent volume.
Studio requests a stop time at the rental deadline and separately requests
termination during cleanup. RunPod can report a running pod before SSH
is ready. Studio checks the individual pod for its direct SSH port.
Both workers verify the assigned hardware and compute rate, then show
**Connecting over SSH** until the host accepts a connection. If the host
never accepts SSH, Studio releases it without sending match data.
The host must stay online.
Check the original provider console after a timeout or connection failure.
An uncertain start blocks new rentals until cleanup can verify the outcome.

Lambda pricing uses the API's USD rate per instance. The UI lists available
single-GPU x86-64 machines with at least 24 GB of GPU memory, 32 GiB RAM and
100 GiB of storage. Lambda estimates use the elapsed rental window. Confirm
the bill in Lambda. The worker registers a temporary public key, connects
as `ubuntu`, runs the scorer setup with passwordless sudo, terminates the
matching instance and removes its key. A lost launch response triggers a
lookup by unique name and key instead of a second launch. The Lambda API key and full
API responses stay off the remote VM. No automatic cross-provider fallback.

While the scorer is running, it checks abandoned Lambda workers under their
exclusive worker locks. If a launch or key registration has an uncertain
outcome, **Cleanup required** blocks new dispatch. An empty inventory alone
cannot prove a delayed launch failed. Keep the original account connected
and the local job directory intact for automatic retries. If the warning
persists, check the job name, instance ID and SSH key in the Lambda console
and contact the provider for unresolved charges. A powered-off Mac cannot
perform these checks or enforce a Lambda deadline.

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

Auto checks configured providers independently. Limit the comparison with
`--provider jarvis`, `--provider lambda`, `--provider vast` or `--provider runpod`. The star marks the recommendation.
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

Select the recommended provider, GPU model and preferred region in Studio
for match processing. Training uses your own training command on the selected
hardware. The planner does not provision training machines or change queued
jobs. On macOS, fresh worktrees can reuse the Jarvis CLI login and
Lambda Keychain entry described in [AGENTS.md](../../AGENTS.md#gpu-selection).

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

## Manual processing

Choose a TBA match and click **Process video**. Review the provider, GPU, region,
spot interruption risk, time limit and compute rate before clicking **Rent**.
Studio groups eligible offers by GPU model, memory and purchase option.
It shows the full price range and prefers the selected region. Choose
**Anywhere** for the lowest worldwide price. See [region selection and
pricing limits](../../docs/cloud-reliability.md#choose-a-gpu-by-region-and-model). A
45-minute example is shown until comparable completed runs exist for that
GPU and mode. Estimates omit storage and cleanup delays. Each timer starts when a
slot opens. Cleanup is best effort, so this is not a hard spending cap.

Use **Standard** for normal processing. Both experimental modes skip
rendering live previews while preserving the final replay. The parallel
mode also overlaps floor tracking and shooting analysis inside each match.
In the first Curie QM8 trials the faster modes correctly labelled fewer
robot positions. Automatic scouting always uses Standard. This choice is
independent of how many matches run at once.

Select additional recordings with **Add more matches**, choose one or two
at a time, and confirm the batch estimate with **Queue**. Up to 20 matches
can be open. Waiting jobs are free to cancel in **GPU runs**. The server
uses submission order and waits for the approved rate and GPU before
starting the next match. Pending approvals expire after 24 hours. Restarting
the server resumes authorized waiting jobs. Keep the scorer running.
The worker attempts a checksum-verified model download using a temporary
file-specific Hugging Face CDN link over SSH stdin. The Hub token stays
local. A failed direct download falls back to sending the local weights
only if you selected **Allow local SAM 3 upload**. Otherwise Studio releases
the rental. Check **GPU runs** for the reason and release confirmation.

**Scorer → GPU runs** shows progress, inference time, rental window, elapsed
time, and the last available provider session cost or a compute estimate.
Check provider billing for final charges. A second distinct match requires
explicit parallel selection. By default each gets its own GPU and temporary SSH key.
The worker trusts the direct provider address on first connection, pins the
host key for that run and sends the application, models, roster, calibration
and video. On success it downloads a bundle before destroying the instance.
Failures and stops also trigger destruction, so partial remote work is lost.
Local imports run serially after release. Closing a browser tab leaves jobs running.

If the Mac disconnects or the worker is killed, charges can continue. Check
the selected provider's console immediately for the matching job name and machine ID.
Use **Retry cleanup** if prompted. Restarting the scorer attempts cleanup
for orphaned runs. Check Lambda instances and SSH keys in its console.
For Jarvis verify absence with `jl list` and `jl ssh-key list`. Private state and logs live under
`.parallax-dev/cloud/<job>/`. Completed downloads live under
`.parallax-dev/jarvis/<job>/`. The manual runner below uses a different
lifecycle for an already rented machine.

### One GPU for a batch

For a Jarvis Labs RTX PRO 6000 Blackwell with 96 GB, pick two or more
matches from one event and open **GPU sharing**. Choose a persistent GPU and
one, two or three simultaneous matches. The dashboard shows a single rental
and a progress entry for each match. One timer covers preflight, setup,
all matches and transfers. Set it for the full batch. A stop applies to the
whole rental. Only fully downloaded matches can be imported after a stop.

The Mac checks all recordings, rosters and calibration before renting. It
sends the models once and starts separate scorer processes with their own
loopback ports, databases and replays. They share the GPU, installed packages,
recordings and one resident Gemma judge. Each free process takes the next
match after its prior result is downloaded. The worker terminates the GPU
after the batch, on cancellation or on timeout. There is no idle rental
between submissions. Use separate rentals for different events. For recordings that arrive over time, use the separate
[reusable event watch](../../docs/cloud-reliability.md#reuse-gpus-between-matches).

### Measure parallel throughput

By default the benchmark uses Standard mode with Curie QM8 and QM9 together, then
QM10, QM8 and QM9 together. It reuses the same three scorer processes
with one idle in the first wave. Repeated videos switch processes so
previous match results and caches stay isolated.

Add `--four` to the rental command to run only QM8 through QM11 simultaneously
on one GPU. The report command detects the schedule from the saved job.
Four to six scorers are available only for benchmarking. To use a VM with
the same GPU, add `--jarvis-vm` to the planner commands and `--vm` to
the benchmark offer and rental commands. Check the deployment type
alongside the rate and hardware when comparing runs.

For the four-way SAM 3 CPU contention experiment, add `--balanced` alongside
`--four`. Each scorer uses four JPEG loaders and one thread per native CPU
pool. The loader writes each decoded frame into its own position in the
batch. Tracking rate, model, image dimensions, scoring and judge settings
stay fixed. The report includes per-match tracking times and the configured
loader count (zero selects automatic sizing). Use `./parallax dev compare`
with the two QM8 child run names to inspect the deliberate loader-setting
change. The report's `--baseline` check requires identical settings.

Use `--four --shared` for the shared SAM 3 experiment. It includes the
balanced CPU limits. One CUDA process owns the read-only model weights and
combines concurrent image encoder requests for up to 6 ms, with at most one
image per scorer in each batch. The four spawned scorers have separate
tracking memories, prompts, SQLite databases and replay directories. The
owner must stay alive throughout the batch. This mode is restricted to
the dedicated benchmark host and does not change event processing.

After release, the report includes the batch size histogram, encoder call
count and fraction of images encoded alongside another match. Check these
along with time to final labels, rental cost including startup, coverage
and wrong IDs. Batch counts include prompt and repeated frame requests.

Use `--four --predictive` to keep the shared weights and balanced CPU
settings but batch adjacent frames within each video. Each scorer uses its
own CUDA stream for the encoder and tracker neck. When two frames remain,
it submits up to four more from the same camera chunk. The tracker waits
on a CUDA event before using each result and processes prompts and temporal
memory in their original order. Seeks or direction changes discard pending
features. In this mode the parent collects batch sizes only. The reported
batched fraction describes images encoded together, including speculative
work that may be discarded. Compare the total encoded image count as well
as wall time and memory against the other four-worker modes.

Use `--four --adaptive` for the temporal inference experiment. It runs
a separate warm-up and paired 48-frame QM8 probe on the same GPU before
starting the four scorers. The probe covers three box-prompted robots at
10 fps from source frame 2202. CUDA events measure elapsed intervals on
each stage's stream. Host timings include submission and blocking. The
tracker contains temporal fusion, mask heads and memory writes. Temporal
fusion includes memory selection and the attention encoder. These intervals
overlap and must not be added together. The probe is included in the rental
cost and excluded from the four-match time to final labels.

The timed run caches eligibility decisions for unchanged temporal scores
and positional embeddings. It encodes single prompts and grows batches
from two frames to four during contiguous propagation, bounded by the
requested span. Inspect `gpu_profile` and `batching` in the benchmark report.
Discarded features are encoded images that no tracking request consumed.
Only the adaptive run counts those requests. Check hand-labelled results
independently of the short probe's mask agreement.

Use `--four --continuity` for the combined identity and temporal attention
experiment. It includes adaptive mode. The isolated 48-frame probe compares
adaptive and optimized temporal attention before the four matches start.
The optimized path broadcasts one spatial rotation grid over the memory
planes and leaves object pointer tokens untouched. The probe reports its
layer count, calls, fallbacks and frame agreement in `gpu_profile`.

For this trial the lineup shuffle uses the match key as its seed. At final
labelling, short, continuous visible tracks next to digit reads can recover
missing names. Crossings, conflicting claims and uncertain positions block
recovery. An inferred name is unconfirmed. It may displace an unconfirmed
coasting claim, never an existing visible or confirmed name. Inspect
`summary.window_labels.continuity` for recoveries and conflicts. Score the
final replays against independent labels. The probe only checks masks and
tracker IDs, before final team assignment.

Use `--vm --four --pipeline` to run the continuity configuration with two
JPEG writers per match, sparse conversion during export and prefetch, and
a six-frame decode queue during analysis. The scorer starts one game piece
prediction per sampled frame while it builds robot evidence. Projection and
masking use the same frame's evidence. All source frames remain available
to the airborne tracker. Inspect `stage_seconds` per match in the report.
Decode time measures the consumer's wait. Compare `piece_yolo_wait` with
`piece_yolo_predict` to measure overlap. These intervals overlap other stages
and cannot be added to estimate latency. The sparse motion and launch clip
pixel operations are shared by all modes.

### Compare four, five and six scorers

`--scale 4`, `--scale 5` and `--scale 6` each select one wave on one
Blackwell. These include the pipeline, schedule memory eligibility readback
when SAM produces a score and give the image encoder two frames of lead.
The GPU probe compares against the pipeline on the same instance. It stops
before processing if masks or tracker IDs differ on any of the 48 frames.
Review `gpu_profile.decisions` for submitted copies, consumed decisions
and waits. The tracker retains the same history and selection threshold.

All waves include Curie QM8–11. Five adds QM12 and six also adds QM13.
For each wave, refresh the planners and check the offer. These examples
check a container without launching it.

```bash
./parallax dev gpu inference --min-vram 80 --json
./parallax dev gpu evaluation --match 2026cur_qm8 --min-vram 80 --json
.venv/bin/python -m deploy.runpod.benchmark_pool --scale 4
```

Use the approved rental command below with the selected scale. Wait for
release between waves. Compare common matches by team number and timestamp
and report both per-match latency and throughput. Check `tesseract` before
comparing scoreboard traces across host images. The `after_occlusion` count
measures visible robot-frames assigned names across short gaps. It does
not measure accuracy. The rule requires repeated digit evidence, an
isolated path of at most 0.65 seconds and two visible re-entry samples.
It preserves gaps with no robot detection and marks inferred IDs unconfirmed.

### Rental and reporting

Check the GPU planner and the current offer first. These calls are read-only.

```bash
./parallax dev gpu inference --match 2026cur_qm8 --min-vram 96 --json
./parallax dev gpu evaluation --match 2026cur_qm8 --min-vram 96 --json
.venv/bin/python -m deploy.runpod.benchmark_pool
```

With explicit spending approval, append `--rent MAX_USD_PER_HOUR` to the
last command, replacing the placeholder with the approved rate. This
authorizes one on-demand rental. The benchmark sets a 60-minute job limit
with native AutoPause or 90 minutes with an independent AWS or SSH guard.
Cleanup starts immediately after downloading the results or on failure.
For interruptible compute, use `--allow-spot` with the planners and
`--spot` for both the offer check and the rental command. Keep the Mac
online and monitor **GPU runs**. There is no automatic retry.

After release, substitute the job ID and optional saved QM8 baseline name.

```bash
.venv/bin/python -m deploy.runpod.benchmark_pool --report JOB --baseline NAME
```

Processing cost per match uses the elapsed interval from first submission
to last labels in each wave, divided by match count. The provider session
also includes shared setup and transfers. Only QM8 has hand-labelled
positions. Scoreboard agreement measures consistency across replays.
The benchmark cannot establish accuracy of individual scoring credits.

## Automatic event processing

Open **Admin** on the local scorer. Choose the event, confirm its cameras
in **Calibration**, then review the feed and choose a configured provider,
preferred region and GPU model. The watch keeps the provider, GPU and
approved hourly limit fixed. Manage provider credentials in **GPU accounts**.

**Review automation** shows the event, time window, hourly rate and maximum
number of paid starts. **Enable watch** is the paid authorization. Leave
**Include earlier unprocessed videos** unchecked to skip all matches already
eligible when you enable the watch. A match that receives its video or official
score later can still qualify. A completed local replay excludes that match.

The running scorer checks The Blue Alliance every two minutes for final scores
on both sides, three teams per alliance and a YouTube recording. It updates
saved results for the watched event even when another event is selected.
By default each automatic job uses a dedicated GPU for one match. Enable
**Reuse GPUs between matches** to let one to four separate rentals consume the
event queue. Each runs one scorer sequentially until the shared rental timer
runs low, the idle limit is reached or the watch stops. Each instance stages
the models once. The limit applies to the number of simultaneous rentals.
The allowance counts rental starts. The queue checks available capacity before adding a rental. It waits for
manual work to clear and for the approved GPU configuration within the
price limits. Another location can fill a slot when the preferred region
has no matching capacity. It downloads and checks the recording before renting.
Setup overlaps the remaining file upload. The scorer starts only after all
archives arrive and the SAM 3 checkpoint passes its checksum. Batch jobs
save replay drawing instructions and skip redundant live preview rendering.

An approval reserves a full timeout at the maximum approved compute rate for each start,
rounded up to cents. For example, a $3 allowance and $0.29/hr with a 60-minute
timer allow ten starts. Unused minutes do not increase the count. Provider
storage, rounding, network failures and cleanup delays may increase billing.
Keep the computer awake, online and running the scorer. No browser tab is
required. The watch persists in the ignored `.parallax-dev/cloud/watch.json`
and resumes after a restart until its approval expires.

**Stop watching** prevents new starts. A running match can finish or be
stopped in **Scorer → GPU runs**. A failed or cancelled automatic job stops
the watch for review. Re-enable it explicitly to try again. A feed outage or
unavailable GPU delays new starts. A warm GPU can remain billable during the idle window.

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
