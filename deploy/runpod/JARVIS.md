# GPU planning for Jarvis Labs and Lambda Cloud

## Provider setup

Use the authenticated Jarvis Labs CLI (`jl setup`) on the scorer's PATH.
For [Lambda Cloud](https://cloud.lambda.com/), set `LAMBDA_API_KEY` in the
scorer process environment or the private root `.env` with permissions 600.
Keep credentials out of source control, shell history, logs and browser code.
Check each account with `./parallax dev gpu inference --provider jarvis`
or `./parallax dev gpu inference --provider lambda`. These checks read live
rates and capacity without creating an instance.

## Compare providers before renting

Run from the configured scorer checkout. These commands only check inventory
and read local measurements. They never submit a job or change a machine.

```bash
./parallax dev gpu inference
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

By default the planner minimizes estimated compute cost when every eligible
device has a timing. Otherwise it compares hourly rates and flags missing data.
`--goal speed` compares measured devices only. With no eligible recommendation
the command exits 1. `--match` uses median rental seconds for completed standard
full runs of that match with default options. Check for software or input
changes before relying on old samples. Timings pool regions and spot modes
within a provider, GPU or SKU and memory size. For training or other workloads
supply comparable measured seconds per device using the printed identifier,
for example `--seconds jarvis/L4/24=1800` (illustrative only). Repeat for each
device. These measurements override local history for this invocation.
Include setup and transfers. Estimates exclude storage and interruption costs.

Use the recommended provider, GPU and region when arranging compute. Training uses your own training command on the selected
hardware. The planner does not provision training machines or change queued
jobs. If a worktree lacks credentials, run in the configured checkout to
reuse its private environment and local history.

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
