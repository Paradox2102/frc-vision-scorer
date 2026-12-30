import {
  Alert,
  Checkbox,
  Button,
  MultiSelect,
  SegmentedControl,
  Group,
  Loader,
  Progress,
  Modal,
  Select,
  Stack,
  Text,
  Table,
  Badge,
} from "@mantine/core";
import "./cloud.css";
import { CloudAccounts, useGpuProvider } from "./CloudAccounts";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { useState, useEffect, useRef } from "react";
import {
  api,
  eligibleTiming,
  reviewUrl,
  stamp,
  type Match,
  scorerProgress,
  type ScorerProgress,
} from "./model";

import {
  price,
  tier,
  type Offer,
  ProviderSelect,
  GpuPicker,
  useGpuPicker,
  useRegion,
} from "./GpuPicker";

type Run = ScorerProgress & {
  id: string;
  match: string;
  watch?: string;
  stage: string;
  offer: Offer;
  created: number;
  reason?: string;
  final_labels?: boolean;
  downloaded?: boolean;
  reuse_gpu?: boolean;
  idle_until?: number;
  replay?: string;
  retry_after?: number;
  video_retries?: number;
  key_pending?: boolean;
  cleanup_failed?: boolean;
  cleanup_retry_at?: number;
  native_account?: string;
  started?: number;
  expires?: number;
  slots?: number;
  workers?: number;
  tasks?: Array<
    ScorerProgress & {
      id: string;
      match: string;
      wave: number;
      started?: number;
      ended?: number;

      replay?: string;
      final_labels?: boolean;
      downloaded?: boolean;
      inference?: number;
      error?: string;
    }
  >;
  rental_start?: number;
  released?: number;
  inference?: number;
  session_cost?: number;
  finished?: number;
  failed_at?: string;
  minutes: number;
  machine?: number | string;
  create_rejected?: boolean;
  analysis_mode?: "standard" | "batch" | "parallel";
  config?: { auto_period_only?: boolean };

  deadline?: number;
  timed_out?: boolean;
  upload_start?: number;
  upload_end?: number;
  model_source?: string;
  sam3_download_error?: string;
  scorer_error?: string;
  sam3_bytes?: number;
  sam3_total?: number;
  sam3_mbps?: number | null;
  sam3_verified?: boolean;
  sam3_probe?: string;
  processing_start?: number;
  processing_end?: number;
};
const active = (j: Run) =>
  !["Complete", "Cancelled", "Failed", "Skipped"].includes(j.stage);
export const post = (body: unknown) => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});
const clock = (s?: number) => (s === undefined ? "—" : stamp(Math.round(s)));
export function RentalWarning({ offer }: { offer: Offer }) {
  if (offer.provider === "Jarvis Labs") return null;
  if (offer.provider === "Vast.ai")
    return (
      <Alert color="orange" title="Vast.ai cleanup requires the local scorer">
        Keep the scorer online until the instance is destroyed. Billing can
        continue past the timer. Transfer costs are extra at{" "}
        {offer.flexible && "up to "}
        {price(offer, offer.download_per_gb)}/GB in and{" "}
        {price(offer, offer.upload_per_gb)}/GB out.
      </Alert>
    );
  if (offer.provider === "RunPod")
    return (
      <Alert color="orange" title="RunPod Secure Cloud">
        Studio sets a stop time and deletes the pod after processing. Keep the
        scorer online and verify termination in RunPod. Storage and transfer
        charges may apply.
      </Alert>
    );
  return (
    <Alert color="orange" title="Lambda cleanup requires the local scorer">
      If the host sleeps, disconnects or stops running Parallax, billing can
      continue past the timer. Check the Lambda console and confirm the instance
      and temporary SSH key are gone.
    </Alert>
  );
}
// Reuse the exact authorization on a lost response. Never retry a server
// rejection or queue an approval to be sent when the browser comes online.
export function useApproval<T>(url: string) {
  const last = useRef<{ payload: string; key: string } | null>(null);
  return async (body: unknown) => {
    const init = post(body);
    if (last.current?.payload !== init.body)
      last.current = { payload: init.body, key: crypto.randomUUID() };
    const request = {
      ...init,
      headers: { ...init.headers, "Idempotency-Key": last.current.key },
    };
    const send = () => api<T>(url, request);
    try {
      const result = await send().catch((e) => {
        if (e instanceof TypeError || e instanceof SyntaxError) return send();
        throw e;
      });
      last.current = null;
      return result;
    } catch (e) {
      if (e instanceof TypeError || e instanceof SyntaxError)
        throw Error(
          "Approval response unavailable. Check GPU runs and event watch before submitting again.",
        );
      throw e;
    }
  };
}
type Models = {
  blocked: string[];
  offline: boolean;
  cache_ready: boolean;
  checkpoint_bytes: number | null;
  weights_bytes: number;
  local_timeout: number;
};
export function TransferHint({ models }: { models: Models }) {
  if (models.blocked.length)
    return (
      <Alert color="orange" title="Model setup required">
        {models.blocked.includes("weights") &&
          "Restore the required scorer weights with Git LFS. "}
        {models.blocked.includes("checkpoint") &&
          "Provide a readable SAM 3 checkpoint or restore Hub access and the model cache. "}
        Check models on the scorer, then refresh rates.
      </Alert>
    );
  const size = models.checkpoint_bytes;
  const minMbps = size
    ? Math.ceil((size * 8) / models.local_timeout / 1e5) / 10
    : 0;
  return (
    <Text
      size="sm"
      c={models.offline || !models.cache_ready ? "orange" : "dimmed"}
    >
      <strong>
        {models.offline
          ? "Hub offline · local upload required. "
          : !models.cache_ready
            ? "SAM 3 download needed before rental. "
            : "The scorer checks the SAM 3 download before renting. "}
      </strong>
      {size && (
        <>
          Local {(size / 1e9).toFixed(2)} GB upload · about{" "}
          {Math.round((size * 8) / 1e7 / 60)} min at 10 Mbps. Allow at least{" "}
          {minMbps} Mbps per GPU for the {models.local_timeout / 60} min
          transfer limit, plus overhead.{" "}
        </>
      )}
      {models.offline && "Check Hub access before renting. "}
      Setup counts toward the timer.
    </Text>
  );
}
export function LocalFallback({
  checked,
  onChange,
  watch = false,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  watch?: boolean;
}) {
  return (
    <Checkbox
      checked={checked}
      onChange={(e) => onChange(e.currentTarget.checked)}
      label={
        "Allow local SAM 3 upload " +
        (watch ? "for this watch" : "for this submission")
      }
      description="If the download check fails, this permits renting anyway. Upload time is billed."
    />
  );
}

type Timeouts = { guard: string; jobs: number[]; watch: number[] };
export function useRates(provider: string, preferred: string, enabled = true) {
  return useQuery({
    queryKey: ["gpu-rates", provider, preferred],
    queryFn: async () => {
      const suffix = "?provider=" + encodeURIComponent(provider);
      const timers = await api<Timeouts>("/api/cloud/timeouts" + suffix);
      if (timers.guard === "unconfigured")
        throw Error(
          "Configure Jarvis AutoPause or an independent timeout guard, then refresh rates.",
        );
      if (!timers.jobs?.length || !timers.watch?.length)
        throw Error("Cannot verify timeout limits. Refresh rates.");
      const models = await api<Models>("/api/cloud/model-preflight");
      const offers = models.blocked.length
        ? []
        : await api<Offer[]>(
            "/api/cloud/offers" +
              suffix +
              "&preferred=" +
              encodeURIComponent(preferred),
          );
      return { offers, timers, models };
    },
    enabled,
    retry: false,
    refetchOnWindowFocus: false,
  });
}
export function useCloud() {
  return useQuery({
    queryKey: ["cloud"],
    queryFn: () => api<Run[]>("/api/cloud/jobs"),
    refetchInterval: (q) => (q.state.data?.some(active) ? 2500 : 12000),
    retry: false,
  });
}

export function ProcessVideo({
  m,
  matches,
  local,
  auto = false,
  overlay = false,
  disabled,
  loading,
  replay = false,
}: {
  m: Match;
  matches: Match[];
  local: () => void;
  auto?: boolean;
  overlay?: boolean;
  disabled?: boolean;
  loading?: boolean;
  replay?: boolean;
}) {
  const [open, show] = useState(false);
  const [busy, setBusy] = useState(false);
  return (
    <>
      <Button disabled={disabled} loading={loading} onClick={() => show(true)}>
        {replay ? "Reprocess video" : "Process video"}
      </Button>
      <Modal.Stack>
        <Modal
          stackId="process"
          opened={open}
          onClose={() => !busy && show(false)}
          withCloseButton={!busy}
          title={
            <strong>
              Process {m.label} · {m.key}
            </strong>
          }
          size="lg"
          centered
        >
          {open && (
            <ChooseGPU
              key={m.key}
              setBusy={setBusy}
              m={m}
              matches={matches}
              auto={auto}
              overlay={overlay}
              local={() => {
                show(false);
                local();
              }}
            />
          )}
        </Modal>
      </Modal.Stack>
    </>
  );
}

function ChooseGPU({
  setBusy,
  m,
  matches,
  local,
  auto,
  overlay,
}: {
  m: Match;
  matches: Match[];
  local: () => void;
  setBusy: (value: boolean) => void;
  auto: boolean;
  overlay: boolean;
}) {
  const [limit, setLimit] = useState("60"),
    [sharing, setSharing] = useState("separate"),
    [slots, setSlots] = useState("1"),
    [more, setMore] = useState<string[]>([]);
  const { provider, setProvider, ready } = useGpuProvider();
  const region = useRegion();
  const rates = useRates(provider, region.preferred, ready);
  const picker = useGpuPicker(rates.data?.offers ?? [], region, true);
  const { offer } = picker;
  const [fallback, setFallback] = useState(false);
  const [mode, setMode] = useState("standard");
  const jobs = useCloud();
  const running = jobs.data?.filter(active) ?? [];
  const ids = running.map((j) => j.id).sort();
  const count = more.length + 1;
  const busyKeys = new Set(
    running.flatMap(
      (j) => j.tasks?.filter((t) => !t.replay).map((t) => t.match) ?? [j.match],
    ),
  );
  const waiting = running.filter((j) => j.stage === "Waiting");
  const occupied = running.length - waiting.length;

  const capacity = Math.max(0, 20 - busyKeys.size - 1);
  const limits = rates.data?.timers.jobs.map(String) ?? [];
  const canShare =
    count > 1 &&
    offer?.provider === "Jarvis Labs" &&
    offer.gpu === "RTX-PRO6000" &&
    offer.vram === 96;
  const workers =
    canShare && sharing !== "separate"
      ? Math.min(count, Number(sharing))
      : undefined;
  const rentals = workers ? 1 : count;
  const queued =
    waiting.length > 0 || occupied >= (workers ? 1 : Number(slots));
  const samples =
    jobs.data?.filter(
      (j) =>
        j.stage === "Complete" &&
        j.workers === workers &&
        (j.tasks?.length ?? 1) === (workers ? count : 1) &&
        j.offer.provider === offer?.provider &&
        j.offer.gpu === offer?.gpu &&
        j.offer.sku === offer?.sku &&
        j.config?.auto_period_only === auto &&
        (j.analysis_mode ?? "standard") === mode &&
        eligibleTiming(j),
    ) ?? [];
  const minutes = samples.length
    ? samples.reduce((sum, j) => sum + j.released! - j.rental_start!, 0) /
      60 /
      samples.length
    : 45;
  const sending = useRef(false);
  const authorize = useApproval<Run>("/api/cloud/jobs");
  const start = useMutation({
    networkMode: "always",
    retry: false,
    mutationFn: () =>
      authorize({
        match: m.key,
        ...(fallback ? { allow_local_sam3: true } : {}),
        offer,
        minutes: Number(limit),
        alongside: ids,
        more,
        slots: workers ? 1 : Number(slots),
        workers,
        auto,
        analysis_mode: mode,
        overlay,
      }),
    onMutate: () => setBusy(true),
    onError: () => {
      sending.current = false;
      setBusy(false);
      jobs.refetch();
    },
    onSuccess: () =>
      window.location.assign(
        "/analyze?match=" + encodeURIComponent(m.key) + "#cloud",
      ),
  });
  const duplicate = [m.key, ...more].find((k) => busyKeys.has(k));
  const blocked =
    jobs.isPending ||
    jobs.isError ||
    busyKeys.size + count > 20 ||
    !!duplicate ||
    running.some((j) => j.stage === "Cleanup required");
  return (
    <Stack gap="sm" inert={start.isPending}>
      <div className="cloud-scope">
        <div>
          <Text size="sm" fw={700}>
            {auto ? "Autonomous only" : "Full match"} · {m.label}
          </Text>
          <Text size="xs" c="dimmed">
            Blue Alliance recording{overlay ? " · Field overlay" : ""}
          </Text>
        </div>
        <Button
          size="xs"
          variant="default"
          disabled={!!more.length || start.isPending}
          onClick={local}
        >
          Run locally
        </Button>
      </div>
      <Group justify="space-between">
        <Text fw={600}>Rent a cloud GPU</Text>
        <CloudAccounts provider={provider} compact />
        <Button
          size="compact-xs"
          variant="subtle"
          loading={rates.isFetching}
          onClick={() => {
            picker.select(null);
            rates.refetch();
          }}
        >
          Refresh rates
        </Button>
      </Group>
      <ProviderSelect
        picker={picker}
        value={provider}
        onChange={(v) => {
          setProvider(v);
          setLimit("60");
          setFallback(false);
          picker.select(null);
          start.reset();
        }}
      />
      {rates.isPending ? (
        <Loader size="sm" />
      ) : rates.error ? (
        <Alert color="orange">{rates.error.message}</Alert>
      ) : rates.data?.models.blocked.length ? (
        <TransferHint models={rates.data.models} />
      ) : !picker.groups.length ? (
        <Alert>No compatible GPU available.</Alert>
      ) : (
        <>
          <GpuPicker picker={picker} onChange={() => start.reset()} />
          {offer && (
            <>
              {offer.spot && (
                <Text size="sm" c="orange">
                  Spot capacity can be reclaimed mid-match. No automatic retry.
                </Text>
              )}
              <MultiSelect
                label="Add matches to this run (optional)"
                placeholder="Search by match or team"
                searchable
                clearable
                data={matches
                  .filter((x) => x.key !== m.key && !!x.video_key)
                  .map((x) => ({
                    value: x.key,
                    label:
                      x.label +
                      " · " +
                      [...x.red_teams, ...x.blue_teams].join(" / "),
                    disabled: busyKeys.has(x.key),
                  }))}
                maxValues={capacity}
                disabled={!capacity}
                value={more}
                onChange={setMore}
              />
              {canShare && (
                <Select
                  label="GPU sharing"
                  value={workers?.toString() ?? "separate"}
                  allowDeselect={false}
                  onChange={(v) => v && setSharing(v)}
                  data={[
                    { value: "separate", label: "Separate rental per match" },
                    ...[1, 2, 3].slice(0, count).map((n) => ({
                      value: String(n),
                      label: "One persistent GPU · " + n + " at a time",
                    })),
                  ]}
                />
              )}
              {workers ? (
                <Text size="sm" c="dimmed">
                  One rental covers all {count} matches. Each scorer takes the
                  next match when free. The GPU is released when the batch ends.
                  Stopping or reaching the time limit stops the entire batch.
                </Text>
              ) : count > 1 || running.length > 0 ? (
                <SegmentedControl
                  aria-label="Concurrency"
                  fullWidth
                  data={[
                    { label: "One at a time", value: "1" },
                    { label: "Up to two at a time", value: "2" },
                  ]}
                  value={slots}
                  onChange={setSlots}
                />
              ) : null}
              <Select
                label="Analysis mode"
                allowDeselect={false}
                data={[
                  { value: "standard", label: "Standard" },
                  {
                    value: "batch",
                    label: "Skip live previews · experimental",
                  },
                  {
                    value: "parallel",
                    label: "Skip previews + parallel analysis · experimental",
                  },
                ]}
                value={mode}
                onChange={(v) => v && setMode(v)}
              />
              {mode !== "standard" && (
                <Text size="sm" c="orange">
                  {mode === "parallel"
                    ? "A30 trial: 5m 31s faster, correct IDs down 2.33 percentage points."
                    : "L4 trial: 1m 06s faster, correct IDs down 0.42 percentage points."}{" "}
                  Both modes retain the final replay.
                </Text>
              )}
              <div className="cloud-cost">
                <div>
                  <Text size="xs" c="dimmed">
                    {samples.length
                      ? "Average rental · " + samples.length + " runs"
                      : workers
                        ? "Measured batch cost"
                        : "Example · 45 min each"}
                  </Text>
                  <Text fw={700} size="xl">
                    {workers && !samples.length
                      ? "No runs yet"
                      : price(offer, (rentals * offer.rate * minutes) / 60)}
                  </Text>
                </div>
                <div>
                  <Text size="xs" c="dimmed">
                    {count === 1 ? "At time limit" : "Batch at time limit"}
                  </Text>
                  <Text fw={700} size="xl">
                    {price(offer, (rentals * offer.rate * Number(limit)) / 60)}
                  </Text>
                </div>
                <Select
                  label={workers ? "Limit for batch" : "Limit per match"}
                  value={limits.includes(limit) ? limit : null}
                  placeholder="Choose limit"
                  onChange={(v) => v && setLimit(v)}
                  allowDeselect={false}
                  data={limits.map((v) => ({
                    value: v,
                    label: v + " min",
                  }))}
                />
              </div>
              <Text size="xs" c="dimmed">
                {rates.data?.timers.guard === "native" && (
                  <strong>
                    Jarvis AutoPause requires a limit of 60 minutes or
                    less.{" "}
                  </strong>
                )}
                Estimates exclude storage and cleanup delays. Each timer starts
                when its slot opens and includes setup, scoring and replay
                transfer. Unfinished work is lost when the timer expires.
                Waiting is free. Queue approval expires after 24 hours. Keep the
                scorer online until release is confirmed. This sends the
                recording, event roster, models, scorer and calibration to a
                temporary instance.
              </Text>
              <RentalWarning offer={offer} />
              {rates.data && <TransferHint models={rates.data.models} />}
              <LocalFallback checked={fallback} onChange={setFallback} />
              {blocked && !jobs.isPending && !jobs.error ? (
                <Alert color="orange">
                  {running.some((j) => j.stage === "Cleanup required")
                    ? "Rental cleanup is blocking the queue."
                    : duplicate
                      ? duplicate + " is already in the queue."
                      : "This would exceed 20 open matches."}{" "}
                  <a href="/analyze#cloud">View GPU runs →</a>
                </Alert>
              ) : (
                <Text size="sm" fw={600}>
                  {count} {count === 1 ? "match" : "matches"} · {occupied}{" "}
                  running · {waiting.length} waiting
                  {!workers && slots === "2" && running.length + count > 1
                    ? running.some((j) => j.offer.currency !== offer.currency)
                      ? " · " +
                        price(offer) +
                        "/hr plus existing GPU rates in their own currencies"
                      : " · up to " +
                        price(
                          offer,
                          offer.rate +
                            Math.max(
                              count > 1 ? offer.rate : 0,
                              ...running.map((j) => j.offer.rate),
                            ),
                        ) +
                        "/hr combined"
                    : ""}
                </Text>
              )}
              <Text size="xs" c="dimmed">
                {offer.provider} · {tier(offer)} · {rentals}{" "}
                {rentals === 1 ? "rental" : "rentals"}
              </Text>
              <Button
                className="cloud-submit"
                disabled={
                  blocked ||
                  rates.isFetching ||
                  !limits.includes(limit) ||
                  (!!rates.data?.models.offline && !fallback)
                }
                loading={start.isPending}
                onClick={() => {
                  if (sending.current) return;
                  sending.current = true;
                  start.mutate();
                }}
              >
                {queued || count > 1
                  ? "Queue " +
                    count +
                    (count === 1 ? " match" : " matches") +
                    " · " +
                    offer.gpu
                  : "Rent " + offer.gpu + " & process"}{" "}
                · {offer.flexible && "up to "}
                {price(offer)}/hr {workers ? "total" : "per GPU"}
              </Button>
            </>
          )}
        </>
      )}
      {start.error && <Alert color="red">{start.error.message}</Alert>}
      {jobs.error && <Alert color="orange">{jobs.error.message}</Alert>}
      <Text ta="center" size="sm">
        <a href="/admin">Process this event as videos arrive →</a>
      </Text>
    </Stack>
  );
}

function declined(j: Run) {
  return j.create_rejected && !j.machine && !!j.released;
}

function SetupStatus({ job: j, now }: { job: Run; now: number }) {
  const stage = j.failed_at ?? j.stage;
  if (declined(j))
    return (
      <Text size="xs">Provider declined the request. No rental started.</Text>
    );
  if (
    j.stage === "Failed" &&
    stage === "Checking availability and rate" &&
    !j.rental_start &&
    !j.timed_out
  )
    return (
      <Text size="xs">
        No rental started. Refresh rates and check availability.
      </Text>
    );
  if (
    j.timed_out ||
    (j.stage === "Failed" &&
      stage === "Processing match" &&
      j.deadline != null &&
      j.processing_end != null &&
      j.processing_end >= j.deadline)
  )
    return (
      <Text size="xs" c="orange">
        {j.minutes} min limit reached. Allow more time for setup, scoring and
        replay transfer.
      </Text>
    );
  if (stage === "Processing match" && j.scorer_error)
    return <Text size="xs">{j.scorer_error}</Text>;
  if (stage === "Connecting over SSH" && j.stage === "Failed")
    return (
      <Text size="xs" c="orange">
        The GPU was allocated, but Studio could not connect over SSH. No match
        data was sent.
      </Text>
    );
  const local = stage === "Sending local SAM 3 checkpoint";
  if (stage === "Verifying SAM 3 download before rental")
    return (
      <Text size="xs">
        {j.failed_at
          ? "No rental started. Check Hub access and the checkpoint, or review local upload."
          : "Checking model access · no rental yet"}
      </Text>
    );
  if (stage === "Remote SAM 3 download failed")
    return (
      <Text size="xs">
        {j.sam3_download_error ?? "The GPU could not verify the model."} Local
        upload was not authorized.
      </Text>
    );
  const setup =
    local ||
    [
      "Sending scorer and judge adapter",
      "Installing scorer while sending models and video",
      "Finishing scorer setup",
      "Provisioning GPU",
      "Connecting over SSH",
    ].includes(stage);
  if (j.failed_at && j.stage !== "Cancelled" && !j.processing_start) {
    const guidance = local
      ? "Check Hub access and upload speed before renting again."
      : setup
        ? "Check provider availability and scorer setup before retrying."
        : stage === "Checking recording, models and calibration"
          ? "Check the recording, model files and calibration."
          : null;
    if (guidance)
      return (
        <Text size="xs" c="orange">
          No processing start recorded. {guidance}
        </Text>
      );
  }
  if (!setup || !active(j) || j.failed_at || j.processing_start) return null;
  const remaining = j.deadline ? j.deadline - now : null;
  return (
    <Text
      size="xs"
      c={local || (remaining !== null && remaining < 300) ? "orange" : "dimmed"}
    >
      {j.upload_start && !j.upload_end
        ? "Transfer phase " + clock(Math.max(0, now - j.upload_start)) + " · "
        : j.upload_end
          ? "Transfer complete · "
          : ""}
      Processing pending
      {remaining !== null
        ? remaining > 0
          ? " · " + clock(remaining) + " left on timer"
          : " · timer elapsed"
        : ""}
    </Text>
  );
}

function UploadProgress({ job: j }: { job: Run }) {
  if (
    !j.sam3_total ||
    j.sam3_bytes == null ||
    j.processing_start ||
    j.stage === "Complete"
  )
    return null;
  const done = j.sam3_verified === true;
  const live = j.stage === "Sending local SAM 3 checkpoint" && !j.failed_at;
  const ratio = Math.min(100, Math.floor((100 * j.sam3_bytes) / j.sam3_total));
  const mb = (bytes: number) =>
    (bytes / 1e6).toLocaleString(undefined, { maximumFractionDigits: 1 });
  return (
    <>
      {live && (
        <Progress
          aria-label={"SAM 3 upload · " + j.match}
          size="sm"
          my={5}
          value={ratio}
        />
      )}
      <Text size="xs">
        {ratio}% · {mb(j.sam3_bytes)} / {mb(j.sam3_total)} MB read by SSH
        {live && j.sam3_mbps != null && ratio < 100
          ? " · " + j.sam3_mbps.toFixed(1) + " Mbps"
          : ""}
        {done
          ? " · checksum verified"
          : live && ratio === 100
            ? " · awaiting remote checksum"
            : !live
              ? " · unverified"
              : ""}
      </Text>
    </>
  );
}

export function CloudHistory() {
  const jobs = useCloud(),
    client = useQueryClient();
  const stop = useMutation({
    mutationFn: (id: string) =>
      api("/api/cloud/jobs/" + id + "/stop", post({})),
    onSuccess: () => jobs.refetch(),
  });
  const retryImport = useMutation({
    mutationFn: (id: string) =>
      api("/api/cloud/jobs/" + id + "/import", post({})),
    onSuccess: () => jobs.refetch(),
  });
  const all = jobs.data ?? [];
  const waiting = all.filter((j) => j.stage === "Waiting").reverse();
  const running = all.filter((j) => active(j) && j.stage !== "Waiting");
  const list = [...running, ...waiting, ...all.filter((j) => !active(j))];
  const completed = list.reduce(
    (total, j) =>
      total +
      (j.tasks?.filter((t) => !!t.replay).length ??
        Number(j.stage === "Complete")),
    0,
  );
  useEffect(() => {
    if (completed) client.invalidateQueries({ queryKey: ["replays"] });
  }, [completed, client]);
  const now = Date.now() / 1000;
  const ready = waiting.filter((j) => (j.retry_after ?? 0) <= now);
  return (
    <section className="board">
      <div className="line">
        <h2>GPU runs</h2> <a href="/admin">Event watch →</a>
        <Badge>
          {jobs.error
            ? "Queue status unknown"
            : jobs.isPending
              ? "Checking queue…"
              : running.length +
                " of " +
                Math.max(2, ...running.map((j) => j.slots ?? 1)) +
                " slots in use · " +
                waiting.length +
                " waiting"}
        </Badge>
      </div>
      {retryImport.error && (
        <Alert color="red">{retryImport.error.message}</Alert>
      )}
      {running.some((j) => j.stage === "Cleanup required") && (
        <Alert color="red" title="Cleanup unconfirmed">
          New rentals are blocked. Check the GPU and temporary key with the
          provider. Retry cleanup below without starting another rental.
        </Alert>
      )}
      <Text size="sm" c="dimmed">
        Tracking percentages cover frame export and tracking only. Open results
        when the run says Complete. Session costs are reported before release.
      </Text>
      {stop.isSuccess && (
        <Text role="status" size="sm">
          Request sent. Check the run for confirmation.
        </Text>
      )}
      {jobs.error && <Alert color="orange">{jobs.error.message}</Alert>}
      {stop.error && <Alert color="red">{stop.error.message}</Alert>}
      {jobs.isPending ? (
        <Loader />
      ) : jobs.error && !list.length ? (
        <Button onClick={() => jobs.refetch()}>Retry queue</Button>
      ) : !list.length ? (
        <Text py="md">No runs launched from this dashboard yet.</Text>
      ) : (
        <div className="cloud-history">
          <Table verticalSpacing="sm">
            <Table.Thead>
              <Table.Tr>
                {[
                  "Match",
                  "GPU",
                  "Status",
                  "Processing",
                  "Rental",
                  "Total",
                  "Cost",
                  "",
                ].map((h) => (
                  <Table.Th key={h}>{h}</Table.Th>
                ))}
              </Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              {list.map((j) => {
                const end = j.finished ?? now;
                const queued = j.stage === "Waiting";
                const rental =
                  j.rental_start && !declined(j)
                    ? (j.released ?? end) - j.rental_start
                    : undefined;
                const cleanup = j.stage === "Cleanup required";
                const deferred = j.stage === "Waiting for local scorer";
                const canImport =
                  j.released &&
                  !j.key_pending &&
                  (deferred || ["Failed", "Cancelled"].includes(j.stage)) &&
                  (j.tasks ?? [j]).some((t) => t.downloaded && !t.replay);
                const tracking =
                  !!j.processing_start &&
                  active(j) &&
                  !cleanup &&
                  !queued &&
                  !j.stage.startsWith("Releasing") &&
                  j.stage !== "Importing results" &&
                  !j.processing_end;
                return (
                  <Table.Tr key={j.id}>
                    <Table.Td
                      data-field="Match"
                      className={j.tasks ? "pool-matches" : undefined}
                    >
                      {j.tasks ? (
                        <Stack gap={4}>
                          <Badge variant="light">
                            1 GPU ·{" "}
                            {j.reuse_gpu
                              ? "reusable"
                              : j.workers +
                                (j.workers === 1 ? " worker" : " workers")}
                          </Badge>
                          {j.tasks.map((t) => (
                            <Stack key={t.id} gap={1}>
                              <a href={reviewUrl(t.match, t.replay)}>
                                {t.match}
                              </a>
                              <Text size="xs" c={t.error ? "red" : "dimmed"}>
                                {j.tasks!.at(-1)!.wave > 1 &&
                                  "W" + t.wave + " · "}
                                {t.error ??
                                  (t.replay
                                    ? (t.final_labels === false
                                        ? "Check labels"
                                        : t.final_labels
                                          ? "Labels received"
                                          : "Imported") +
                                      " · " +
                                      clock(t.inference)
                                    : t.downloaded
                                      ? "Transferred"
                                      : j.finished
                                        ? j.stage
                                        : t.started
                                          ? scorerProgress(t, now)
                                          : "Pending")}
                              </Text>
                            </Stack>
                          ))}
                        </Stack>
                      ) : (
                        <a href={reviewUrl(j.match, j.replay)}>{j.match}</a>
                      )}
                      <Text size="xs">
                        {new Date(j.created * 1000).toLocaleString()}
                      </Text>
                      {j.config?.auto_period_only && "Auto only"}
                      {j.analysis_mode && j.analysis_mode !== "standard" && (
                        <Badge size="xs" color="orange" variant="light">
                          {j.analysis_mode === "batch"
                            ? "Skip previews"
                            : "Parallel analysis"}
                        </Badge>
                      )}
                      {j.watch && (
                        <Badge size="xs" variant="light">
                          Event watch
                        </Badge>
                      )}
                    </Table.Td>
                    <Table.Td data-field="GPU">
                      {tier(j.offer)}
                      <Text size="xs">
                        {j.offer.provider} · {price(j.offer)}/hr
                      </Text>
                    </Table.Td>
                    <Table.Td data-field="Status">
                      <Text
                        size="sm"
                        fw={600}
                        c={
                          cleanup || j.stage === "Failed"
                            ? "red"
                            : j.finished
                              ? "dimmed"
                              : "var(--accent)"
                        }
                      >
                        {queued
                          ? ready.includes(j)
                            ? "Queue #" + (ready.indexOf(j) + 1)
                            : "Video delayed"
                          : j.stage}
                      </Text>
                      {j.stage === "Waiting for next match" && j.idle_until && (
                        <Text size="xs">
                          Billed idle time · release in{" "}
                          {clock(Math.max(0, j.idle_until - now))}
                        </Text>
                      )}
                      {deferred && (
                        <Text size="xs">
                          GPU released. Import retries automatically when the
                          scorer is idle.
                        </Text>
                      )}
                      {queued && (
                        <Text size="xs">
                          {j.reason || "Up to " + j.slots + " at a time"}
                        </Text>
                      )}
                      {tracking &&
                        (j.tasks ? (
                          <Text size="xs">
                            {j.tasks.filter((t) => t.downloaded).length} of{" "}
                            {j.tasks.length} replays transferred
                          </Text>
                        ) : (
                          <>
                            <Text size="xs">{scorerProgress(j, now)}</Text>
                            {j.phase === "Tracking pipeline" &&
                              j.progress != null && (
                                <Progress
                                  size="sm"
                                  my={5}
                                  value={j.progress}
                                  aria-label="Tracking progress"
                                />
                              )}
                          </>
                        ))}
                      {j.failed_at &&
                        !(j.failed_at === "Cleanup required" && cleanup) && (
                          <Text size="xs">
                            {j.failed_at === "Cleanup required" &&
                            j.released &&
                            !j.key_pending
                              ? "Cleanup recovered"
                              : j.failed_at}
                          </Text>
                        )}
                      <SetupStatus job={j} now={now} />
                      <UploadProgress job={j} />
                      {j.processing_start &&
                        j.upload_start &&
                        j.upload_start <= j.processing_start && (
                          <Text size="xs" c="dimmed">
                            Setup from upload ·{" "}
                            {clock(j.processing_start - j.upload_start)}
                            {j.model_source === "Local"
                              ? " · local SAM 3"
                              : j.model_source === "Verified CDN"
                                ? " · verified CDN"
                                : ""}
                          </Text>
                        )}
                      {cleanup && (
                        <Text size="xs">
                          Check {j.offer.provider} now · {j.machine ?? j.id}
                        </Text>
                      )}
                      {queued && j.retry_after != null && (
                        <Text size="xs" c="orange">
                          Video retry {j.video_retries ?? 1} of 2 ·{" "}
                          {j.retry_after > now
                            ? "after " +
                              new Date(
                                j.retry_after * 1000,
                              ).toLocaleTimeString()
                            : "due when a slot opens"}{" "}
                          · no rental yet
                        </Text>
                      )}
                      {!queued && j.reason && <Text size="xs">{j.reason}</Text>}
                      {!queued && !!j.video_retries && (
                        <Text size="xs">Video retries · {j.video_retries}</Text>
                      )}
                      {j.stage === "Importing results" && (
                        <Text size="xs">
                          Transfer finished. Saving replay locally.
                        </Text>
                      )}
                      {j.stage === "Complete" && !j.tasks && (
                        <Text
                          size="xs"
                          c={j.final_labels === false ? "orange" : "dimmed"}
                        >
                          {j.final_labels === true
                            ? "Final label data received"
                            : j.final_labels === false
                              ? "No final label data · review replay"
                              : "Label status unavailable"}
                        </Text>
                      )}
                      {!!j.released && !declined(j) && (
                        <Text size="xs">Release confirmed</Text>
                      )}
                      {cleanup && j.key_pending && (
                        <Text size="xs" c="red">
                          Temporary key removal pending
                        </Text>
                      )}
                      {cleanup &&
                        !j.native_account &&
                        j.cleanup_retry_at != null && (
                          <Text size="xs">
                            Cleanup retry{" "}
                            {j.cleanup_retry_at > now
                              ? "after " +
                                new Date(
                                  j.cleanup_retry_at * 1000,
                                ).toLocaleTimeString()
                              : "due"}
                          </Text>
                        )}
                      {queued && j.expires && (
                        <Text size="xs">
                          Approval ends{" "}
                          {new Date(j.expires * 1000).toLocaleString()}
                        </Text>
                      )}
                    </Table.Td>
                    <Table.Td data-field="Processing">
                      {clock(
                        j.inference ??
                          (j.processing_start
                            ? (j.processing_end ?? j.released ?? end) -
                              j.processing_start
                            : undefined),
                      )}
                    </Table.Td>
                    <Table.Td data-field="Rental">{clock(rental)}</Table.Td>
                    <Table.Td data-field="Total">
                      {queued
                        ? "Waiting"
                        : clock(end - (j.started ?? j.created))}
                      <Text size="xs">{j.minutes} min limit</Text>
                    </Table.Td>
                    <Table.Td data-field="Cost">
                      {j.session_cost != null
                        ? price(j.offer, j.session_cost)
                        : rental != null
                          ? price(j.offer, (rental * j.offer.rate) / 3600)
                          : "—"}
                      <Text size="xs">
                        {j.session_cost != null
                          ? "Session"
                          : rental != null
                            ? "Estimate"
                            : ""}
                      </Text>
                    </Table.Td>
                    <Table.Td data-field="Actions">
                      {canImport && (
                        <Button
                          variant="light"
                          size="xs"
                          disabled={retryImport.isPending}
                          onClick={() => retryImport.mutate(j.id)}
                        >
                          Retry import only
                        </Button>
                      )}
                      {active(j) &&
                        !deferred &&
                        !j.stage.startsWith("Releasing") &&
                        j.stage !== "Importing results" && (
                          <Button
                            variant="light"
                            size="xs"
                            color="red"
                            disabled={stop.isPending}
                            loading={stop.isPending && stop.variables === j.id}
                            onClick={() => {
                              if (
                                queued ||
                                cleanup ||
                                confirm(
                                  j.tasks
                                    ? "Stop the entire batch and release its GPU?"
                                    : "Stop this match and release its GPU?",
                                )
                              )
                                stop.mutate(j.id);
                            }}
                          >
                            {queued
                              ? "Cancel"
                              : cleanup
                                ? "Retry cleanup"
                                : "Stop"}
                          </Button>
                        )}
                      {!j.tasks && j.stage === "Complete" && (
                        <a href={reviewUrl(j.match, j.replay)}>Open match →</a>
                      )}
                      {!j.tasks &&
                        !canImport &&
                        ["Failed", "Cancelled"].includes(j.stage) && (
                          <a
                            href={
                              "/analyze?match=" + encodeURIComponent(j.match)
                            }
                          >
                            Review &amp; retry →
                          </a>
                        )}
                    </Table.Td>
                  </Table.Tr>
                );
              })}
            </Table.Tbody>
          </Table>
        </div>
      )}
    </section>
  );
}
