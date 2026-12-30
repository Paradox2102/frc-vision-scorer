import { createFileRoute } from "@tanstack/react-router";
import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Alert,
  Badge,
  Checkbox,
  Button,
  Progress,
  Group,
  Loader,
  Modal,
  NumberInput,
  Select,
  SimpleGrid,
  Stack,
  Text,
  Divider,
} from "@mantine/core";
import {
  IconCloud,
  IconRadar,
  IconBrandYoutube,
  IconArrowUpRight,
  IconRefresh,
  IconLock,
} from "@tabler/icons-react";
import { CloudAccounts, useGpuProvider } from "../CloudAccounts";
import { Workspace, useCalibration, cameraName } from "../Workspace";
import { api, reviewUrl, type Competition } from "../model";
import {
  price,
  tier,
  post,
  type Offer,
  ProviderSelect,
  RentalWarning,
  useRates,
  useApproval,
  TransferHint,
  LocalFallback,
} from "../Cloud";

export const Route = createFileRoute("/admin")({ component: Page });
function Page() {
  return <Workspace page="Admin">{(e) => <Admin event={e} />}</Workspace>;
}

type Watch = {
  enabled: boolean;
  id?: string;
  event: string;
  offer: Offer;
  ready?: number;
  completed: number;
  submitted: number;
  active?: string;
  in_flight?: string[];
  slots?: number;
  reuse_gpu?: boolean;
  idle_minutes?: number;
  reserved_slots?: number;
  idle?: number;
  checked?: number;
  message: string;
  pending?: string[];
  remaining_cents?: number;
  reserve_cents?: number;
  failed?: number;
  cancelled?: number;
  waiting_video?: string[];
  replays?: Record<string, string>;
  budget_cents: number;
  limit: number;
  reported: number;
  minutes: number;
  expires: number;
  backlog: boolean;
  allow_local_sam3?: boolean;
};
type Preview = {
  supports_reuse?: boolean;
  queued?: string[];
  waiting_video?: string[];
  ready: number;
  processed: number;
  eligible: string[];
};
const url = "/api/cloud/watch";
const date = (n: number) =>
  new Date(n * 1000).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
function MatchList({ label, keys }: { label: string; keys: string[] }) {
  return (
    <details className="watch-results">
      <summary>
        {label} ({keys.length})
      </summary>
      <div className="watch-keys" role="region" aria-label={label} tabIndex={0}>
        {keys.map((key) => (
          <span key={key}>{key}</span>
        ))}
      </div>
    </details>
  );
}

function Admin({ event }: { event: Competition }) {
  const eventKey = event.event_key;
  const client = useQueryClient();
  const state = useQuery({
    queryKey: ["watch"],
    queryFn: () => api<Watch>(url),
    refetchInterval: 6000,
    retry: false,
  });
  const policy = state.data,
    enabled = !!policy?.enabled;
  const preview = useQuery({
    queryKey: ["preview", eventKey],
    queryFn: () => api<Preview>(url + "/" + eventKey + "/preview"),
    retry: false,
    refetchInterval: enabled ? 30000 : 120000,
  });
  const cal = useCalibration(eventKey);
  const cameras = Object.values(cal.data?.cameras ?? {});
  const calibrated =
    !!cal.data &&
    !cal.error &&
    !cal.data.running &&
    (cal.data.watch_ready ??
      cameras.some((c) => ["confirmed", "verified"].includes(c.status))) &&
    !cameras.some((c) => ["running", "ready", "failed"].includes(c.status));
  const { provider, setProvider, ready: providerReady } = useGpuProvider();
  const rates = useRates(provider, providerReady && !enabled);
  const [fallback, setFallback] = useState(false);
  const options = rates.data?.offers ?? [];
  const limits = rates.data?.timers.watch.map(String) ?? [];
  const [selected, setSelected] = useState<string | null>(null);
  const offer = options.find((o) => JSON.stringify(o) === selected);
  const [budget, setBudget] = useState<number | string>(3);
  const [minutes, setMinutes] = useState("60"),
    [hours, setHours] = useState("24");
  const [parallel, setParallel] = useState(false);
  const [reuse, setReuse] = useState(false);
  const [poolSize, setPoolSize] = useState("1");
  const [idle, setIdle] = useState<number | string>(10);
  const slots = reuse ? Number(poolSize) : parallel ? 2 : 1;
  const validIdle =
    typeof idle === "number" &&
    Number.isInteger(idle) &&
    idle >= 0 &&
    idle <= 30;
  const [backlog, setBacklog] = useState(false);
  const [reviewId, setReviewId] = useState<string | null>(null);
  const confirm = reviewId !== null;
  const stale = enabled || reviewId !== (policy?.id ?? "");
  const problem = useRef<HTMLDivElement>(null);
  const result = useRef<HTMLParagraphElement>(null);
  const reserve = offer
    ? Math.ceil((offer.rate * Number(minutes) * 100) / 60 - 1e-7)
    : 0;
  const cap = Math.round(Number(budget) * 100);
  const limit = reserve ? Math.floor(cap / reserve) : 0;
  // React Query publishes pending state asynchronously. A second Enter can
  // arrive first. Never defer a paid approval until network reconnection.
  const sending = useRef(false);
  const submit = (stop: boolean) => {
    if (sending.current) return;
    sending.current = true;
    change.mutate(stop);
  };
  const authorize = useApproval<Watch>(url);
  const change = useMutation({
    networkMode: "always",
    retry: false,
    onSettled: () => {
      sending.current = false;
    },
    mutationFn: (stop: boolean) =>
      stop
        ? api<Watch>(url + "/stop", post({ id: policy?.id }))
        : authorize({
            ...(fallback ? { allow_local_sam3: true } : {}),
            expected_watch_id: reviewId || null,
            event: eventKey,
            minutes: Number(minutes),
            hours: Number(hours),
            budget_cents: cap,
            ...(reuse ? { reuse_gpu: true, idle_minutes: idle } : {}),
            slots,
            offer,
            backlog,
            authorize: true,
          }),
    onError: () => {
      void state.refetch();
    },
    onSuccess: async (data) => {
      // A delayed pre-approval poll must not overwrite the server response.
      await client.cancelQueries({ queryKey: ["watch"] });
      client.setQueryData(["watch"], data);
      setReviewId(null);
      setSelected(null);
      setBacklog(false);
      setParallel(false);
      setReuse(false);
      setPoolSize("1");
      setIdle(10);
      setFallback(false);
      client.invalidateQueries({ queryKey: ["cloud"] });
      client.invalidateQueries({ queryKey: ["preview", eventKey] });
    },
  });
  useEffect(() => {
    if (change.error || (confirm && stale)) problem.current?.focus();
    else if (change.isSuccess && !confirm) result.current?.focus();
  }, [change.error, change.isSuccess, confirm, enabled, stale]);
  const counts = preview.data;
  const canEnable =
    calibrated &&
    !!counts &&
    !preview.error &&
    (!rates.data?.models.offline || fallback) &&
    limits.includes(minutes) &&
    !!offer &&
    cap <= 1000000 &&
    limit >= slots &&
    (!reuse || (validIdle && counts.supports_reuse === true)) &&
    !rates.isFetching &&
    !rates.error &&
    !state.error &&
    !enabled &&
    !!policy;
  return (
    <>
      <div className="line heading">
        <div>
          <small>
            {event.event_name} · {eventKey.slice(0, 4)}
          </small>
          <h1>Event watch</h1>
        </div>
        <div className="buttons">
          <Badge
            variant="light"
            color={state.error ? "orange" : enabled ? "blue" : "gray"}
          >
            {state.error
              ? "Status unknown"
              : !policy
                ? "Checking watch…"
                : enabled
                  ? "Watching " + policy.event
                  : "Automation off"}
          </Badge>
          <CloudAccounts provider={provider} />
          <Button
            component="a"
            href="/analyze#cloud"
            variant="default"
            rightSection={<IconArrowUpRight size={16} />}
          >
            GPU runs
          </Button>
        </div>
      </div>
      {state.error && (
        <Alert color="red" title="Watch status unavailable">
          {state.error.message}. Automatic rentals may still be enabled.{" "}
          {policy && "Showing the last known status."}
          <Button
            variant="default"
            ml="sm"
            loading={state.isFetching}
            onClick={() => state.refetch()}
          >
            Retry status
          </Button>
        </Alert>
      )}
      {state.isPending ? (
        <Loader />
      ) : (
        policy && (
          <div className="ops-grid">
            <div className="ops-stack">
              <section className="board">
                <Stack gap="md">
                  <div className="line">
                    <h2>
                      <IconRadar size={22} /> Automatic processing
                    </h2>
                    <Badge
                      color="gray"
                      variant="light"
                      leftSection={<IconLock size={12} />}
                    >
                      Local controls
                    </Badge>
                  </div>
                  <Text size="sm" c="dimmed">
                    Parallax checks The Blue Alliance every two minutes for
                    final scores and YouTube recordings.{" "}
                    {(enabled ? policy.reuse_gpu : reuse)
                      ? "Each GPU takes the next available match until its idle limit or rental deadline."
                      : "Each match gets its own rental, released after processing."}
                  </Text>
                  {policy?.id && (
                    <div className="watch-report">
                      <Group justify="space-between">
                        <Text fw={700}>
                          {policy.event} · {policy.offer.provider}
                        </Text>
                        <Badge
                          color={
                            state.error ? "orange" : enabled ? "blue" : "gray"
                          }
                        >
                          {state.error
                            ? "Last known"
                            : enabled
                              ? "Active"
                              : "Stopped"}
                        </Badge>
                      </Group>
                      <Text size="sm">
                        {tier(policy.offer)} · {price(policy.offer)}/hr ·{" "}
                        {policy.minutes} min per{" "}
                        {policy.reuse_gpu ? "rental" : "match"} ·{" "}
                        {policy.allow_local_sam3
                          ? "Local upload allowed"
                          : "Download required"}
                      </Text>
                      <Text size="sm">
                        {policy.backlog
                          ? "Include earlier videos"
                          : "New videos only"}{" "}
                        ·{" "}
                        {enabled
                          ? "Expires " + date(policy.expires)
                          : "Last watch"}
                      </Text>
                      <Divider my="sm" />
                      <Text
                        fw={600}
                        size="sm"
                        role="status"
                        ref={result}
                        tabIndex={-1}
                      >
                        {policy.message}
                      </Text>
                      {enabled &&
                        policy.message ===
                          "Waiting for the selected GPU and rate" && (
                          <Text size="sm">
                            Only the approved GPU and rate can start. Wait for
                            availability or stop watching and review a new
                            offer.
                          </Text>
                        )}
                      <Text size="sm">
                        {policy.reserved_slots ??
                          policy.in_flight?.length ??
                          (policy.active ? 1 : 0)}{" "}
                        of {policy.slots ?? 1} automatic slots reserved ·{" "}
                        {price(
                          policy.offer,
                          (policy.slots ?? 1) * policy.offer.rate,
                        )}
                        /hr maximum compute rate
                      </Text>
                      {policy.reuse_gpu && (
                        <Text size="sm" fw={600}>
                          GPU reuse · {policy.idle ?? 0} idle ·{" "}
                          {policy.idle_minutes} min idle limit
                        </Text>
                      )}
                      {(
                        policy.in_flight ??
                        (policy.active ? [policy.active] : [])
                      ).map((key) => (
                        <div key={key}>
                          <a href="/analyze#cloud">Check run · {key} →</a>
                        </div>
                      ))}
                      <Text size="sm">
                        {policy.completed} completed · {policy.submitted} of{" "}
                        {policy.limit} {policy.limit === 1 ? "start" : "starts"}{" "}
                        allocated · {policy.pending?.length ?? 0} pending
                      </Text>
                      {policy.remaining_cents != null && (
                        <div className="watch-funds">
                          <div>
                            <small>
                              {enabled ? "Unallocated" : "Unused at stop"}
                            </small>
                            <strong>
                              {price(
                                policy.offer,
                                policy.remaining_cents / 100,
                              )}
                            </strong>
                          </div>
                          <div>
                            <small>Allowance</small>
                            <strong>
                              {price(policy.offer, policy.budget_cents / 100)}
                            </strong>
                          </div>
                          <div>
                            <small>Provider reported</small>
                            <strong>
                              {price(policy.offer, policy.reported)}
                            </strong>
                          </div>
                        </div>
                      )}
                      {policy.remaining_cents == null && (
                        <Text size="sm">
                          {price(policy.offer, policy.reported)} reported ·{" "}
                          {price(policy.offer, policy.budget_cents / 100)}{" "}
                          allowance
                        </Text>
                      )}
                      {policy.reserve_cents != null && (
                        <Text size="xs">
                          Each start reserves{" "}
                          {price(policy.offer, policy.reserve_cents / 100)} or
                          the reported cost if higher. Reported costs may be
                          incomplete.
                        </Text>
                      )}
                      {enabled &&
                        policy.remaining_cents != null &&
                        policy.reserve_cents != null &&
                        policy.remaining_cents < policy.reserve_cents && (
                          <Text size="sm" fw={600}>
                            No allowance for another start.
                            {policy.active
                              ? " Existing reservations still apply."
                              : ""}
                          </Text>
                        )}
                      {!!(policy.failed || policy.cancelled) && (
                        <Alert color="orange">
                          {policy.failed ?? 0} failed or need cleanup ·{" "}
                          {policy.cancelled ?? 0} cancelled.{" "}
                          <a href="/analyze#cloud">Review GPU runs →</a>
                        </Alert>
                      )}
                      {!!policy.waiting_video?.length && enabled && (
                        <Text size="sm">
                          {policy.waiting_video.length} awaiting video ·{" "}
                          {policy.waiting_video.slice(0, 3).join(", ")}
                          {policy.waiting_video.length > 3 ? " …" : ""}
                        </Text>
                      )}
                      {enabled && (policy.waiting_video?.length ?? 0) > 3 && (
                        <MatchList
                          label="All awaiting video"
                          keys={policy.waiting_video!}
                        />
                      )}
                      {!!Object.keys(policy.replays ?? {}).length && (
                        <details className="watch-results">
                          <summary>
                            Imported matches (
                            {Object.keys(policy.replays!).length})
                          </summary>
                          {Object.keys(policy.replays!).map((key) => (
                            <a
                              key={key}
                              href={reviewUrl(key, policy.replays?.[key])}
                            >
                              {key} →
                            </a>
                          ))}
                        </details>
                      )}
                      <Progress
                        aria-label="Starts allocated"
                        value={
                          (policy.submitted / Math.max(1, policy.limit)) * 100
                        }
                      />
                      {enabled && !policy.backlog && (
                        <Text size="xs">
                          Videos already available at activation stay excluded,
                          even if listed in the match feed.
                        </Text>
                      )}
                      {enabled && !!policy.pending?.length && (
                        <Text size="sm">
                          Next in line · {policy.pending.slice(0, 4).join(", ")}
                          {policy.pending.length > 4 ? " …" : ""}
                        </Text>
                      )}
                      {enabled && (policy.pending?.length ?? 0) > 4 && (
                        <MatchList
                          label="All pending matches"
                          keys={policy.pending!}
                        />
                      )}
                      {enabled && policy.event !== eventKey && (
                        <Alert color="orange">
                          This watch still covers {policy.event}. Switching the
                          displayed event does not move it.
                        </Alert>
                      )}
                      {policy.checked && (
                        <Text size="xs" c="dimmed">
                          Last check {date(policy.checked)}
                        </Text>
                      )}
                      {enabled && (
                        <Group mt="sm">
                          <Button
                            color="red"
                            variant="light"
                            loading={change.isPending}
                            onClick={() => submit(true)}
                          >
                            Stop watching
                          </Button>
                          <Text size="xs">
                            Waiting watch jobs are cancelled. Active runs finish
                            unless stopped in GPU runs.
                          </Text>
                        </Group>
                      )}
                    </div>
                  )}
                  {!enabled && (
                    <>
                      <div
                        className="cloud-options"
                        role="group"
                        aria-label="Which recordings to process"
                      >
                        {[false, true].map((include) => (
                          <button
                            key={String(include)}
                            type="button"
                            aria-pressed={backlog === include}
                            onClick={() => setBacklog(include)}
                          >
                            <strong>
                              {include
                                ? "Existing + new videos"
                                : "New videos only"}
                            </strong>
                            <span>
                              {include
                                ? counts
                                  ? counts.eligible.length +
                                    " unprocessed now, then new arrivals"
                                  : "Include unprocessed recordings"
                                : "Skip videos already available at activation"}
                            </span>
                          </button>
                        ))}
                      </div>
                      <Divider />
                      <div className="line">
                        <h2>
                          <IconCloud size={21} /> Cloud GPU
                        </h2>
                        <Button
                          size="compact-sm"
                          variant="subtle"
                          loading={rates.isFetching}
                          leftSection={<IconRefresh size={15} />}
                          onClick={() => {
                            setSelected(null);
                            change.reset();
                            rates.refetch();
                          }}
                        >
                          Refresh rates
                        </Button>
                      </div>
                      <ProviderSelect
                        value={provider}
                        onChange={(v) => {
                          setProvider(v);
                          setParallel(false);
                          setReuse(false);
                          setPoolSize("1");
                          setMinutes("60");
                          setFallback(false);
                          setSelected(null);
                          change.reset();
                        }}
                      />
                      {rates.error ? (
                        <Alert color="orange">{rates.error.message}</Alert>
                      ) : rates.isPending ? (
                        <Loader />
                      ) : rates.data?.models.blocked.length ? (
                        <TransferHint models={rates.data.models} />
                      ) : !options.length ? (
                        <Alert color="orange">
                          No compatible GPUs are currently available.
                        </Alert>
                      ) : (
                        <>
                          <Select
                            label="GPU and approved rate"
                            placeholder="Choose an available GPU"
                            data={options.map((o) => ({
                              value: JSON.stringify(o),
                              label:
                                tier(o) +
                                " · " +
                                o.vram +
                                " GB · " +
                                price(o) +
                                "/hr",
                            }))}
                            value={offer ? selected : null}
                            onChange={(v) => {
                              setSelected(v);
                              setParallel(false);
                            }}
                            description="On demand avoids spot interruptions. A rate change pauses new starts."
                          />
                          <SimpleGrid cols={{ base: 1, sm: 3 }}>
                            <Select
                              label="Watch duration"
                              data={["6", "12", "24", "48", "72"].map(
                                (value) => ({ value, label: value + " hours" }),
                              )}
                              value={hours}
                              allowDeselect={false}
                              onChange={(v) => v && setHours(v)}
                            />
                            <Select
                              label={reuse ? "Rental timeout" : "Match timeout"}
                              data={limits.map((value) => ({
                                value,
                                label: value + " min",
                              }))}
                              value={limits.includes(minutes) ? minutes : null}
                              placeholder="Choose timeout"
                              allowDeselect={false}
                              onChange={(v) => v && setMinutes(v)}
                            />
                            <NumberInput
                              label={
                                "Budget" +
                                (offer ? " (" + offer.currency + ")" : "")
                              }
                              min={0.01}
                              max={10000}
                              decimalScale={2}
                              value={budget}
                              onChange={setBudget}
                            />
                          </SimpleGrid>
                          {offer && counts?.supports_reuse && (
                            <Checkbox
                              label="Reuse GPUs between matches"
                              description="Set up once per rental. Each GPU processes one match at a time and takes another when free."
                              checked={reuse}
                              onChange={(e) => {
                                setReuse(e.currentTarget.checked);
                                setParallel(false);
                                setPoolSize("1");
                              }}
                            />
                          )}
                          {offer && reuse && (
                            <>
                              <SimpleGrid cols={{ base: 1, sm: 2 }}>
                                <Select
                                  label="Maximum GPUs"
                                  data={["1", "2", "3", "4"]}
                                  allowDeselect={false}
                                  value={poolSize}
                                  onChange={(v) => v && setPoolSize(v)}
                                />
                                <NumberInput
                                  label="Idle minutes before release"
                                  value={idle}
                                  onChange={setIdle}
                                  allowDecimal={false}
                                  min={0}
                                  max={30}
                                  error={!validIdle && "Choose 0–30 minutes"}
                                />
                              </SimpleGrid>
                              <Text size="sm">
                                Idle time is billed. Set 0 to release when the
                                queue empties. Setup, transfers and all matches
                                share one rental timer. An idle GPU can release
                                early when another match is unlikely to fit.
                              </Text>
                            </>
                          )}
                          {offer && !reuse && (
                            <Checkbox
                              label="Allow two simultaneous rentals"
                              description={
                                "At 30 minutes per match, " +
                                (parallel
                                  ? "two slots could finish about 4 matches/hour."
                                  : "one slot could finish about 2 matches/hour.") +
                                " Capacity and shared uploads can slow processing."
                              }
                              checked={parallel}
                              onChange={(e) =>
                                setParallel(e.currentTarget.checked)
                              }
                            />
                          )}
                          {offer && (
                            <Text size="sm" fw={600}>
                              {price(offer, reserve / 100)} reserved per start ·
                              up to {limit}{" "}
                              {reuse
                                ? limit === 1
                                  ? "rental"
                                  : "rentals"
                                : limit === 1
                                  ? "match"
                                  : "matches"}{" "}
                              ·{" "}
                              {reuse
                                ? slots +
                                  (slots === 1 ? " GPU" : " GPUs") +
                                  " at once"
                                : parallel
                                  ? "two GPUs at once"
                                  : "one GPU at a time"}{" "}
                              · {price(offer, slots * offer.rate)}/hr maximum
                              compute rate
                            </Text>
                          )}
                          <Text size="xs" c="dimmed">
                            {rates.data?.timers.guard === "native" && (
                              <strong>
                                Jarvis AutoPause requires a 60-minute watch
                                timeout.{" "}
                              </strong>
                            )}
                            Each start uses a full timeout from the allowance.
                            Storage, rounding and release delays can add charges
                            to the provider bill.
                          </Text>
                          {rates.data && (
                            <TransferHint models={rates.data.models} />
                          )}
                          <LocalFallback
                            checked={fallback}
                            onChange={setFallback}
                            watch
                          />
                          {offer && limit < slots && (
                            <Alert color="orange">
                              Set a budget of at least{" "}
                              {price(offer, (slots * reserve) / 100)} for{" "}
                              {reuse
                                ? slots + " rental timers"
                                : parallel
                                  ? "two simultaneous starts or switch back to one slot"
                                  : "one match"}
                              .
                            </Alert>
                          )}
                          {offer &&
                            !reuse &&
                            backlog &&
                            counts &&
                            limit > 0 &&
                            counts.eligible.length >= limit && (
                              <Alert color="orange">
                                Existing videos could use all approved starts.{" "}
                                {limit} of {counts.eligible.length} fit before
                                new arrivals.
                                {reserve * counts.eligible.length <= 1000000 &&
                                  limit < counts.eligible.length && (
                                    <div>
                                      <Button
                                        variant="subtle"
                                        color="orange"
                                        size="compact-sm"
                                        mt={8}
                                        onClick={() =>
                                          setBudget(
                                            (reserve * counts.eligible.length) /
                                              100,
                                          )
                                        }
                                      >
                                        Set budget for {counts.eligible.length}{" "}
                                        ·{" "}
                                        {price(
                                          offer,
                                          (reserve * counts.eligible.length) /
                                            100,
                                        )}
                                      </Button>
                                    </div>
                                  )}
                              </Alert>
                            )}
                          {!calibrated && !cal.isPending && (
                            <Text size="sm">
                              {cal.error
                                ? "Camera status unavailable. "
                                : Object.entries(cal.data?.cameras ?? {})
                                    .filter(([, c]) =>
                                      ["running", "ready", "failed"].includes(
                                        c.status,
                                      ),
                                    )
                                    .map(
                                      ([key, c]) =>
                                        cameraName(key) +
                                        " (" +
                                        c.status +
                                        ") ",
                                    )
                                    .join(" ")}
                              <a href="/calibrate">
                                Check all cameras and save a main view before
                                enabling →
                              </a>
                            </Text>
                          )}
                          <Button
                            disabled={!canEnable}
                            onClick={() => {
                              change.reset();
                              setReviewId(policy?.id ?? "");
                            }}
                          >
                            Review automation
                          </Button>
                        </>
                      )}
                    </>
                  )}
                  {change.error && !confirm && (
                    <Alert ref={problem} tabIndex={-1} color="red">
                      {change.error.message}
                    </Alert>
                  )}
                </Stack>
              </section>
            </div>
            <div className="ops-stack">
              <section className="board">
                <Stack gap="sm">
                  <h2>
                    <IconBrandYoutube size={22} /> Match feed
                  </h2>
                  <Text size="sm">
                    {event.event_name} · {eventKey}
                  </Text>
                  {preview.error ? (
                    <Alert color="orange">{preview.error.message}</Alert>
                  ) : !counts ? (
                    <Loader />
                  ) : (
                    <>
                      <div className="line">
                        <Text size="sm">Completed with video</Text>
                        <b>{counts.ready}</b>
                      </div>
                      <div className="line">
                        <Text size="sm">Already processed</Text>
                        <b>{counts.processed}</b>
                      </div>
                      <div className="line">
                        <Text size="sm">Available outside queue</Text>
                        <b>{counts.eligible.length}</b>
                      </div>
                      {counts.queued && (
                        <div className="line">
                          <a href="/analyze#cloud">Queued or running →</a>
                          <b>{counts.queued.length}</b>
                        </div>
                      )}
                      {counts.waiting_video && (
                        <>
                          <div className="line">
                            <Text size="sm">Scored, awaiting video</Text>
                            <b>{counts.waiting_video.length}</b>
                          </div>
                          {!!counts.waiting_video.length && (
                            <Text c="dimmed" size="xs">
                              {counts.waiting_video.slice(0, 4).join(", ")}
                              {counts.waiting_video.length > 4 ? " …" : ""} ·
                              Can qualify when videos arrive.
                            </Text>
                          )}
                        </>
                      )}
                      <Divider />
                      <Text size="xs" c="dimmed">
                        From The Blue Alliance ·{" "}
                        {date(preview.dataUpdatedAt / 1000)}
                      </Text>
                      {(counts.waiting_video?.length ?? 0) > 4 && (
                        <MatchList
                          label="All delayed videos"
                          keys={counts.waiting_video!}
                        />
                      )}
                      {counts.eligible.length > 0 && (
                        <MatchList
                          label="Available matches"
                          keys={counts.eligible}
                        />
                      )}
                    </>
                  )}
                  <Button
                    variant="light"
                    size="sm"
                    loading={preview.isFetching}
                    onClick={() => preview.refetch()}
                  >
                    Check feed
                  </Button>
                </Stack>
              </section>
              <section className="board">
                <Stack gap="sm">
                  <h2>Before you start</h2>
                  <a href="/calibrate">
                    {cal.isPending
                      ? "Checking cameras…"
                      : calibrated
                        ? "Calibration confirmed"
                        : "Review camera calibration"}{" "}
                    ↗
                  </a>
                  <Text size="sm">
                    Keep the scorer awake, online and running Parallax. You can
                    close the browser. The watch stays pinned to its event if
                    you browse another one.
                  </Text>
                  <Text size="sm">
                    Manual jobs take priority. A reservation covers one rental
                    through import, including video retries. Failed or cancelled
                    automatic runs stop the watch for review.
                  </Text>
                  <Text size="sm" c="dimmed">
                    This scorer starts rentals after approval and downloads each
                    replay over SSH. Open GPU accounts to check access.
                  </Text>
                </Stack>
              </section>
            </div>
          </div>
        )
      )}
      <Modal
        opened={confirm}
        returnFocus={!change.isSuccess}
        closeButtonProps={{
          "aria-label": "Close review",
          disabled: change.isPending,
        }}
        onClose={() => !change.isPending && setReviewId(null)}
        title={<b>Authorize automatic rentals</b>}
        centered
      >
        {change.isPending && (
          <Text role="status" fw={600}>
            Checking approval with the scorer…
          </Text>
        )}
        {!change.isPending && (stale || !canEnable || change.error) && (
          <Alert
            color="red"
            tabIndex={-1}
            ref={problem}
            title="Check watch status before continuing"
          >
            {stale
              ? "The event watch changed during review."
              : (change.error?.message ??
                "Watch, camera, feed or offer details are unavailable.")}{" "}
            Close this review and check the latest details before authorizing.
          </Alert>
        )}
        {offer && (
          <Stack>
            <Text>
              {event.event_name} ({eventKey}) · {hours} hours ·{" "}
              {backlog
                ? "include earlier unprocessed videos"
                : "new videos only"}
            </Text>
            <Text>
              {offer.provider} · {tier(offer)} at {price(offer)}/hr per GPU. Up
              to {limit} paid {limit === 1 ? "start" : "starts"} at {minutes}{" "}
              minutes.{" "}
              {fallback
                ? "Local SAM 3 upload allowed on every start."
                : "Require verified SAM 3 download."}
            </Text>
            <RentalWarning offer={offer} />
            {reuse && (
              <Alert color="blue" title="Reuse GPUs between matches">
                Up to {slots} {slots === 1 ? "GPU" : "GPUs"} at a time. Each
                rental can process multiple recordings for up to {minutes}{" "}
                minutes including setup. Idle time is billed for up to {idle}{" "}
                minutes per gap. Stopping the watch lets current matches finish
                and releases idle GPUs.
              </Alert>
            )}
            {slots > 1 ? (
              <Alert
                color="orange"
                title={
                  slots === 2
                    ? "Two simultaneous rentals"
                    : slots + " simultaneous rentals"
                }
              >
                Up to {price(offer, slots * offer.rate)}/hr combined. All
                rentals can start before the first finishes. Each reserves{" "}
                {price(offer, reserve / 100)} from the same allowance. Stopping
                the watch leaves active matches running.
                {fallback && !!rates.data?.models.checkpoint_bytes && (
                  <>
                    {" "}
                    Concurrent local uploads need at least{" "}
                    {Math.ceil(
                      (slots * rates.data.models.checkpoint_bytes * 8) /
                        rates.data.models.local_timeout /
                        1e5,
                    ) / 10}{" "}
                    Mbps combined, plus overhead.
                  </>
                )}
              </Alert>
            ) : (
              <Text size="sm">One automatic GPU at a time.</Text>
            )}
            {counts && (
              <Alert color="blue">
                {backlog && reuse
                  ? counts.eligible.length +
                    " existing videos are eligible. How many fit depends on processing time."
                  : backlog
                    ? "Up to " +
                      Math.min(limit, counts.eligible.length) +
                      " of " +
                      counts.eligible.length +
                      " existing videos can start within this allowance."
                    : "Videos available at activation will be skipped."}{" "}
                New arrivals use{" "}
                {reuse
                  ? "available rental time or remaining starts"
                  : "any remaining starts"}
                . Counts may change before activation.
              </Alert>
            )}
            <Text size="sm">
              Recordings, rosters, calibration, models and the scorer will be
              sent to temporary instances without further prompts. The compute
              allowance excludes storage and release delays.
            </Text>
            <Button
              variant="default"
              data-autofocus
              disabled={change.isPending}
              onClick={() => setReviewId(null)}
            >
              Back to settings
            </Button>
            <Button
              disabled={
                !canEnable || stale || !!change.error || change.isPending
              }
              loading={change.isPending}
              onClick={() => submit(false)}
            >
              Enable watch · {price(offer, cap / 100)} allowance
            </Button>
          </Stack>
        )}
      </Modal>
    </>
  );
}
