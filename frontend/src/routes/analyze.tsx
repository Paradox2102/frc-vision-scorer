import { ProcessVideo, CloudHistory, useCloud } from "../Cloud";
import { createFileRoute } from "@tanstack/react-router";
import { useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import {
  Button,
  Select,
  Alert,
  Text,
  TextInput,
  FileInput,
  SegmentedControl,
  Tabs,
  Loader,
  Checkbox,
  Badge,
  Progress,
} from "@mantine/core";
import {
  IconPlayerPlayFilled,
  IconExternalLink,
  IconVideo,
  IconBrandYoutube,
  IconCamera,
} from "@tabler/icons-react";
import { Workspace, useCalibration, cameraName } from "../Workspace";
import {
  api,
  rendering,
  videoNotice,
  reviewUrl,
  trackingMessage,
  type Match,
  type Competition,
  type Replay,
} from "../model";
export const Route = createFileRoute("/analyze")({
  component: Page,
  validateSearch: (s: Record<string, unknown>) => ({
    match: s.match ? String(s.match) : undefined,
  }),
});
function Page() {
  return <Workspace page="Scorer">{(e) => <Scorer event={e} />}</Workspace>;
}
type Job = {
  job_id: string | null;
  match_key?: string;
  status: string;
  message?: string;
  progress?: number;
};
function Scorer({ event }: { event: Competition }) {
  const search = Route.useSearch(),
    nav = Route.useNavigate();
  const eventKey = event.event_key;
  const replays = useQuery({
    queryKey: ["replays"],
    queryFn: () => api<Replay[]>("/api/replays"),
    refetchInterval: (q) => (q.state.data?.some(rendering) ? 5000 : false),
  });
  const history = (replays.data || []).filter((r) =>
    r.match_key?.startsWith(eventKey + "_"),
  );
  const job = useQuery({
    queryKey: ["scorer-job"],
    queryFn: () => api<Job>("/api/job/active"),
    refetchInterval: (q) => (q.state.data?.job_id ? 1600 : 5000),
  });
  const [tab, setTab] = useState<string | null>(
    location.hash === "#cloud"
      ? "GPU runs"
      : location.hash === "#replays"
        ? "Replays"
        : location.hash === "#history"
          ? "Match history"
          : "Analysis",
  );
  const [monitor, setMonitor] = useState("");
  const [term, setTerm] = useState("");
  const queue = useCloud();
  const clouds = queue.data?.filter((j) => !j.finished) ?? [];
  const active = job.data?.job_id;
  const watching = monitor || active;
  const matches = event.matches;
  const m =
    matches.find((m) => m.key === (job.data?.match_key || search.match)) ||
    matches.find((m) => m.key === history[0]?.match_key) ||
    matches[0];
  const pick = (match: string) => {
    nav({ search: { match }, resetScroll: false });
    setTab("Analysis");
  };
  const label = (key: string) =>
    matches.find((m) => m.key === key)?.label || key;
  const classic =
    "/analyze/classic?" + new URLSearchParams({ match: m?.key || "" });
  return (
    <>
      <div className="line heading">
        <div>
          <small>
            {event.event_name} · {eventKey.slice(0, 4)}
          </small>
          <h1>Scorer</h1>
        </div>
        <div className="buttons">
          <Badge
            color={active || clouds.length ? "blue" : "gray"}
            variant="light"
          >
            {job.error
              ? "Disconnected"
              : job.isPending
                ? "Connecting"
                : active
                  ? "Job active"
                  : queue.error
                    ? "Queue unknown"
                    : queue.isPending
                      ? "Checking queue…"
                      : clouds.length
                        ? clouds.filter((j) => j.stage !== "Waiting").length +
                          " running · " +
                          clouds.filter((j) => j.stage === "Waiting").length +
                          " waiting"
                        : "Idle"}
          </Badge>
          <Button component="a" href="/admin" variant="light">
            Watch event
          </Button>
          <Button
            component="a"
            href={classic}
            variant="default"
            rightSection={<IconExternalLink size={16} />}
          >
            Advanced tools
          </Button>
        </div>
      </div>
      <Tabs value={tab} onChange={setTab}>
        <Tabs.List>
          {["Analysis", "GPU runs", "Replays", "Match history"].map((t) => (
            <Tabs.Tab key={t} value={t}>
              {t}
            </Tabs.Tab>
          ))}
        </Tabs.List>
        <Tabs.Panel value="GPU runs">
          <CloudHistory />
        </Tabs.Panel>
        <Tabs.Panel value="Analysis">
          {job.isPending ? (
            <Loader />
          ) : job.error ? (
            <Alert color="red">Cannot read the job status.</Alert>
          ) : watching ? (
            <section className="board">
              <div className="line">
                <h2>
                  {label(job.data.match_key || m?.key || "")} ·{" "}
                  {job.data.status || "Review results"}
                </h2>
                {!active && (
                  <Button
                    onClick={() => {
                      setMonitor("");
                      replays.refetch();
                    }}
                  >
                    New analysis
                  </Button>
                )}
              </div>
              <p>{job.data.message}</p>
              {active &&
                trackingMessage(job.data.message) &&
                job.data.progress != null && (
                  <>
                    <Text size="xs">
                      Tracking pipeline · {job.data.progress}%
                    </Text>
                    <Progress
                      mb="md"
                      aria-label="Tracking pipeline"
                      animated
                      value={job.data.progress}
                    />
                  </>
                )}
              <iframe
                className="workbench"
                title="Live analysis and results editor"
                src={classic + "&monitor=1"}
                onLoad={() => {
                  if (active) setMonitor(active);
                }}
              />
            </section>
          ) : m ? (
            <>
              <div className="line config-line">
                <Select
                  label="Match"
                  searchable
                  allowDeselect={false}
                  data={matches.map((x) => ({
                    value: x.key,
                    label:
                      x.label +
                      " · " +
                      [...x.red_teams, ...x.blue_teams].join(" / "),
                  }))}
                  value={m.key}
                  onChange={(v) => v && pick(v)}
                />
                <Button
                  component="a"
                  variant="default"
                  href={"/?match=" + m.key}
                >
                  Open match ↗
                </Button>
              </div>
              <Setup
                key={m.key}
                event={event}
                m={m}
                replay={history.find(
                  (r) => r.match_key === m.key && r.status === "complete",
                )}
                started={(id) => {
                  setMonitor(id);
                  job.refetch();
                }}
              />
            </>
          ) : (
            <p>No matches listed yet.</p>
          )}
        </Tabs.Panel>
        <Tabs.Panel value="Replays">
          <div className="replay-grid">
            {replays.isPending ? (
              <Loader />
            ) : replays.error ? (
              <Alert>Could not load replays.</Alert>
            ) : history.length ? (
              history.map((r) => (
                <section className="board" key={r.id}>
                  {tab === "Replays" && r.thumb_url && (
                    <img
                      key={r.thumb_url}
                      onError={(e) => (e.currentTarget.hidden = true)}
                      src={r.thumb_url}
                      alt="Replay thumbnail"
                    />
                  )}
                  <div className="line">
                    <h2>{label(r.match_key)}</h2>
                    <em>{r.status}</em>
                  </div>
                  <div className="buttons">
                    <a href={reviewUrl(r.match_key, r.id)}>Review match ↗</a>
                    {videoNotice(r) ?? <a href={r.video_url}>Video</a>}
                    <a href={"/api/replays/" + r.id + "/download/data"}>Data</a>
                  </div>
                </section>
              ))
            ) : (
              <p>No saved replays for this event.</p>
            )}
          </div>
          <Button
            variant="default"
            component="a"
            href="/analyze/classic#replays"
          >
            Replay library & identity corrections ↗
          </Button>
        </Tabs.Panel>
        <Tabs.Panel value="Match history">
          <section className="board">
            <div className="line">
              <h2>Event results</h2>
              <TextInput
                placeholder="Match or team"
                value={term}
                onChange={(e) => setTerm(e.target.value)}
              />
            </div>
            <div className="boardscroll">
              <table>
                <thead>
                  <tr>
                    <th>Match</th>
                    <th>Red</th>
                    <th>Blue</th>
                    <th>Official R / B</th>
                    <th>Analysis</th>
                  </tr>
                </thead>
                <tbody>
                  {matches
                    .filter((x) =>
                      [x.label, ...x.red_teams, ...x.blue_teams]
                        .join(" ")
                        .toLowerCase()
                        .includes(term.toLowerCase()),
                    )
                    .map((x) => (
                      <tr key={x.key}>
                        <td>
                          <a href={"/?match=" + x.key}>{x.label} ↗</a>
                        </td>
                        <td className="red">{x.red_teams.join(" · ")}</td>
                        <td className="blue">{x.blue_teams.join(" · ")}</td>
                        <td>
                          {x.red_score ?? "—"} / {x.blue_score ?? "—"}
                        </td>
                        <td>
                          <button onClick={() => pick(x.key)}>
                            {history.find((r) => r.match_key === x.key)
                              ?.status || "Set up"}{" "}
                            ↗
                          </button>
                        </td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
            <a href="/analyze/classic#history">
              Review saved predictions & notes ↗
            </a>
          </section>
        </Tabs.Panel>
      </Tabs>
    </>
  );
}
function Setup({
  event,
  m,
  replay,
  started,
}: {
  event: Competition;
  m: Match;
  replay?: Replay;
  started: (id: string) => void;
}) {
  const [source, setSource] = useState(
      m.video_key ? "Blue Alliance" : "Upload",
    ),
    [url, setURL] = useState(""),
    [file, setFile] = useState<File | null>(null),
    [auto, setAuto] = useState(false),
    [overlay, setOverlay] = useState(false);
  const cams = useCalibration(event.event_key);
  const link =
    source === "Blue Alliance"
      ? "https://www.youtube.com/watch?v=" + m.video_key
      : url.trim();
  const process = useMutation({
    mutationFn: async () => {
      if ((await api<Job>("/api/job/active")).job_id)
        throw Error("A job is already running.");
      const body = new FormData();
      body.set("match_key", m.key);
      if (source === "Upload" && file) body.set("video_file", file);
      else body.set("youtube_url", link);
      if (auto || overlay)
        body.set(
          "config_json",
          JSON.stringify({
            ...(auto ? { auto_period_only: true } : {}),
            ...(overlay ? { field_wireframe_overlay: true } : {}),
          }),
        );
      const job = await api<Job>("/api/infer", { method: "POST", body });
      if (!job.job_id) throw Error("The scorer did not return a job.");
      return job.job_id;
    },
    onSuccess: started,
  });
  return (
    <div className="ops-grid">
      <section className="board">
        <div className="line">
          <h2>Video source</h2>
          {replay && <em>Processed</em>}
        </div>
        <SegmentedControl
          fullWidth
          mt="md"
          value={source}
          onChange={setSource}
          data={[
            ...(m.video_key ? ["Blue Alliance"] : []),
            "YouTube URL",
            "Upload",
          ]}
        />
        {source === "Blue Alliance" ? (
          <>
            <a
              className="source-video"
              href={link}
              target="_blank"
              rel="noopener"
            >
              {replay?.thumb_url ? (
                <img
                  loading="lazy"
                  key={replay.thumb_url}
                  onError={(e) => (e.currentTarget.hidden = true)}
                  src={replay.thumb_url}
                  alt="Processed match"
                />
              ) : (
                <IconBrandYoutube size={48} />
              )}
              <span>
                <IconPlayerPlayFilled size={16} /> Watch {m.label} on YouTube ↗
              </span>
            </a>
          </>
        ) : source === "Upload" ? (
          <FileInput
            mt="lg"
            label="Match recording"
            placeholder="Choose a video file"
            accept="video/*"
            value={file}
            onChange={setFile}
            clearable
          />
        ) : (
          <TextInput
            label="YouTube URL"
            placeholder="https://www.youtube.com/watch?v=…"
            mt="lg"
            value={url}
            onChange={(e) => setURL(e.target.value)}
          />
        )}
        <div className="run-flags">
          <Checkbox
            label="Autonomous only"
            checked={auto}
            onChange={(e) => setAuto(e.currentTarget.checked)}
          />
          <Checkbox
            label="Show field wireframe"
            checked={overlay}
            onChange={(e) => setOverlay(e.currentTarget.checked)}
          />
        </div>
        {process.error && <Alert color="red">{process.error.message}</Alert>}
        <div className="line">
          <small>
            {source === "Blue Alliance"
              ? "Choose a cloud GPU or this Mac."
              : "Custom sources use the local scorer."}
          </small>
          {source === "Blue Alliance" ? (
            <ProcessVideo
              matches={event.matches}
              m={m}
              local={() => process.mutate()}
              loading={process.isPending}
              auto={auto}
              overlay={overlay}
              replay={!!replay}
            />
          ) : (
            <Button
              leftSection={<IconVideo />}
              loading={process.isPending}
              disabled={source === "Upload" ? !file : !link}
              onClick={() => process.mutate()}
            >
              {replay ? "Reprocess video" : "Process video"}
            </Button>
          )}
        </div>
      </section>
      <div className="ops-stack">
        <section className="board">
          <h2>Alliance lineup</h2>
          {(["red", "blue"] as const).map((c) => (
            <div className={"lineup " + c} key={c}>
              <b>{c} alliance</b>
              {(c === "red" ? m.red_teams : m.blue_teams).map((t) => (
                <a
                  key={t}
                  href={"/scouting?event=" + event.event_key + "&team=" + t}
                >
                  {t} <small>{event.teams[t]?.name}</small>
                </a>
              ))}
            </div>
          ))}
        </section>
        <section className="board">
          <div className="line">
            <h2>Camera readiness</h2>
            <IconCamera size={18} />
          </div>
          {Object.entries(cams.data?.cameras || {}).map(([key, v]) => (
            <div className="line version" key={key}>
              <span>{cameraName(key)}</span>
              <em>{v.status}</em>
            </div>
          ))}
          {!Object.keys(cams.data?.cameras || {}).length && (
            <p>No camera status available.</p>
          )}
          <a href="/calibrate">Check calibration ↗</a>
        </section>
      </div>
    </div>
  );
}
