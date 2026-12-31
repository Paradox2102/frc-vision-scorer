import { PositionReview } from "./PositionReview";
import { Scouting, Update } from "./Scouting";
import { useQueries, useQuery } from "@tanstack/react-query";
import { useState, useRef, useEffect } from "react";
import {
  Alert,
  Loader,
  SegmentedControl,
  Tabs,
  Accordion,
  Select,
} from "@mantine/core";
import {
  IconPlayerPlayFilled,
  IconPlayerPauseFilled,
  IconVolume,
  IconVolumeOff,
  IconMaximize,
  IconMicrophone,
  IconArrowUpRight,
} from "@tabler/icons-react";
import {
  api,
  stamp,
  atTime,
  lastUpdate,
  phaseAt,
  followerSync,
  videoNotice,
  type Match,
  type Competition,
  type Report,
  type Replay,
  type Frame,
} from "./model";

type Props = {
  m: Match;
  event: Competition;
  replay: Replay;
  team?: string;
  choose: (t: string) => void;
};
export function Review(props: Props) {
  const { event, m, replay } = props;
  const teams = [...m.red_teams, ...m.blue_teams];
  const reviews = useQueries({
    queries: teams.map((t) => ({
      queryKey: ["report", event.event_key, t, replay.id],
      queryFn: async () =>
        (
          await api<Report[]>(
            "/api/scouting/" + event.event_key + "/ratings/" + t,
          )
        ).find((r) => r.replay === replay.id) ?? null,
      staleTime: Infinity,
    })),
  });
  const meta = useQuery({
    queryKey: ["meta", replay.id],
    queryFn: () => api<{ frames: Frame[] }>("/api/replays/" + replay.id),
    staleTime: Infinity,
  });
  if (meta.isPending || reviews.some((r) => r.isPending))
    return <Loader m="xl" />;
  const reports = reviews.map((r) => r.data);
  const data = reports.find((r) => r != null);
  const notice = videoNotice(replay);
  if (
    notice &&
    (!data?.broadcast || !data.source_fps || !meta.data?.frames?.length)
  )
    return <Alert>{notice}</Alert>;
  if (!meta.data?.frames?.length || !data || !data.source_fps)
    return (
      <Alert>
        Timing data unavailable.{" "}
        <a href={replay.video_url}>Watch annotated video</a>
      </Alert>
    );
  return (
    <Player
      {...props}
      frames={meta.data.frames}
      data={data}
      teams={teams}
      reports={reports}
    />
  );
}
function Player({
  event,
  m,
  replay,
  team,
  choose,
  teams,
  frames,
  data,
  reports,
}: Props & {
  frames: Frame[];
  data: Report;
  teams: string[];
  reports: (Report | null | undefined)[];
}) {
  const main = useRef<HTMLVideoElement>(null),
    hud = useRef<HTMLVideoElement>(null);
  const [mode, setMode] = useState(data.broadcast ? "Broadcast" : "Annotated"),
    [tab, setTab] = useState<string | null>("Playback"),
    [time, setTime] = useState(0),
    [length, setLength] = useState(0),
    [playing, setPlaying] = useState(false),
    [muted, setMuted] = useState(false),
    [error, setError] = useState("");
  const fps = data.source_fps;
  const notice = videoNotice(replay);
  const frame = atTime(frames, time, fps);
  const interval = frames[1]?.t - frames[0].t || 0.1;
  const available = frame && time - frame.frame_num / fps < interval + 0.001;
  const [aligned, setAligned] = useState(false);
  const [final, setFinal] = useState(false);
  const selected = team && teams.includes(team) ? team : teams[0];
  const report = reports[teams.indexOf(selected)];
  const phase = data.phases.find(
    (p) => p.phase !== "teleop" && time >= p.start_s && time < p.end_s,
  );
  const notes = reports
    .flatMap((r, i) => (r?.notes || []).map((n) => ({ ...n, team: teams[i] })))
    .sort((a, b) => a.t_video - b.t_video);
  const [focus, setFocus] = useState(false);

  const source = data.broadcast
    ? "/api/scouting/" + event.event_key + "/broadcast/" + replay.id
    : replay.video_url;
  function seek(t: number, inspect = false) {
    const v = main.current!;
    if (inspect) v.pause();
    const cursor = data.broadcast
      ? Math.max(0, t)
      : (atTime(frames, t, fps)?.t ?? 0);
    // Place an inspection seek just inside the chosen sample, including rounded HUD timestamps.
    v.currentTime = cursor + (inspect ? Math.min(0.005, interval / 4) : 0);
    setTime(Math.max(0, t));
    if (!inspect) v.play().catch(() => setError("Press play to continue."));
  }
  useEffect(() => {
    const master = main.current!,
      overlay = hud.current;
    let raf = 0;
    function tick() {
      const sec = master.currentTime;
      const sourceTime = data.broadcast
        ? sec
        : frames[
            Math.min(
              frames.length - 1,
              Math.floor((sec * frames.length) / master.duration) || 0,
            )
          ].frame_num / fps;
      // Keep decoding at native speed. Render statistics only at replay cadence.
      setTime((previous) =>
        master.paused ||
        master.seeking ||
        Math.abs(previous - sourceTime) >= Math.min(interval, 0.05)
          ? sourceTime
          : previous,
      );
      // Both views follow the broadcast continuously. A view change never
      // touches play(), currentTime, or the audio track.
      if (overlay) {
        const f = atTime(frames, sourceTime, fps);
        if (
          !f ||
          sourceTime - f.frame_num / fps >= interval + 0.001 ||
          overlay.readyState < 1
        ) {
          if (!overlay.paused) overlay.pause();
          setAligned(false);
        } else {
          const target = f.t + Math.max(0, sourceTime - f.frame_num / fps);
          const running =
            !master.paused && !master.seeking && master.readyState >= 3;
          const sync = followerSync(
            target - overlay.currentTime,
            running,
            interval,
          );
          if (!running && !overlay.paused) overlay.pause();
          if (!overlay.seeking && !master.seeking && sync.seek)
            overlay.currentTime = target;
          const rate = master.playbackRate * sync.rate;
          if (Math.abs(overlay.playbackRate - rate) > 0.01)
            overlay.playbackRate = rate;
          setAligned(
            !overlay.seeking && overlay.readyState >= 2 && sync.visible,
          );
          if (running && overlay.paused && !overlay.ended && !overlay.error) {
            overlay.play().catch((e) => {
              if (e.name !== "AbortError")
                setError(
                  "Annotated playback unavailable. The broadcast is still available.",
                );
            });
          }
        }
      }
      raf = requestAnimationFrame(tick);
    }
    tick();
    return () => {
      cancelAnimationFrame(raf);
      overlay?.pause();
      setAligned(false);
    };
  }, [frames, data.broadcast, fps, interval, notice]);
  function toggle() {
    const v = main.current!;
    if (v.paused) v.play().catch(() => setError("Unable to play this video."));
    else v.pause();
  }
  const score = final
    ? { red: m.red_score, blue: m.blue_score }
    : frame?.scores;
  const update = lastUpdate(data.points, time);
  const shown = focus ? notes.filter((n) => n.team === selected) : notes;
  return (
    <>
      <div className="workspace">
        <section className="player">
          <div className="line">
            <h2>Match replay</h2>
            {replay.layers_url && (
              <a className="detail" href={replay.layers_url}>
                Layers and announcer <IconArrowUpRight size={16} />
              </a>
            )}
            <SegmentedControl
              size="xs"
              data={
                notice
                  ? ["Broadcast"]
                  : data.broadcast
                    ? ["Broadcast", "Annotated"]
                    : ["Annotated"]
              }
              value={mode}
              onChange={(s) => {
                setError("");
                setMode(s);
              }}
            />
          </div>
          {notice && <Alert>{notice}</Alert>}
          <div className="screen">
            <div className="picture" onClick={toggle}>
              <video
                ref={main}
                src={source}
                playsInline
                preload="auto"
                muted={muted}
                onLoadedMetadata={(e) => {
                  setLength(e.currentTarget.duration);
                  if (data.broadcast)
                    e.currentTarget.currentTime =
                      frames[0].frame_num / fps + 0.001;
                }}
                onPlay={() => setPlaying(true)}
                onPause={() => setPlaying(false)}
                onError={() =>
                  setError("Recording unavailable. Check the local video file.")
                }
              />
              {data.broadcast && !notice && (
                <video
                  className="overlay"
                  style={{
                    opacity:
                      mode === "Annotated" && available && aligned ? 1 : 0,
                  }}
                  ref={hud}
                  src={replay.video_url}
                  muted
                  playsInline
                  preload="auto"
                  onError={() => setError("Annotated replay unavailable.")}
                />
              )}
              {!playing && (
                <span className="play">
                  <IconPlayerPlayFilled size={24} />
                </span>
              )}
            </div>
            <div className="controls">
              <button aria-label={playing ? "Pause" : "Play"} onClick={toggle}>
                {playing ? <IconPlayerPauseFilled /> : <IconPlayerPlayFilled />}
              </button>
              <button
                aria-label={muted ? "Unmute" : "Mute"}
                onClick={() => setMuted(!muted)}
              >
                {muted ? <IconVolumeOff /> : <IconVolume />}
              </button>
              <span>{stamp(main.current?.currentTime || 0)}</span>
              <input
                aria-label="Video time"
                type="range"
                min={0}
                max={length}
                step=".01"
                value={main.current?.currentTime || 0}
                onChange={(e) => {
                  main.current!.currentTime = +e.target.value;
                }}
              />
              <span>{stamp(length)}</span>
              <button
                aria-label="Full screen"
                onClick={() =>
                  document.fullscreenElement
                    ? document.exitFullscreen()
                    : main.current?.closest(".screen")?.requestFullscreen()
                }
              >
                <IconMaximize />
              </button>
            </div>
          </div>
          {error && <Alert color="red">{error}</Alert>}
          {mode === "Annotated" && !available && data.broadcast && (
            <small>Outside tracked footage · showing broadcast</small>
          )}
          <div className="phases">
            {data.phases
              .filter(
                (p) =>
                  !["between", "teleop"].includes(p.phase) ||
                  (p.phase === "teleop" &&
                    !data.phases.some((q) => q.phase === "shift1")),
              )
              .map((p) => (
                <button
                  key={p.phase}
                  aria-pressed={phase === p}
                  onClick={() => seek(p.start_s)}
                >
                  {data.ratings.find((s) => s.key === p.phase)?.label ||
                    p.phase}
                </button>
              ))}
          </div>
          <PositionReview
            team={selected}
            choose={choose}
            frames={frames}
            data={data}
            time={time}
            frame={available ? frame : undefined}
            seek={seek}
            match={m}
          />
        </section>
        <section className="stats">
          <Tabs
            value={tab}
            onChange={(v) => {
              setTab(v);
              if (v !== "Ratings") setFinal(v === "Final");
            }}
          >
            <Tabs.List grow>
              {["Playback", "Final", "Ratings"].map((t) => (
                <Tabs.Tab value={t} key={t}>
                  {t}
                </Tabs.Tab>
              ))}
            </Tabs.List>
          </Tabs>
          {tab !== "Ratings" ? (
            <>
              <div className="score">
                {(["red", "blue"] as const).map((c) => (
                  <div className={c} key={c}>
                    {c}
                    <strong>{score?.[c] ?? "—"}</strong>
                  </div>
                ))}
              </div>
              <small>
                {final
                  ? "Official final · The Blue Alliance"
                  : "Video score · " + stamp(time) + " · OCR estimate"}
              </small>
              {!final && <Update data={data} time={time} />}
              <table>
                <thead>
                  <tr>
                    <th>Team</th>
                    <th>Volleys</th>
                    <th>Passes</th>
                    <th>Est. pts</th>
                  </tr>
                </thead>
                <tbody>
                  {teams.map((t) => {
                    const acts = data.actions.filter(
                      (a) =>
                        String(a.robot) === t && (final || a.t_start <= time),
                    );
                    const live = !final && acts.find((a) => a.t_end >= time);
                    const pts = data.points.reduce(
                      (sum, p) =>
                        sum +
                        (final || p.t <= time ? Number(p.splits[t] || 0) : 0),
                      0,
                    );
                    return (
                      <tr
                        key={t}
                        data-recent={
                          !final && time - update.at < 3 && !!update.deltas[t]
                        }
                      >
                        <td>
                          <button
                            className={m.red_teams.includes(t) ? "red" : "blue"}
                            onClick={() => {
                              choose(t);
                              setTab("Ratings");
                            }}
                          >
                            {t} {live && <em>{live.action}</em>}
                          </button>
                        </td>
                        <td>
                          {acts.filter((a) => a.action === "shooting").length ||
                            "—"}
                        </td>
                        <td>
                          {acts.filter((a) => a.action === "passing").length ||
                            "—"}
                        </td>
                        <td>{pts ? pts.toFixed(1) : "—"}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              <small>
                Robot stats are estimates. A dash means no positive attribution
                recorded. Select a team for ratings.
              </small>
            </>
          ) : (
            <>
              <Select
                mt="md"
                aria-label="Team"
                value={selected}
                allowDeselect={false}
                data={teams.map((t) => ({
                  value: t,
                  label: t + " · " + (event.teams[t]?.name || ""),
                }))}
                onChange={(t) => t && choose(t)}
              />
              {report ? (
                <Grades
                  report={report}
                  team={selected}
                  phase={phaseAt(data.phases, time)}
                />
              ) : (
                <p>No scouting report available.</p>
              )}
              <a
                className="detail"
                href={
                  "/scouting/classic?event=" +
                  event.event_key +
                  "&team=" +
                  selected
                }
              >
                Review evidence & edit <IconArrowUpRight size={16} />
              </a>
            </>
          )}
        </section>
      </div>
      <Scouting
        event={event}
        match={m}
        teams={teams}
        selected={selected}
        reports={reports}
        data={data}
        time={time}
        final={final}
        mode={(v) => {
          setFinal(v);
          if (tab !== "Ratings") setTab(v ? "Final" : "Playback");
        }}
        choose={choose}
      />
      <Accordion defaultValue="calls" className="calls">
        <Accordion.Item value="calls">
          <Accordion.Control icon={<IconMicrophone size={18} />}>
            Broadcast commentary · {notes.length}
          </Accordion.Control>
          <Accordion.Panel>
            <div className="line">
              <small>Choose a call to replay the preceding five seconds.</small>
              <button onClick={() => setFocus(!focus)}>
                {focus ? "All teams" : "Only " + selected}
              </button>
            </div>
            <div className="notes">
              {shown.map((n, i) => (
                <button
                  key={i}
                  aria-pressed={time >= n.t_video - 1 && time < n.t_video + 6}
                  onClick={() => {
                    choose(n.team);
                    seek(n.t_video - 5);
                  }}
                >
                  <b>{stamp(n.t_video)}</b>
                  <strong
                    className={m.red_teams.includes(n.team) ? "red" : "blue"}
                  >
                    {n.team}
                  </strong>
                  <span>
                    {n.quote}
                    {n.cameras && (
                      <small>
                        {n.cameras.verdict === "agree"
                          ? "Cameras agree: " + n.cameras.why
                          : n.cameras.verdict === "against"
                            ? "Cameras: " + n.cameras.why
                            : "Cameras cannot tell"}
                      </small>
                    )}
                  </span>
                </button>
              ))}
              {!shown.length && <small>No matched calls.</small>}
            </div>
          </Accordion.Panel>
        </Accordion.Item>
      </Accordion>
    </>
  );
}
function Grades({
  report,
  team,
  phase,
}: {
  report: Report;
  team: string;
  phase?: string;
}) {
  const stages = report.ratings.slice(0, 3);
  let edits: Record<string, number | null> = {};
  try {
    edits =
      JSON.parse(
        localStorage.getItem(
          "parallax.ratings.v1." + report.replay + "." + team,
        ) || "{}",
      ) || {};
  } catch {}
  return (
    <>
      <table>
        <thead>
          <tr>
            <th>Out of 5</th>
            <th>Auto</th>
            <th>Teleop</th>
            <th>Endgame</th>
          </tr>
        </thead>
        <tbody>
          {stages.some((s) => s.evidence) && (
            <tr>
              <td>Speed observed</td>
              {stages.map((s) => (
                <td key={s.key}>
                  {s.evidence ? Math.round(s.evidence.observed_s) + " s" : "—"}
                </td>
              ))}
            </tr>
          )}
          {(["performance", "drive", "stability", "defense"] as const).map(
            (k) => (
              <tr key={k}>
                <td>{k === "drive" ? "Drive team" : k}</td>
                {stages.map((s) => {
                  const id = s.key + "." + k;
                  return (
                    <td
                      key={id}
                      data-current={s.key === phase}
                      title={s[k].reason}
                    >
                      {Object.hasOwn(edits, id)
                        ? (edits[id] ?? "—") + "*"
                        : (s[k].value ?? "—")}
                      {!Object.hasOwn(edits, id) &&
                      s[k].confidence === "Needs review"
                        ? "?"
                        : ""}
                    </td>
                  );
                })}
              </tr>
            ),
          )}
        </tbody>
      </table>
      <small>Full phase estimates · ? review · * edited · — unrated</small>
    </>
  );
}
