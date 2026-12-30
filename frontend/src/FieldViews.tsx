import { useState, useRef, useEffect } from "react";
import { useQuery, useQueries } from "@tanstack/react-query";
import { Alert, Loader, Select, SegmentedControl } from "@mantine/core";
import { api, type Competition } from "./model";
import type { EventInfo } from "./trends";
import { visitPositions, zones, type PathTrack as Track } from "./scoutStats";
export type Field = {
  alliance_zone_fraction?: number;
  url: string;
  field_top_left_px: number[];
  field_bottom_right_px: number[];
};
const colors = [
  "#62fff0",
  "#ffd36c",
  "#ff86ce",
  "#a9c4ff",
  "#afff8d",
  "#ff8862",
];
const modes = ["All phases", "Auto", "Teleop", "Endgame"];
function render(
  canvas: HTMLCanvasElement,
  tracks: Track[],
  phase: string,
  heat: boolean,
  field: Field | undefined,
  image?: HTMLImageElement,
) {
  const w = canvas.width,
    h = canvas.height,
    c = canvas.getContext("2d")!;
  c.fillStyle = "#142237";
  c.fillRect(0, 0, w, h);
  if (image && field) {
    const [x, y] = field.field_top_left_px,
      [right, bottom] = field.field_bottom_right_px;
    c.save();
    c.filter = "saturate(0.6) brightness(0.64)";
    c.drawImage(image, x, y, right - x, bottom - y, 0, 0, w, h);
    c.restore();
  }
  const cols = 64,
    rows = 32,
    bins = new Float32Array(cols * rows);
  tracks.forEach((track, index) => {
    c.strokeStyle = colors[index % colors.length];
    c.lineWidth = 4;
    c.lineJoin = "round";
    c.lineCap = "round";
    let start = true;
    c.beginPath();
    visitPositions(track, phase, (x, y, dt, newSegment) => {
      const u = w * x,
        v = h * (1 - y);
      if (heat) {
        const cx = x * (cols - 1),
          cy = (1 - y) * (rows - 1);
        for (
          let r = Math.max(0, Math.floor(cy) - 3);
          r <= Math.min(rows - 1, Math.ceil(cy) + 3);
          r++
        )
          for (
            let k = Math.max(0, Math.floor(cx) - 3);
            k <= Math.min(cols - 1, Math.ceil(cx) + 3);
            k++
          )
            bins[r * cols + k] +=
              Math.max(0, dt) * Math.exp(-((r - cy) ** 2 + (k - cx) ** 2) / 3);
      } else {
        if (start) {
          c.fillStyle = "#fff";
          c.fillRect(u - 6, v - 6, 12, 12);
          start = false;
        }
        if (newSegment) c.moveTo(u, v);
        else c.lineTo(u, v);
      }
    });
    if (!heat) c.stroke();
  });
  if (heat) {
    const max = Math.max(...bins);
    if (!max) return;
    const layer = document.createElement("canvas");
    layer.width = cols;
    layer.height = rows;
    const context = layer.getContext("2d")!;
    const ramp = [
      [39, 99, 233],
      [58, 189, 249],
      [255, 222, 126],
      [251, 111, 44],
    ];
    bins.forEach((n, i) => {
      if (n <= 0) return;
      const t = Math.sqrt(n / max);
      const a = Math.min(2, Math.floor(t * 3));
      const rgb = ramp[a].map((v, i) =>
        Math.round(v + (ramp[a + 1][i] - v) * (t * 3 - a)),
      );
      context.fillStyle =
        "rgba(" + rgb.join(",") + "," + Math.min(0.95, t * 1.6) + ")";
      context.fillRect(i % cols, Math.floor(i / cols), 1, 1);
    });
    c.drawImage(layer, 0, 0, w, h);
  }
}
export function ZoneTime({
  tracks,
  phase,
  boundary,
}: {
  tracks: Track[];
  phase: string;
  boundary: number;
}) {
  const seconds = zones(tracks, phase, boundary);
  const total = seconds.reduce((a, b) => a + b, 0);
  if (!total) return <p>No tracked time for this phase.</p>;
  return (
    <div className="zone-time">
      <div className="line">
        <b>Time in each zone</b>
        <small>
          {Math.round(total).toLocaleString()} s tracked · {phase}
        </small>
      </div>
      <div className="zone-band" aria-hidden="true">
        {seconds.map((s, i) => (
          <i key={i} style={{ width: (100 * s) / total + "%" }} />
        ))}
      </div>
      <div className="zone-labels">
        {["Home", "Middle", "Opponent"].map((label, i) => (
          <div key={label}>
            <b>
              <i />
              {label}
            </b>{" "}
            <span>{((seconds[i] / total) * 100).toFixed(1)}%</span>
            <small>
              {seconds[i].toLocaleString("en-US", { maximumFractionDigits: 1 })}{" "}
              s
            </small>
          </div>
        ))}
      </div>
      <small>
        Share of tracked time only. The middle includes both barriers.
      </small>
    </div>
  );
}

export function MapCanvas({
  field,
  tracks,
  phase,
  heat,
  compact = false,
}: {
  field?: Field;
  tracks: Track[];
  phase: string;
  heat: boolean;
  compact?: boolean;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current!;
    render(canvas, tracks, phase, heat, field);
    if (!field) return;
    const img = new Image();
    img.onload = () => render(canvas, tracks, phase, heat, field, img);
    img.src = field.url;
    return () => {
      img.onload = null;
    };
  }, [field, tracks, phase, heat]);
  const label = heat ? "Time on field" : "Robot paths";
  return (
    <div>
      {!compact && <h3>{label}</h3>}
      <canvas
        width={compact ? 660 : 1100}
        height={compact ? 322 : 537}
        ref={ref}
        aria-label={label + " · " + phase}
      />
      {!compact && (
        <small>
          {heat
            ? "Blue marks less tracked time. Yellow and orange mark more."
            : "White squares mark first sightings. Gaps stay disconnected."}
        </small>
      )}
    </div>
  );
}
const panels = [
  ["autoPanel", "Autonomous paths", "auto_paths"],
  ["heatPanel", "Shift heatmaps", "shift_heatmap"],
  ["spPanel", "Shooting & passing", "shooting_passing"],
  ["dtPanel", "Defense", "defense_types"],
  ["fuelRoot", "Fuel harvesting & playback", "fuel_harvest"],
  ["rankPanel", "Rankings, archetypes & announcer", ""],
  ["ratingsPanel", "Ratings & video", ""],
  ["all", "All classic sections", ""],
];
export function FieldViews({
  team,
  events,
  matchLink,
}: {
  team: string;
  events: EventInfo[];
  matchLink: (key: string) => string;
}) {
  const [phase, setPhase] = useState(modes[0]),
    [match, setMatch] = useState("all"),
    [panel, setPanel] = useState("autoPanel");
  const paths = useQueries({
    queries: events.map((e) => ({
      queryKey: ["tracks", e.event_key, team],
      queryFn: () =>
        api<{ tracks: Track[] }>(
          "/api/scouting/" + e.event_key + "/paths/" + team,
        ),
    })),
  });
  const fixtures = useQueries({
    queries: events.map((e) => ({
      queryKey: ["saved", e.event_key],
      queryFn: () => api<Competition>("/api/event/saved/" + e.event_key),
    })),
  });
  const year = events[0]?.year;
  const field = useQuery({
    queryKey: ["field", year],
    queryFn: () => api<Field>("/api/scouting/field-image/" + year + "/meta"),
    enabled: !!year,
  });
  const all = paths.flatMap((q) => q.data?.tracks || []);
  const included = events.filter((_, i) => paths[i].data?.tracks.length);
  const actual = all.some((t) => t.match === match) ? match : "all";
  const tracks = all.filter(
    (t) => t.points.length && (actual === "all" || t.match === actual),
  );
  const choices = panels.filter(
    ([, , metric]) =>
      !metric || included.some((e) => e.metrics.some((m) => m.key === metric)),
  );
  const current = choices.find(([k]) => k === panel) || choices[0];
  if (paths.some((q) => q.isPending)) return <Loader />;
  return (
    <>
      <section className="board maps" id="team-maps">
        <div className="line">
          <div>
            <h2>Robot movement · {team}</h2>
            <small>
              {tracks.length} tracked{" "}
              {tracks.length === 1 ? "match" : "matches"} ·{" "}
              {tracks.reduce((s, t) => s + t.points.length, 0).toLocaleString()}{" "}
              positions · Own wall on left
            </small>
          </div>
          <Select
            aria-label="Map match"
            size="xs"
            allowDeselect={false}
            value={actual}
            data={[
              { value: "all", label: "All tracked matches" },
              ...all
                .filter((t) => t.points.length)
                .map((t) => ({ value: t.match, label: t.match })),
            ]}
            onChange={(v) => setMatch(v || "all")}
          />
        </div>
        {paths.some((q) => q.isError) && (
          <Alert>Some tracks could not be loaded.</Alert>
        )}
        {tracks.length ? (
          <>
            <SegmentedControl
              mt="md"
              size="xs"
              value={phase}
              data={modes}
              onChange={setPhase}
            />
            <div className="fields">
              <MapCanvas
                field={field.data}
                tracks={tracks}
                phase={phase}
                heat={false}
              />
              <MapCanvas
                field={field.data}
                tracks={tracks}
                phase={phase}
                heat
              />
            </div>
            {field.data?.alliance_zone_fraction && (
              <ZoneTime
                tracks={tracks}
                phase={phase}
                boundary={field.data.alliance_zone_fraction}
              />
            )}
          </>
        ) : (
          <p>No tracked positions for this team.</p>
        )}
        {events.map((e, i) => {
          const lineup =
            fixtures[i].data?.matches.filter(
              (m) => m.red_teams.includes(team) || m.blue_teams.includes(team),
            ) || [];
          const tracked = paths[i].data?.tracks || [];
          if (!lineup.length && !tracked.length) return null;
          const keys = Array.from(
            new Set([
              ...lineup.map((m) => m.key),
              ...tracked.map((t) => t.match),
            ]),
          );
          return (
            <div key={e.event_key}>
              <h3>
                {e.event_name} · {tracked.length} of {keys.length} processed
              </h3>
              <div className="fixtures">
                {keys.map((k) => {
                  const t = tracked.find((t) => t.match === k),
                    m = lineup.find((m) => m.key === k);
                  const n = tracks.findIndex((t) => t.match === k);
                  return (
                    <a href={matchLink(k)} key={k}>
                      <b>
                        {n >= 0 && (
                          <i
                            style={{ background: colors[n % colors.length] }}
                          />
                        )}
                        {m?.label || k.split("_").pop()?.toUpperCase()} ↗
                      </b>
                      <small>
                        {t
                          ? t.points.length
                            ? (t.seen.auto + t.seen.teleop).toFixed(1) +
                              " s tracked"
                            : "No track"
                          : "Unprocessed"}
                      </small>
                    </a>
                  );
                })}
              </div>
            </div>
          );
        })}
      </section>
      {included.length > 0 && (
        <section className="board visuals">
          <div className="line">
            <h2>Scouting details</h2>
            <Select
              aria-label="Visual section"
              allowDeselect={false}
              data={choices.map(([value, label]) => ({ value, label }))}
              value={current[0]}
              onChange={(v) => v && setPanel(v)}
            />
          </div>
          {included.map((e) => (
            <div key={e.event_key}>
              <h3>
                {e.event_name} · {e.start_date || e.year}
              </h3>
              {current[2] && !e.metrics.some((m) => m.key === current[2]) ? (
                <p>Unavailable for this event.</p>
              ) : (
                <iframe
                  key={team + current[0] + actual}
                  loading="lazy"
                  title={current[1] + " · " + e.event_name}
                  src={
                    "/scouting/classic?" +
                    new URLSearchParams({
                      event: e.event_key,
                      team,
                      panel: current[0],
                      match: actual,
                    })
                  }
                />
              )}
            </div>
          ))}
        </section>
      )}
    </>
  );
}
