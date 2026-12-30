import { useState } from "react";
import { useQueries, useQuery } from "@tanstack/react-query";
import {
  Alert,
  Loader,
  SegmentedControl,
  Select,
  Tooltip,
} from "@mantine/core";
import { IconArrowUpRight } from "@tabler/icons-react";
import { api, type Report } from "./model";
import { MapCanvas, ZoneTime, type Field } from "./FieldViews";
import { MatchBars } from "./ScoutCharts";
import { groups, type EventInfo, type MetricRow, type Measure } from "./trends";
import {
  benchmark,
  defenseFrequency,
  formatStat,
  matchValue,
  playoff,
  samples,
  zones,
  type PathTrack,
} from "./scoutStats";
import "./teamProfile.css";

const measures = [
  ["total_points_per_match", "Hub points"],
  ["auto_points_per_match", "Auto points"],
  ["teleop_points_per_match", "Teleop points"],
  ["shots_counted_per_match", "Shots counted"],
  ["passes_counted_per_match", "Passes counted"],
  ["intake_balls_per_match", "Fuel collected"],
  ["cycles_teleop_per_match", "Teleop cycles"],
  ["def_s_per_match", "Defense · s"],
  ["defended_s_per_match", "Under pressure · s"],
  ["path_m_per_match", "Distance · m"],
  ["max_sustained_mps", "Sustained · m/s"],
  ["stationary_s_per_match", "Stationary · s"],
].map(([key, label]) => {
  const g = groups.find((g) => g.fields.some((f) => f.key === key))!;
  return {
    metric: g.key,
    field: { ...g.fields.find((f) => f.key === key)!, label },
  };
});
const metrics = [...new Set(measures.map((m) => m.metric))];
type Envelope = {
  teams: Record<string, MetricRow>;
  params?: { defending_match_s?: number };
};
type Link = (key: string) => string;
const short = (key: string) => key.split("_").at(-1)!.toUpperCase();
const show = (n: number) =>
  n.toLocaleString("en-US", { maximumFractionDigits: 1 });
function jump(id: string) {
  const el = document.getElementById(id);
  if (el instanceof HTMLDetailsElement) el.open = true;
  el?.scrollIntoView({ block: "start" });
}

function Distribution({ stats }: { stats: ReturnType<typeof benchmark> }) {
  const { peers, n } = stats;
  const max = Math.max(...peers, n ?? 0, 0.01);
  return (
    <span className="distribution" aria-hidden="true">
      {peers.map((v, i) => (
        <i key={i} style={{ left: (100 * v) / max + "%" }} />
      ))}
      {n !== null && <b style={{ left: (100 * n) / max + "%" }} />}
    </span>
  );
}

function DefenseRow({
  team,
  field,
  env,
  matchLink,
}: {
  team: string;
  field: Measure;
  env: Envelope;
  matchLink: Link;
}) {
  const threshold = env.params?.defending_match_s ?? 10;
  const { items, count, hits } = defenseFrequency(
    env.teams[team],
    field,
    threshold,
  );
  const population = Object.values(env.teams).map((row) =>
    defenseFrequency(row, field, threshold),
  );
  const total = population.reduce((s, r) => s + r.count, 0);
  return (
    <div className="def-row">
      <div>
        <b>
          {field.key === "def_s_per_match"
            ? "Played defense"
            : "Under pressure"}
        </b>
        <small>
          {count ? hits + " of " + count + " matches" : "No measured matches"}
          {total > 0 &&
            " · Event " +
              Math.round(
                (100 * population.reduce((s, r) => s + r.hits, 0)) / total,
              ) +
              "%"}
        </small>
      </div>
      <div className="match-tiles">
        {items.map(({ key, seconds }) => {
          const caption =
            short(key) +
            " · " +
            field.label.split(" ·")[0] +
            " · " +
            (seconds === null ? "Unmeasured" : show(seconds) + " s") +
            " · Open replay";
          return (
            <Tooltip
              label={caption}
              key={key}
              events={{ hover: true, focus: true, touch: false }}
            >
              <a
                aria-label={caption}
                href={matchLink(key)}
                data-playoff={playoff(key)}
                data-level={
                  seconds === null
                    ? "missing"
                    : seconds >= threshold
                      ? "high"
                      : "low"
                }
              >
                {seconds === null ? "—" : show(seconds)}
              </a>
            </Tooltip>
          );
        })}
      </div>
    </div>
  );
}

type Props = {
  team: string;
  events: EventInfo[];
  season: boolean;
  setSeason: (s: boolean) => void;
  reports: Report[];
  matchLink: Link;
  measure?: string;
  choose: (key: string) => void;
};
export function TeamProfile({
  team,
  events,
  season,
  setSeason,
  reports,
  matchLink,
  measure,
  choose,
}: Props) {
  const [phase, setPhase] = useState("Teleop");
  const requests = events.flatMap((e) =>
    metrics
      .filter((key) => e.metrics.some((m) => m.key === key))
      .map((key) => ({ e, key })),
  );
  const queries = useQueries({
    queries: requests.map(({ e, key }) => ({
      queryKey: ["comparison", e.event_key, key],
      queryFn: () =>
        api<Envelope>("/api/scouting/" + e.event_key + "/metric/" + key),
      retry: false,
    })),
  });
  const paths = useQueries({
    queries: events.map((e) => ({
      queryKey: ["tracks", e.event_key, team],
      queryFn: () =>
        api<{ tracks: PathTrack[] }>(
          "/api/scouting/" + e.event_key + "/paths/" + team,
        ),
    })),
  });
  const year = events[0]?.year;
  const field = useQuery({
    queryKey: ["field", year],
    enabled: !!year,
    queryFn: () => api<Field>("/api/scouting/field-image/" + year + "/meta"),
  });
  const all = paths.flatMap((q) => q.data?.tracks ?? []);
  const tracks = all.filter((t) => t.points.length);
  const matches = [
    ...new Set([...all.map((t) => t.match), ...reports.map((r) => r.match)]),
  ];
  const envs = requests.map(({ e, key }, i) => ({
    event: e,
    key,
    data: queries[i].data,
    pending: queries[i].isPending,
  }));
  const rows = measures.flatMap(({ metric, field }) => {
    const envelopes = envs.filter((r) => r.key === metric);
    if (!envelopes.length) return [];
    const history = envelopes.flatMap(({ event, data }) =>
      data?.teams[team] ? [{ event, row: data.teams[team] }] : [],
    );
    const stats = benchmark(
      envelopes.flatMap((r) => (r.data ? [r.data.teams] : [])),
      team,
      field,
    );
    return [
      { field, history, stats, loading: envelopes.some((e) => e.pending) },
    ];
  });
  const selected = rows.find((r) => r.field.key === measure) ?? rows[0];
  const points = rows.find((r) => r.field.key === "total_points_per_match");
  const auto = rows.find((r) => r.field.key === "auto_points_per_match");
  const scores =
    points?.history.flatMap(({ row }) => samples(row, points.field)) ?? [];
  const best = scores.slice().sort((a, b) => b.n - a.n)[0];
  const def = envs.filter(
    (r) => r.key === "defense_types" && r.data?.teams[team],
  );
  const defended = def.map((r) =>
    defenseFrequency(
      r.data!.teams[team],
      measures.find((m) => m.field.key === "defended_s_per_match")!.field,
      r.data!.params?.defending_match_s ?? 10,
    ),
  );
  const covered = defended.reduce((s, r) => s + r.count, 0);
  const hits = defended.reduce((s, r) => s + r.hits, 0);
  const table = new Map<string, Map<string, number | null>>();
  for (const { field, history } of rows)
    for (const { row } of history)
      for (const m of row.matches ?? []) {
        if (!table.has(m.match_key)) table.set(m.match_key, new Map());
        table.get(m.match_key)!.set(field.key, matchValue(m, field));
      }
  const keys = [...new Set([...matches, ...table.keys()])];
  const boundary = field.data?.alliance_zone_fraction;
  const waiting = [...queries, ...paths].filter((q) => q.isPending).length;
  const pending = waiting > 0;
  const autos = tracks.filter((t) => t.seen.auto > 0);
  const eventsWithData = events.filter((e) =>
    keys.some((k) => k.startsWith(e.event_key + "_")),
  );
  const score = points?.stats;
  const autoPoints = auto?.stats.n;
  const tele = boundary ? zones(tracks, "Teleop", boundary) : [];
  const tracked = tele.reduce((sum, n) => sum + n, 0);
  const most = Math.max(...tele);
  return (
    <div className="team-report">
      <section className="board team-intro">
        <div className="line">
          <div className="report-title">
            <h2>Scouting report</h2>
            {pending ? (
              <small role="status">
                Loading scouting data ·{" "}
                {queries.length + paths.length - waiting} of{" "}
                {queries.length + paths.length} sources ready. Results are
                partial.
              </small>
            ) : (
              <small>
                {keys.length} {keys.length === 1 ? "match" : "matches"}
                {season &&
                  " across " +
                    eventsWithData.length +
                    (eventsWithData.length === 1 ? " event" : " events")}{" "}
                · Video estimates
              </small>
            )}
            {pending && <Loader size="xs" />}
          </div>
          <SegmentedControl
            size="xs"
            data={["Current event", "All events"]}
            value={season ? "All events" : "Current event"}
            onChange={(v) => setSeason(v === "All events")}
          />
        </div>
        {queries.some((q) => q.isError) || paths.some((q) => q.isError) ? (
          <Alert color="orange">
            Some measurements could not be loaded. Only available results are
            shown.
          </Alert>
        ) : null}
        {!points?.loading && score?.n != null && (
          <p>
            <b>{team}</b> averaged <strong>{show(score.n)} hub points</strong>{" "}
            per match
            {autoPoints != null && auto?.stats.count === score.count && (
              <>
                , including <strong>{show(autoPoints)} in auto</strong>
              </>
            )}
            {score.rank != null && (
              <>
                , ranking{" "}
                <b>
                  {score.rank} of {score.peers.length}
                </b>{" "}
                for scoring
              </>
            )}
            .{" "}
            {best && (
              <>
                Its highest estimate was{" "}
                <a href={matchLink(best.match.match_key)}>
                  {show(best.n)} in{" "}
                  {season ? best.match.match_key : short(best.match.match_key)}{" "}
                  ↗
                </a>
                .{" "}
              </>
            )}
            {!paths.some((q) => q.isPending) && tracked > 0 && (
              <>
                {team} spent <b>{show((100 * most) / tracked)}%</b> of tracked
                teleop time{" "}
                {
                  [
                    "in its own zone",
                    "in the middle",
                    "in the opponents’ zone",
                  ][tele.indexOf(most)]
                }
                .{" "}
              </>
            )}
            {!envs.some((e) => e.key === "defense_types" && e.pending) &&
              covered > 0 && (
                <>
                  Opponents applied pressure for at least{" "}
                  {def[0].data?.params?.defending_match_s ?? 10} seconds in{" "}
                  <b>
                    {hits} of {covered}
                  </b>{" "}
                  measured matches.
                </>
              )}
          </p>
        )}
        <div className="team-jumps" role="group" aria-label="Team sections">
          {[
            ["team-performance", "Match chart"],
            ["team-defense", "Defense"],
            ["team-autos", "Autos"],
            ["team-stats", "Match data"],
            ["team-maps", "Maps"],
            ["team-ratings", "Ratings"],
          ].map(([id, label]) => (
            <button
              key={id}
              onClick={() => jump(id)}
              disabled={
                id === "team-defense"
                  ? !def.length
                  : id === "team-autos"
                    ? !autos.length
                    : false
              }
            >
              {label}
            </button>
          ))}
        </div>
      </section>
      <div className="team-pair">
        <section className="board">
          <div className="line">
            <h2>Against other robots</h2>
            <small>Select a row to chart it ↓</small>
          </div>
          <div className="bench-head">
            <span>Per match</span>
            <span>Value</span>
            <span>Team distribution</span>
            <span>Rank</span>
            <span>Matches</span>
          </div>
          {rows.map(({ field: f, stats: s, loading }) => (
            <button
              key={f.key}
              className="bench-row"
              disabled={loading}
              aria-label={
                f.label +
                (loading
                  ? " · Loading"
                  : " · " +
                    formatStat(s.n) +
                    " · " +
                    s.count +
                    " matches" +
                    (s.rank
                      ? " · Rank " + s.rank + " of " + s.peers.length
                      : " · Unranked"))
              }
              aria-pressed={selected?.field.key === f.key}
              onClick={() => {
                choose(f.key);
                jump("team-performance");
              }}
            >
              <span>{f.label}</span>
              {loading ? (
                <small className="metric-loading">Calculating…</small>
              ) : (
                <>
                  <b>{formatStat(s.n)}</b>
                  <Distribution stats={s} />
                  <span>
                    {s.rank != null ? (
                      <>
                        <b>{s.rank}</b> / {s.peers.length}
                      </>
                    ) : (
                      "—"
                    )}
                  </span>
                  <span>{s.count || "—"}</span>
                </>
              )}
            </button>
          ))}
          <small>
            Each tick is a team. The blue dot marks {team}. Higher values are to
            the right. Rank 1 is the highest value among teams with at least
            three measured matches {season ? "across saved events" : "here"}. A
            dash means too few measurements for a rank.
          </small>
        </section>
        <section className="board team-field">
          <div className="line">
            <h2>Where it plays</h2>
            <SegmentedControl
              size="xs"
              data={["Teleop", "Auto", "Endgame"]}
              value={phase}
              onChange={setPhase}
            />
          </div>
          {tracks.length ? (
            <>
              <MapCanvas
                compact
                tracks={tracks}
                phase={phase}
                heat={phase !== "Auto"}
                field={field.data}
              />
              <small>
                {phase === "Auto" ? (
                  "Each line is an auto path. White squares mark first sightings."
                ) : (
                  <span className="heat-legend">
                    Less time <i /> More time
                  </span>
                )}{" "}
                Own wall on the left.{" "}
                {phase === "Teleop" && "Endgame is separate."}
              </small>
              {boundary && (
                <ZoneTime tracks={tracks} phase={phase} boundary={boundary} />
              )}
              {season &&
                boundary &&
                eventsWithData.length > 1 &&
                eventsWithData.map((e) => {
                  const totals = zones(
                    tracks.filter((t) => t.match.startsWith(e.event_key + "_")),
                    phase,
                    boundary,
                  );
                  const total = totals.reduce((a, b) => a + b, 0);
                  return (
                    total > 0 && (
                      <div className="zone-event" key={e.event_key}>
                        <small>{e.event_name}</small>
                        <div className="zone-band">
                          {totals.map((s, i) => (
                            <i
                              key={i}
                              style={{ width: (100 * s) / total + "%" }}
                              title={
                                ["Home", "Middle", "Opponent"][i] +
                                " " +
                                show((100 * s) / total) +
                                "%"
                              }
                            />
                          ))}
                        </div>
                      </div>
                    )
                  );
                })}
            </>
          ) : pending ? (
            <Loader />
          ) : (
            <p>No tracked positions.</p>
          )}
        </section>
      </div>
      {selected && (
        <section className="board" id="team-performance">
          <div className="line">
            <h2>Match performance</h2>
            <Select
              size="xs"
              aria-label="Team chart measure"
              data={rows.map(({ field: f }) => ({
                value: f.key,
                label: f.label,
              }))}
              allowDeselect={false}
              value={selected.field.key}
              onChange={(v) => v && choose(v)}
            />
          </div>
          {selected.history.length ? (
            <MatchBars
              history={selected.history}
              focus={selected.field}
              matchLink={matchLink}
            />
          ) : (
            <p>{pending ? "Loading match data…" : "No measured matches."}</p>
          )}
        </section>
      )}
      {def.length > 0 && (
        <section className="board" id="team-defense">
          <h2>Defense and pressure</h2>
          {def.map(({ event, data }) => (
            <div key={event.event_key}>
              {season && <h3>{event.event_name}</h3>}
              <small>
                Each tile shows seconds in one match. Blue means at least{" "}
                {data!.params?.defending_match_s ?? 10} seconds. Outlined tiles
                are playoffs. A dash means unmeasured.
              </small>
              {rows
                .filter((r) =>
                  ["def_s_per_match", "defended_s_per_match"].includes(
                    r.field.key,
                  ),
                )
                .map(({ field }) => (
                  <DefenseRow
                    key={field.key}
                    env={data!}
                    team={team}
                    field={field}
                    matchLink={matchLink}
                  />
                ))}
            </div>
          ))}
          <small>
            Parallax counts crossing, zone and neutral-zone defense in teleop.
            Event percentages use all measured team appearances. Select a tile
            to review the match.
          </small>
        </section>
      )}
      {autos.length > 0 && (
        <details className="board" id="team-autos">
          <summary>
            Autonomous paths · {autos.length} of {keys.length} matches
          </summary>
          <p>
            Own wall on the left. White squares mark first sightings. Gaps in
            tracking stay disconnected.
          </p>
          <div className="auto-gallery">
            {autos.map((t) => (
              <a key={t.match} href={matchLink(t.match)}>
                <MapCanvas
                  compact
                  tracks={[t]}
                  phase="Auto"
                  heat={false}
                  field={field.data}
                />
                <div className="line">
                  <b>{season ? t.match : short(t.match)} ↗</b>
                  <small>
                    {formatStat(
                      table.get(t.match)?.get("auto_points_per_match") ?? null,
                    )}{" "}
                    auto pts
                  </small>
                </div>
              </a>
            ))}
          </div>
        </details>
      )}
      <section className="board" id="team-stats">
        <h2>Match data</h2>
        <small>
          Hub points are estimates for this robot. Shot counts come from video
          detections. Official scores cover both alliances. A dash means the
          measurement was unavailable or excluded.
        </small>
        <div className="boardscroll">
          <table>
            <thead>
              <tr>
                <th>Match</th>
                <th>Alliance</th>
                <th>Official R / B</th>
                {rows.map(({ field }) => (
                  <th key={field.key}>{field.label}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {keys.map((k) => {
                const r = reports.find((r) => r.match === k);
                return (
                  <tr key={k}>
                    <td>
                      <a href={matchLink(k)}>
                        {season ? k : short(k)} <IconArrowUpRight size={12} />
                      </a>
                    </td>
                    <td className={r?.alliance}>{r?.alliance ?? "—"}</td>
                    <td>{r?.scores?.join(" / ") ?? "—"}</td>
                    {rows.map(({ field }) => (
                      <td key={field.key}>
                        {formatStat(table.get(k)?.get(field.key) ?? null)}
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <small>
          Values are averages of measured matches, except sustained speed, which
          uses the median of match peaks. Stationary time and speed use
          confirmed positions only.
        </small>
      </section>
    </div>
  );
}
