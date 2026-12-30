import { movementSummary } from "./trends";
import {
  Accordion,
  Select,
  SegmentedControl,
  Loader,
  Alert,
} from "@mantine/core";
import {
  IconBallBasketball,
  IconChartDots,
  IconChevronDown,
} from "@tabler/icons-react";
import { useQuery } from "@tanstack/react-query";
import { useState, memo } from "react";
import {
  api,
  stamp,
  lastUpdate,
  phaseAt,
  type Report,
  type Competition,
  type Match,
} from "./model";

type Props = {
  teams: string[];
  event: Competition;
  match: Match;
  selected: string;
  choose: (team: string) => void;
  data: Report;
  reports: (Report | undefined | null)[];
  time: number;
  final: boolean;
  mode: (v: boolean) => void;
};
const labels = {
  performance: "Performance",
  drive: "Drive team",
  stability: "Stability",
  defense: "Defense",
};
function Evidence({
  team,
  report,
  phase,
}: {
  team: string;
  report: Report;
  phase?: string;
}) {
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
    <div className="evidence">
      <b>Team {team} · Full-phase ratings</b>
      <p>
        Grades summarize each complete phase. The highlight follows playback.
        Scores use estimated fuel contributions. Late points without a phase
        count toward the total only. Ratings run from 1 to 5. A question mark
        means limited evidence. An asterisk marks a scout edit.
      </p>
      <div className="phased">
        {report.ratings.slice(0, 3).map((s) => (
          <div key={s.key} data-current={s.key === phase}>
            <strong>
              {s.label} {s.key === phase && <em>Now</em>}
            </strong>
            {(Object.keys(labels) as (keyof typeof labels)[]).map((k) => {
              const id = s.key + "." + k,
                g = s[k],
                edited = Object.hasOwn(edits, id);
              return (
                <div key={id}>
                  <b>
                    {labels[k]} ·{" "}
                    {edited ? (edits[id] ?? "—") + "*" : (g.value ?? "—")}
                    {!edited && g.confidence === "Needs review" ? "?" : ""}
                  </b>
                  <small>{g.reason}</small>
                </div>
              );
            })}
          </div>
        ))}
      </div>
    </div>
  );
}
export function Scouting({
  teams,
  event,
  match,
  selected,
  choose,
  data,
  reports,
  time,
  final,
  mode,
}: Props) {
  const [expanded, setExpanded] = useState<string>();
  const update = lastUpdate(data.points, time);
  const report = reports[teams.indexOf(selected)];
  return (
    <Accordion
      multiple
      defaultValue={["scoring", "details"]}
      className="calls breakdown"
    >
      <Accordion.Item value="scoring">
        <Accordion.Control icon={<IconBallBasketball size={19} />}>
          Robot scoring
        </Accordion.Control>
        <Accordion.Panel>
          <div className="line">
            <small>
              {final ? "Full match" : "Through " + stamp(time)} · Estimated fuel
              points by phase
            </small>
            <SegmentedControl
              aria-label="Scoring time"
              size="xs"
              data={["Playback", "Final"]}
              value={final ? "Final" : "Playback"}
              onChange={(v) => mode(v === "Final")}
            />
          </div>
          {!final && <Update data={data} time={time} />}
          <div className="wide">
            <table>
              <thead>
                <tr>
                  {[
                    "Team",
                    "Auto",
                    "Teleop",
                    "Endgame",
                    "Unassigned",
                    "Total pts",
                    "Shot volleys",
                    "Pass volleys",
                    "Shot spans",
                    "Pass spans",
                  ].map((s) => (
                    <th key={s}>{s}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {teams.map((t) => {
                  const stats = {
                    auto: 0,
                    teleop: 0,
                    endgame: 0,
                    other: 0,
                    total: 0,
                  };
                  for (const p of data.points) {
                    if (!final && p.t > time) continue;
                    const v = Number(p.splits[t] || 0);
                    stats.total += v;
                    if (p.phase === "auto" || p.phase === "endgame")
                      stats[p.phase] += v;
                    else if (
                      [
                        "transition",
                        "teleop",
                        "shift1",
                        "shift2",
                        "shift3",
                        "shift4",
                      ].includes(p.phase)
                    )
                      stats.teleop += v;
                    else stats.other += v;
                  }
                  const acts = data.actions.filter(
                    (a) =>
                      String(a.robot) === t && (final || a.t_start <= time),
                  );
                  const shots = acts.filter((a) => a.action === "shooting"),
                    passes = acts.filter((a) => a.action === "passing");
                  function duration(items: typeof acts) {
                    return (
                      items
                        .reduce(
                          (s, a) =>
                            s +
                            Math.max(
                              0,
                              (final ? a.t_end : Math.min(time, a.t_end)) -
                                a.t_start,
                            ),
                          0,
                        )
                        .toFixed(1) + " s"
                    );
                  }
                  const isOpen = expanded === t && selected === t;
                  function inspect() {
                    choose(t);
                    setExpanded(isOpen ? undefined : t);
                  }
                  return (
                    <tr
                      key={t}
                      data-active={isOpen}
                      data-recent={
                        !final && time - update.at < 3 && !!update.deltas[t]
                      }
                      onClick={inspect}
                    >
                      <td>
                        <button
                          aria-expanded={isOpen}
                          className={
                            match.red_teams.includes(t) ? "red" : "blue"
                          }
                        >
                          <IconChevronDown size={12} /> {t}
                        </button>
                      </td>
                      {Object.values(stats).map((n, i) => (
                        <td key={i}>{n ? n.toFixed(1) : "—"}</td>
                      ))}
                      {[
                        shots.length,
                        passes.length,
                        duration(shots),
                        duration(passes),
                      ].map((v, i) => (
                        <td key={i}>
                          {(i % 2 === 0 ? shots : passes).length ? v : "—"}
                        </td>
                      ))}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <small>
            A dash means no positive attribution recorded. Choose a robot for
            rating evidence. Teleop excludes endgame here. Volleys are groups of
            launches. Spans measure time from first to last detection in each
            volley. Detailed scouting uses the full activity estimates.
          </small>
          {expanded === selected &&
            (report ? (
              <Evidence
                report={report}
                team={selected}
                phase={phaseAt(data.phases, time)}
              />
            ) : (
              <p>Rating evidence unavailable.</p>
            ))}
        </Accordion.Panel>
      </Accordion.Item>
      <Accordion.Item value="details">
        <Accordion.Control icon={<IconChartDots size={19} />}>
          Detailed scouting
        </Accordion.Control>
        <Accordion.Panel>
          <Details
            team={selected}
            teams={teams}
            event={event}
            match={match.key}
            choose={choose}
            report={data}
          />
        </Accordion.Panel>
      </Accordion.Item>
    </Accordion>
  );
}
const metrics = {
  shooting_passing: "Shooting & passing",
  movement: "Movement",
  cycles: "Cycles",
  defense_types: "Defense",
  defense: "Opponent territory",
  archetype: "Archetypes",
  floor_fuel: "Floor fuel",
  fuel_harvest: "Fuel harvesting",
};
const views = {
  rankPanel: "All event rankings & announcer",
  spPanel: "Shooting & passing charts",
  dtPanel: "Defense maps & crossings",
  autoPanel: "Autonomous paths",
  heatPanel: "Shift heatmaps",
  fuelRoot: "Fuel maps & playback",
  ratingsPanel: "Ratings & corrections",
};
type Row = Record<string, unknown>;
function nested(v: unknown): Row {
  return v && typeof v === "object" ? (v as Row) : {};
}
function format(v: unknown, unit = "") {
  if (typeof v === "string") return v.replaceAll("_", " ");
  if (typeof v !== "number" || !Number.isFinite(v)) return "—";
  return (unit === "%" ? Math.round(v * 100) : Number(v.toFixed(2))) + unit;
}
function cards(key: string, r: Row, t: Row, report: Report) {
  const minutes =
    report.phases
      .filter((p) => ["auto", "teleop"].includes(p.phase))
      .reduce((s, p) => s + p.duration_s, 0) / 60;
  const rate = (v: unknown) =>
    typeof v === "number" && minutes ? v / minutes : null;
  const add = (labels: Record<string, string>, row: Row) =>
    Object.entries(labels).map(([field, name]) => [
      name,
      format(
        row[field],
        field.endsWith("_frac") ||
          field === "coverage" ||
          field === "alliance_share"
          ? "%"
          : "",
      ),
    ]);
  switch (key) {
    case "shooting_passing":
      return [
        ...add(
          {
            total_points: "Points",
            auto_points: "Auto",
            teleop_points: "Teleop incl. endgame",
            peak_fire_rate_bps: "Peak fire · balls/s",
            shooting_s: "Shooting · s",
            passing_s: "Passing · s",
            shots_counted: "Shots",
            passes_counted: "Passes",
            shoot_dist_mean_m: "Mean range · m",
            alliance_share: "Alliance share",
            fire_rate_bps: "Fire rate · balls/s",
            clean_shots_counted: "Clean shots",
          },
          r,
        ),
        ["Shots / min", format(rate(r.shots_counted))],
        ["Passes / min", format(rate(r.passes_counted))],
      ];
    case "movement":
      return [
        ...add(
          {
            ...(r.evidence
              ? { observed_frac: "Speed observed" }
              : { coverage: "Coverage" }),
            moving_frac: "Moving",
            moving_s: "Moving · s",
            stationary_s: "Stationary · s",
            avg_speed_mps: "Avg speed · m/s",
          },
          r,
        ),
        ...add(
          { moving_frac: "Teleop moving", avg_speed_mps: "Teleop avg · m/s" },
          nested(r.teleop),
        ),
      ];
    case "cycles":
      return add(
        {
          cycles_teleop: "Teleop cycles",
          cycles_auto: "Auto cycles",
          cycles_per_min: "Cycles / min",
          resets: "Resets",
          teleop_tracked_s: "Tracked teleop · s",
          coverage: "Coverage",
        },
        r,
      );
    case "defense_types":
      return add(
        {
          def_s: "Playing defense · s",
          defended_s: "Under pressure · s",
          crossing_s: "Crossing · s",
          zone_s: "Zone · s",
          neutral_s: "Neutral · s",
          hold_s: "Holding · s",
          held_s: "Held · s",
          coverage: "Coverage",
        },
        r,
      );
    case "defense":
      return add(
        {
          opp_side_s: "Opponent side · s",
          opp_side_frac: "Opponent share",
          teleop_tracked_s: "Tracked teleop · s",
          coverage: "Coverage",
        },
        r,
      );
    case "archetype":
      return [
        ["Height", format(nested(t.height).class)],
        ["Shooter", format(nested(t.shooter).type)],
        ["Confidence", format(nested(t.shooter).confidence)],
        ...add(
          {
            trench_crossings: "Trench crossings",
            bump_crossings: "Bump crossings",
          },
          nested(nested(t.height).trench),
        ),
      ];
    case "floor_fuel":
      return add(
        {
          inactive_feed_s: "Inactive feed · s",
          feeding_inflow_m2: "Inflow · m²",
          shooting_s: "Shooting · s",
          passing_s: "Passing · s",
          shots_counted_60hz: "Shots",
          passes_counted_60hz: "Passes",
        },
        r,
      );
    default:
      return add(
        {
          intake_balls: "Intake",
          auto_balls: "Auto",
          teleop_balls: "Teleop",
          own_balls: "Own zone",
          neutral_balls: "Neutral zone",
          steal_balls: "Stolen",
          n_pickups: "Pickups",
          path_m: "Path · m",
          balls_per_min: "Balls / min",
          balls_per_10m: "Balls / 10 m",
        },
        r,
      );
  }
}
const Details = memo(function Details({
  team,
  teams,
  event,
  match,
  choose,
  report,
}: {
  team: string;
  teams: string[];
  event: Competition;
  match: string;
  choose: (t: string) => void;
  report: Report;
}) {
  const [key, setKey] = useState("shooting_passing");
  const chart = Object.hasOwn(views, key);
  const result = useQuery({
    queryKey: ["detail", event.event_key, key, team, report.replay],
    enabled: !chart,
    queryFn: () =>
      api<{ teams: Record<string, Row> }>(
        "/api/scouting/" + event.event_key + "/metric/" + key + "?team=" + team,
      ),
  });
  const t = result.data?.teams[team];
  const r = Array.isArray(t?.matches)
    ? t.matches.find((x: Row) => x.match_key === match)
    : null;
  const values =
    t && (r || key === "archetype") ? cards(key, r || {}, t, report) : [];
  return (
    <>
      <div className="selectors">
        <Select
          aria-label="Scouting robot"
          data={teams.map((t) => ({
            value: t,
            label: t + " · " + (event.teams[t]?.name || "Team " + t),
          }))}
          value={team}
          allowDeselect={false}
          onChange={(v) => v && choose(v)}
        />
        <Select
          aria-label="Scouting section"
          data={Object.entries({ ...metrics, ...views }).map(
            ([value, label]) => ({ value, label }),
          )}
          value={key}
          allowDeselect={false}
          onChange={(v) => v && setKey(v)}
        />
      </div>
      {chart ? (
        <>
          <small>
            Event scouting · {event.event_name} · Team {team}
          </small>
          <iframe
            onLoad={(e) => {
              const win = e.currentTarget.contentWindow;
              win?.addEventListener("keydown", (e) => {
                if (
                  e.metaKey &&
                  e.key.toLowerCase() === "b" &&
                  !e.repeat &&
                  !e.ctrlKey &&
                  !e.altKey &&
                  !e.shiftKey &&
                  matchMedia("(min-width:761px)").matches
                ) {
                  const el = e.target as HTMLElement;
                  if (
                    el?.isContentEditable ||
                    el?.closest?.("input,textarea,select,[role=textbox]")
                  )
                    return;
                  e.preventDefault();
                  window.dispatchEvent(new Event("toggle-matches"));
                }
              });
            }}
            key={team + key}
            title={views[key as keyof typeof views]}
            src={
              "/scouting?" +
              new URLSearchParams({
                event: event.event_key,
                team,
                panel: key,
                match,
              })
            }
          />
        </>
      ) : result.isPending ? (
        <Loader size="sm" />
      ) : result.error ? (
        <Alert>Section unavailable for this event.</Alert>
      ) : !values.length ? (
        <small>No observations for this match.</small>
      ) : (
        <>
          <small>
            {key === "archetype"
              ? "Event classification"
              : "Full match · " + match}
            {t?.low_data ? " · Limited data" : ""}
          </small>
          <div className="figures">
            {values.map(([label, value]) => (
              <div key={label}>
                <small>{label}</small>
                <strong>{value}</strong>
              </div>
            ))}
          </div>
          {key === "movement" && r?.evidence && (
            <small>{movementSummary(r.evidence, r.counted)}</small>
          )}
          {key === "shooting_passing" && (
            <>
              <small>
                Rates use counted balls per minute of game time. Full-match
                estimates can differ from the running total due to rounding and
                score reconciliation.
              </small>
              <h3>Event averages · {String(t?.n_counted)} matches counted</h3>
              <div className="figures">
                {Object.entries({
                  role_profile: "Role",
                  total_points_per_match: "Points / match",
                  auto_points_per_match: "Auto / match",
                  teleop_points_per_match: "Teleop / match",
                  shots_counted_per_match: "Shots / match",
                  peak_fire_rate_bps: "Repeat peak · balls/s",
                  shooting_s_per_match: "Shooting s / match",
                  passing_s_per_match: "Passing s / match",
                  estimated_balls_fed_per_match: "Est. fed / match",
                }).map(([f, l]) => (
                  <div key={f}>
                    <small>{l}</small>
                    <strong>{format(t?.[f])}</strong>
                  </div>
                ))}
              </div>
            </>
          )}
        </>
      )}
    </>
  );
});

export function Update({ data, time }: { data: Report; time: number }) {
  const { at, deltas } = lastUpdate(data.points, time);
  return (
    <div className="last-points">
      {Number.isFinite(at) ? (
        <>
          Last points at {stamp(at)} ·{" "}
          {Object.entries(deltas)
            .map(([t, v]) => t + " +" + v.toFixed(1))
            .join(" · ")}
        </>
      ) : (
        "Waiting for first recorded points"
      )}
    </div>
  );
}
