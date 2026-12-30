import { useState, useEffect, useRef, type CSSProperties } from "react";
import { MultiSelect, Select, Tooltip } from "@mantine/core";
import {
  IconSortAscending,
  IconSortDescending,
  IconArrowUpRight,
} from "@tabler/icons-react";
import {
  value,
  type MetricRow,
  type Measure,
  type Observation,
} from "./trends";
import {
  qualificationSplit,
  playoff,
  axisLimit,
  formatStat,
  matchValue,
  samples,
  summary,
} from "./scoutStats";
import "./scoutCharts.css";

type Records = Record<string, MetricRow>;
type ChartProps = {
  teams: string[];
  rows: Records;
  team: string;
  name: (id: string) => string | undefined;
  select: (id: string) => void;
};

const sortLabels = {
  event: "Event value",
  median: "Median",
  max: "Highest match",
  min: "Lowest match",
  q3: "Upper quartile",
  q1: "Lower quartile",
};
type Sort = keyof typeof sortLabels;

function label(key: string) {
  return (key.split("_").at(-1) || key).toUpperCase();
}

function pct(n: number, max: number) {
  return Math.min(100, Math.max(0, (100 * n) / max)) + "%";
}

function eventValues(rows: Records, f: Measure) {
  return Object.values(rows).flatMap((row) => {
    const n = value(row, f);
    return n === null ? [] : [n];
  });
}

const measureNotes: Record<string, string> = {
  total_points_per_match: "Estimated hub points attributed to the robot.",
  auto_points_per_match: "Estimated hub points during autonomous.",
  teleop_points_per_match: "Estimated hub points during teleop.",
  max_sustained_mps: "Event value is the median of the sustained speeds.",
  peak_fire_rate_bps:
    "Event peaks require repeated firing windows. Dots show individual match peaks.",
  observed_frac:
    "Share of match time with usable speed evidence, including matches below the ranking threshold.",
  cycles_per_min: "Teleop cycles per minute of tracked teleop time.",
  def_share: "Time defending as a share of tracked teleop.",
  shoot_dist_mean_m: "Event range uses the underlying shot observations.",
  mean_cycle_s: "Event mean uses all counted return times.",
  median_cycle_s: "Event median uses all counted return times.",
};

function PlotLegend() {
  return (
    <div className="plot-guide" id="plot-guide">
      <svg viewBox="0 0 270 72" aria-hidden="true">
        <text x="15" y="12">
          Low
        </text>
        <text x="135" y="12">
          Median
        </text>
        <text x="255" y="12">
          High
        </text>
        <path d="M15 24V38M15 31H59M205 31H255M255 24V38" />
        <rect x="59" y="21" width="146" height="20" rx="2" />
        <path className="sample-median" d="M135 20V42" />
        {[15, 35, 83, 135, 170, 240, 255].map((x) => (
          <circle key={x} cx={x} cy="50" r="3.5" />
        ))}
        <text x="132" y="70">
          Middle 50%
        </text>
        <path className="sample-bracket" d="M59 59V66H89M175 66H205V59" />
      </svg>
      <div>
        <b>How to read the box plot</b>
        <p>
          Each <strong>dot</strong> is one match. The <strong>whiskers</strong>{" "}
          reach the lowest and highest values. The <strong>box</strong> covers
          the middle 50% of matches. The line inside marks the{" "}
          <strong>median</strong>, the middle value.
        </p>
        <small>
          One match shows a single dot. With only two or three, treat the spread
          as an early estimate.
        </small>
      </div>
    </div>
  );
}

type FiveNumbers = NonNullable<ReturnType<typeof summary>>;
function BoxWhiskers({ stats, max }: { stats: FiveNumbers; max: number }) {
  const { min, max: high, q1, q3, median } = stats;
  if (q1 === null || q3 === null) return null;
  return (
    <>
      <i
        className="whisker"
        style={{ left: pct(min, max), width: pct(high - min, max) }}
      />
      <i
        className="key-band"
        style={{ left: pct(q1, max), width: pct(q3 - q1, max) }}
      />
      <i className="plot-median" style={{ left: pct(median, max) }} />
    </>
  );
}

function PlotReadout({
  team,
  count,
  stats,
  field,
  event,
  eventTitle,
}: {
  team: string;
  count: number;
  stats: FiveNumbers | null;
  field: Measure;
  event: number | null;
  eventTitle: string;
}) {
  const numbers: [string, number | null][] =
    stats && count > 1
      ? [
          ["Low", stats.min],
          ["25th percentile", stats.q1],
          ["Median", stats.median],
          ["75th percentile", stats.q3],
          ["High", stats.max],
        ]
      : [];
  if (count === 1 && stats) numbers.push(["Only match", stats.median]);
  numbers.push([eventTitle, event]);
  return (
    <div className="plot-readout" aria-live="polite" aria-atomic="true">
      <div>
        <b>Team {team}</b>
        <small>
          {count} measured {count === 1 ? "match" : "matches"}
          {count > 1 && count < 4 && " · Small sample"}
        </small>
      </div>
      <dl>
        {numbers.map(([key, n]) => (
          <div key={key}>
            <dt>{key}</dt>
            <dd>{formatStat(n, field.percent)}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

export function MatchSpread({
  teams,
  rows,
  team,
  name,
  select,
  field,
  followTeam,
}: ChartProps & { field: Measure; followTeam: boolean }) {
  const [sort, setSort] = useState<Sort>("event");
  // A pooled rate or a median need not be the average of the per-match dots.
  const eventTitle =
    field.key.endsWith("_per_match") ||
    ["alliance_score_share", "observed_frac"].includes(field.key)
      ? "Average"
      : "Event value";
  const [descending, setDescending] = useState(field.direction !== "lower");
  const scroll = useRef<HTMLDivElement>(null);
  const entries = teams.map((id) => {
    const observations = samples(rows[id], field).sort((a, b) => a.n - b.n);
    const stats = summary(observations.map((s) => s.n));
    const event = value(rows[id], field);
    return { id, observations, stats, event };
  });
  const selectedTeam = entries.find((e) => e.id === team);
  const quartiles = entries.some((e) => e.stats?.q1 != null);
  const order = !quartiles && (sort === "q1" || sort === "q3") ? "event" : sort;
  const ranked = entries
    .map((e) => ({
      ...e,
      shown: order === "event" ? e.event : (e.stats?.[order] ?? null),
    }))
    .sort((a, b) => {
      if (a.shown === null || b.shown === null)
        return (
          Number(a.shown === null) - Number(b.shown === null) ||
          Number(a.id) - Number(b.id)
        );
      return (
        (descending ? -1 : 1) * (a.shown - b.shown) ||
        Number(a.id) - Number(b.id)
      );
    });
  const max = axisLimit(
    Math.max(
      0,
      ...entries.map((e) => Math.max(e.event ?? 0, e.stats?.max ?? 0)),
    ),
    field.percent,
  );
  const fmt = (n: number | null) => formatStat(n, field.percent);
  const hasData = entries.some((e) => e.observations.length > 0);
  useEffect(() => {
    const list = scroll.current;
    const selected = list?.querySelector<HTMLElement>(
      'button[aria-pressed="true"]',
    );
    if (!followTeam || !list || !selected) return;
    const top =
      selected.getBoundingClientRect().top -
      list.getBoundingClientRect().top -
      list.clientTop;
    if (top < 32 || top + selected.offsetHeight > list.clientHeight) {
      list.scrollTop +=
        top - (list.clientHeight - selected.offsetHeight + 32) / 2;
    }
  }, [team, followTeam, teams.length, hasData]);
  if (!entries.length) return <p>No matching teams.</p>;
  if (!hasData)
    return (
      <p>
        No usable match observations for {field.label.toLowerCase()} in this
        selection. See the table for event values.
      </p>
    );
  return (
    <>
      <div className="spread-sort">
        <small>Sort by</small>
        <Select
          aria-label="Order teams by"
          size="xs"
          value={order}
          allowDeselect={false}
          data={Object.entries(sortLabels)
            .filter(([key]) => quartiles || !["q1", "q3"].includes(key))
            .map(([value, label]) => ({
              value,
              label: value === "event" ? eventTitle : label,
            }))}
          onChange={(s) => s && setSort(s as Sort)}
        />
        <button
          type="button"
          aria-label={descending ? "Sort low to high" : "Sort high to low"}
          title={descending ? "Highest first" : "Lowest first"}
          onClick={() => setDescending(!descending)}
        >
          {descending ? (
            <IconSortDescending size={18} />
          ) : (
            <IconSortAscending size={18} />
          )}
        </button>
      </div>
      <PlotLegend />
      <div
        aria-describedby="plot-guide"
        ref={scroll}
        className="spread-scroll"
        data-named={teams.some((id) => !!name(id))}
        key={order + descending}
        role="region"
        aria-label={field.label + " by team"}
      >
        <div className="spread-row spread-heading">
          <span>Team</span>
          <span title="Matches with this measurement">Matches</span>
          <div className="spread-scale">
            {[0, 1, 2, 3, 4].map((i) => (
              <span key={i} style={{ left: i * 25 + "%" }}>
                {fmt((max * i) / 4)}
              </span>
            ))}
          </div>
          <span>
            {order === "event"
              ? eventTitle === "Average"
                ? "Average"
                : "Event"
              : order === "min"
                ? "Low"
                : order === "max"
                  ? "High"
                  : order === "median"
                    ? "Median"
                    : order.toUpperCase()}
          </span>
        </div>
        {ranked.map(({ id, observations, stats, shown }) => {
          let lane = 0;
          return (
            <button
              type="button"
              key={id}
              className="spread-row spread-team"
              aria-pressed={id === team}
              aria-label={
                "Team " +
                id +
                " · " +
                observations.length +
                " matches · " +
                (order === "event" ? eventTitle : sortLabels[order]) +
                " " +
                fmt(shown) +
                (stats && observations.length > 1
                  ? ", low " +
                    fmt(stats.min) +
                    ", median " +
                    fmt(stats.median) +
                    ", high " +
                    fmt(stats.max)
                  : "")
              }
              onClick={() => select(id)}
            >
              <span className="spread-id">
                <b>{id}</b>
                <small>{name(id)}</small>
              </span>
              <span>{observations.length || "—"}</span>
              <span
                className="spread-plot"
                data-single={observations.length === 1}
                aria-hidden="true"
              >
                {stats && (
                  <>
                    <BoxWhiskers stats={stats} max={max} />
                    {observations.map(({ match, n }, i) => {
                      lane =
                        i > 0 && (n - observations[i - 1].n) / max < 0.025
                          ? lane + 1
                          : 0;
                      return (
                        <i
                          className="key-dot"
                          key={match.match_key}
                          title={label(match.match_key) + " · " + fmt(n)}
                          style={{
                            left: pct(n, max),
                            marginTop: [0, -5, 5][lane % 3],
                          }}
                        />
                      );
                    })}
                  </>
                )}
              </span>
              <strong>{fmt(shown)}</strong>
            </button>
          );
        })}
      </div>
      {selectedTeam && (
        <PlotReadout
          team={team}
          count={selectedTeam.observations.length}
          stats={selectedTeam.stats}
          field={field}
          event={selectedTeam.event}
          eventTitle={eventTitle}
        />
      )}
      <small className="chart-note">
        {measureNotes[field.key] ||
          "Event values use the scorer’s original calculations."}{" "}
        Select a team for its exact values and match breakdown.
      </small>
    </>
  );
}

export function CompareTeams({
  team,
  teams,
  rows,
  name,
  select,
  fields,
  others,
  setOthers,
}: ChartProps & {
  fields: Measure[];
  others: string[];
  setOthers: (ids: string[]) => void;
}) {
  const selected = [team, ...others].filter((id) => teams.includes(id));
  return (
    <div className="team-compare">
      <MultiSelect
        searchable
        clearable
        maxValues={3}
        label={"Compare team " + team + " with"}
        placeholder={others.length ? "" : "Choose up to three teams"}
        data={teams
          .filter((id) => id !== team)
          .map((id) => ({
            value: id,
            label: [id, name(id)].filter(Boolean).join(" · "),
          }))}
        value={others}
        onChange={setOthers}
        nothingFoundMessage="No matching teams"
      />
      <div className="compare-counts">
        {selected.map((id) => (
          <small key={id}>
            <b>{id}</b> · {rows[id]?.n_counted ?? 0} counted{" "}
            {rows[id]?.low_data && " · Limited data"}
          </small>
        ))}
      </div>
      {!selected.length && <p>Choose a team with processed matches.</p>}
      <div className="versus-grid">
        {fields.map((f) => {
          const values = eventValues(rows, f);
          const median = summary(values)?.median;
          const max = axisLimit(Math.max(0, ...values), f.percent);
          return (
            <div key={f.key}>
              <div className="line">
                <b>{f.label}</b>
                {median != null && (
                  <small>Median {formatStat(median, f.percent)}</small>
                )}
              </div>
              {selected.map((id) => {
                const n = value(rows[id], f);
                return (
                  <button
                    type="button"
                    className="versus-line"
                    key={id}
                    onClick={() => select(id)}
                    title={name(id)}
                    aria-pressed={team === id}
                  >
                    <b>{id}</b>
                    <span className="stat-meter">
                      {n !== null && <i style={{ width: pct(n, max) }} />}
                      {median != null && (
                        <em style={{ left: pct(median, max) }} />
                      )}
                    </span>
                    <strong>{formatStat(n, f.percent)}</strong>
                  </button>
                );
              })}
            </div>
          );
        })}
      </div>
      <small>
        Each measure uses the same scale for all teams. The line marks the
        median across teams at this event. A dash means no measurement.
      </small>
    </div>
  );
}

export function EventProfile({
  team,
  fields,
  rows,
  focus,
  choose,
}: {
  team: string;
  fields: Measure[];
  rows: Records;
  focus: Measure;
  choose: (key: string) => void;
}) {
  const row = rows[team];
  const n = value(row, focus);
  const values = eventValues(rows, focus);
  const median = summary(values)?.median;
  const count = samples(row, focus).length;
  const delta =
    median != null && n != null ? Number((n - median).toFixed(2)) : 0;
  return (
    <>
      <div className="profile-measures">
        {fields.map((f) => {
          const vals = eventValues(rows, f);
          const max = Math.max(...vals, 0.01);
          const mid = summary(vals)?.median;
          const v = value(row, f);
          return (
            <button
              type="button"
              key={f.key}
              aria-pressed={focus.key === f.key}
              onClick={() => choose(f.key)}
              title={
                mid == null
                  ? "No event median"
                  : "Event median " + formatStat(mid, f.percent)
              }
            >
              <small>{f.label}</small>
              <strong>{formatStat(v, f.percent)}</strong>
              <span className="stat-meter">
                {v !== null && <i style={{ width: pct(v, max) }} />}
                {mid != null && <em style={{ left: pct(mid, max) }} />}
              </span>
            </button>
          );
        })}
      </div>
      {median != null && n !== null && (
        <div className="profile-context">
          <span>
            <i className="key-event" />
            Event median <b>{formatStat(median, focus.percent)}</b> across{" "}
            {values.length} teams
          </span>
          <span>
            {focus.label} ·{" "}
            {delta === 0
              ? "At the median"
              : formatStat(Math.abs(delta)) +
                (focus.percent ? " percentage points" : "") +
                (delta > 0 ? " above median" : " below median")}
          </span>
          {count > 0 && (
            <span>
              {count} {count === 1 ? "measurement" : "measurements"}
            </span>
          )}
        </div>
      )}
    </>
  );
}

export function MatchBars({
  history,
  focus,
  matchLink,
}: {
  history: Observation[];
  focus: Measure;
  matchLink: (key: string) => string;
}) {
  const split = focus.key === "total_points_per_match";
  const sections = history.flatMap(({ event, row }) => {
    if (!Array.isArray(row.matches) || !row.matches.length) return [];
    const items = row.matches.map((m) => ({
      match: m,
      n: matchValue(m, focus),
    }));
    return [
      {
        event,
        items,
        aggregate: value(row, focus),
        change: split ? qualificationSplit(row.matches) : null,
      },
    ];
  });
  if (!sections.length) return null;
  const measured = sections.flatMap((s) =>
    s.items.flatMap((d) => (d.n === null ? [] : [d.n])),
  );
  if (!measured.length)
    return <p>No measured matches for {focus.label.toLowerCase()}.</p>;
  const max = axisLimit(Math.max(...measured), focus.percent);
  return (
    <div className="match-bars">
      <div className="line">
        <h3>Match by match · {focus.label}</h3>
        {split && (
          <div className="chart-key">
            <span>
              <i className="auto-fill" />
              Auto
            </span>
            <span>
              <i className="tele-fill" />
              Teleop
            </span>
          </div>
        )}
      </div>
      {sections.map(({ event, items, aggregate, change }) => (
        <div key={event.event_key}>
          {(sections.length > 1 || split) && (
            <div className="line">
              <b>{event.event_name}</b>
              <small>
                {split ? "Average hub points" : "Event value"}{" "}
                {formatStat(aggregate, focus.percent)}
              </small>
            </div>
          )}
          {change && (
            <p className="qual-split">
              Average points in qualifications
              <span>
                First {change.size} <b>{formatStat(change.first)}</b>
              </span>
              <span>
                Last {change.size} <b>{formatStat(change.last)}</b>
              </span>
            </p>
          )}
          <div
            data-compact={items.length <= 3 && sections.length === 1}
            className="bars-scroll"
            role="region"
            aria-label={event.event_name + " match chart"}
          >
            <div className="bar-axis">
              <span>{formatStat(max, focus.percent)}</span>
              <span>{formatStat(max / 2, focus.percent)}</span>
              <span>0</span>
            </div>
            <div className="bar-grid">
              {split &&
                aggregate !== null &&
                aggregate > 0 &&
                (items.length > 3 || sections.length > 1) && (
                  <span
                    aria-hidden="true"
                    className="bar-average"
                    style={{ top: 130 * (1 - aggregate / max) }}
                  />
                )}
              {items.map(({ match: m, n }) => {
                const parts =
                  split &&
                  typeof m.auto_points === "number" &&
                  typeof m.teleop_points === "number";
                const auto = Number(m.auto_points),
                  tele = Number(m.teleop_points);
                const caption = [
                  label(m.match_key),
                  n === null ? "Not measured" : formatStat(n, focus.percent),
                  parts
                    ? "Auto " +
                      formatStat(auto) +
                      " · Teleop " +
                      formatStat(tele)
                    : "",
                  "Open replay",
                ]
                  .filter(Boolean)
                  .join(" · ");
                return (
                  <Tooltip
                    key={m.match_key}
                    label={caption}
                    withArrow
                    openDelay={100}
                    events={{ hover: true, focus: true, touch: false }}
                  >
                    <a
                      href={matchLink(m.match_key)}
                      data-playoff={playoff(m.match_key)}
                      aria-label={caption}
                    >
                      <span className="bar-space">
                        <span
                          className="bar-shape"
                          data-missing={n === null}
                          style={
                            { "--bar-size": pct(n ?? 0, max) } as CSSProperties
                          }
                        >
                          <b>{formatStat(n, focus.percent)}</b>
                          {parts && auto + tele > 0 && (
                            <i
                              className="auto-fill"
                              style={
                                {
                                  "--auto-size": pct(auto, auto + tele),
                                } as CSSProperties
                              }
                            />
                          )}
                        </span>
                      </span>
                      <span className="bar-label">
                        {label(m.match_key)}
                        <IconArrowUpRight size={11} />
                      </span>
                      {items.length <= 3 && sections.length === 1 && parts && (
                        <small className="phase-totals">
                          Auto {formatStat(auto)} · Teleop {formatStat(tele)}
                        </small>
                      )}
                    </a>
                  </Tooltip>
                );
              })}
            </div>
          </div>
        </div>
      ))}
      <small>
        {split &&
          sections.some(
            (s) =>
              s.aggregate !== null &&
              s.aggregate > 0 &&
              (s.items.length > 3 || sections.length > 1),
          ) &&
          "The dashed line marks the team’s event average. "}
        Open a match to review its replay. A dash means the measurement is
        unavailable.{" "}
        {sections.some((s) =>
          s.items.some((i) => playoff(i.match.match_key)),
        ) && "Underlined match labels indicate playoffs."}
      </small>
    </div>
  );
}
