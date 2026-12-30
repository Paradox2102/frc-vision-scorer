export type Direction = "higher" | "lower" | "neutral";
export type Measure = {
  key: string;
  label: string;
  direction: Direction;
  percent?: boolean;
};
export type MetricMatch = Record<string, unknown> & {
  match_key: string;
  counted?: boolean;
  total_points?: number;
  auto_points?: number;
  teleop_points?: number;
};
export type MetricRow = Record<string, unknown> & {
  n_counted?: number;
  low_data?: boolean;
  matches?: MetricMatch[];
};
export type EventInfo = {
  event_key: string;
  event_name: string;
  start_date: string | null;
  n_matches: number;
  year: number;
  metrics: { key: string }[];
};
export type Observation = { event: EventInfo; row: MetricRow };
const field = (
  key: string,
  label: string,
  direction: Direction = "neutral",
  percent = false,
): Measure => ({ key, label, direction, percent });
export const groups = [
  {
    key: "shooting_passing",
    label: "Scoring",
    fields: [
      field("total_points_per_match", "Points / match", "higher"),
      field("auto_points_per_match", "Auto / match", "higher"),
      field("teleop_points_per_match", "Teleop / match", "higher"),
      field("peak_fire_rate_bps", "Peak balls / s", "higher"),
      field("alliance_score_share", "Alliance share", "neutral", true),
    ],
  },
  {
    key: "shooting_passing",
    label: "Shooting & passing",
    fields: [
      field("shots_counted_per_match", "Shots / match"),
      field("passes_counted_per_match", "Passes / match"),
      field("shooting_s_per_match", "Shooting s / match"),
      field("passing_s_per_match", "Passing s / match"),
      field("shoot_dist_mean_m", "Range · m"),
    ],
  },
  {
    key: "movement",
    label: "Movement",
    fields: [
      field("avg_speed_mps", "Avg m/s"),
      field("max_sustained_mps", "Sustained m/s"),
      field("moving_frac", "Moving", "neutral", true),
      field("stationary_s_per_match", "Still s / match"),
      field("observed_frac", "Speed observed", "neutral", true),
    ],
  },
  {
    key: "cycles",
    label: "Cycles",
    fields: [
      field("cycles_per_min", "Cycles / min", "higher"),
      field("cycles_auto_per_match", "Auto / match", "higher"),
      field("cycles_teleop_per_match", "Teleop / match", "higher"),
      field("mean_cycle_s", "Mean cycle · s", "lower"),
      field("median_cycle_s", "Median cycle · s", "lower"),
    ],
  },
  {
    key: "defense_types",
    label: "Defense",
    fields: [
      field("def_s_per_match", "Defense s / match"),
      field("defended_s_per_match", "Pressured s / match"),
      field("crossing_s_per_match", "Crossing s / match"),
      field("zone_s_per_match", "Zone s / match"),
      field("def_share", "Defense share", "neutral", true),
    ],
  },
  {
    key: "fuel_harvest",
    label: "Intake",
    fields: [
      field("intake_balls_per_match", "Balls / match", "higher"),
      field("balls_per_min", "Balls / min", "higher"),
      field("balls_per_10m", "Balls / 10 m", "higher"),
      field("n_pickups_per_match", "Pickups / match"),
      field("path_m_per_match", "Path m / match"),
    ],
  },
  {
    key: "announcer",
    label: "Commentary",
    fields: [
      field("issues", "Issues"),
      field("stuck", "Stuck"),
      field("tipped", "Tipped"),
      field("defense_played", "Defense calls"),
      field("n_mentions", "Mentions"),
    ],
  },
];
export function value(row: MetricRow | undefined, field: Measure) {
  const n = row?.[field.key];
  return typeof n === "number" && Number.isFinite(n)
    ? n * (field.percent ? 100 : 1)
    : null;
}
export function trend(rows: Observation[], field: Measure) {
  const samples = rows
    .flatMap(({ event, row }) => {
      const n = value(row, field);
      return event.start_date && n !== null && row.n_counted !== 0
        ? [{ date: event.start_date, n }]
        : [];
    })
    .sort((a, b) => a.date.localeCompare(b.date));
  const last = samples.at(-1);
  if (!last || last.date === samples[0].date) return null;
  const delta = Number((last.n - samples[0].n).toFixed(2));
  const status =
    delta === 0
      ? "Steady"
      : field.direction === "neutral"
        ? delta > 0
          ? "Up"
          : "Down"
        : delta > 0 === (field.direction === "higher")
          ? "Improved"
          : "Declined";
  return { delta, status };
}

export function movementSummary(e: Record<string, unknown>, counted: boolean) {
  const seconds = (v: unknown) =>
    typeof v === "number" && Number.isFinite(v)
      ? Number(v.toFixed(1)) + " s"
      : "—";
  const parts = [
    seconds(e.observed_s) + " with usable speed",
    seconds(e.measured_s) + " measured",
    seconds(e.tentative_s) + " tentative ID",
    seconds(e.estimated_s) + " estimated",
    seconds(e.coasting_s) + " coasting",
    seconds(e.unknown_s) + " unknown",
  ];
  return (
    (counted ? "" : "Too little observed time to rank this match. ") +
    parts.join(" · ") +
    ". Only confirmed visible positions contribute to speed."
  );
}
