import type { Measure, MetricMatch, MetricRow } from "./trends";

export const formatStat = (n: number | null, percent = false) =>
  n == null
    ? "—"
    : n.toLocaleString("en-US", { maximumFractionDigits: 2 }) +
      (percent ? "%" : "");

// Explicitly relate each event statistic to its per-match evidence. Keep
// the API's event value, since several measures pool time or individual shots.
const matchFields: Record<string, string> = {
  total_points_per_match: "total_points",
  auto_points_per_match: "auto_points",
  teleop_points_per_match: "teleop_points",
  peak_fire_rate_bps: "peak_fire_rate_bps",
  alliance_score_share: "alliance_share",
  shots_counted_per_match: "shots_counted",
  passes_counted_per_match: "passes_counted",
  shooting_s_per_match: "shooting_s",
  passing_s_per_match: "passing_s",
  shoot_dist_mean_m: "shoot_dist_mean_m",
  avg_speed_mps: "avg_speed_mps",
  max_sustained_mps: "max_sustained_mps",
  moving_frac: "moving_frac",
  stationary_s_per_match: "stationary_s",
  observed_frac: "observed_frac",
  cycles_per_min: "cycles_per_min",
  cycles_auto_per_match: "cycles_auto",
  cycles_teleop_per_match: "cycles_teleop",
  def_s_per_match: "def_s",
  defended_s_per_match: "defended_s",
  crossing_s_per_match: "crossing_s",
  zone_s_per_match: "zone_s",
  intake_balls_per_match: "intake_balls",
  balls_per_min: "balls_per_min",
  balls_per_10m: "balls_per_10m",
  n_pickups_per_match: "n_pickups",
  path_m_per_match: "path_m",
};

const finite = (v: unknown): v is number =>
  typeof v === "number" && Number.isFinite(v);

export function quantile(sorted: number[], q: number) {
  const index = (sorted.length - 1) * q;
  const i = Math.floor(index);
  return sorted[i] + (sorted[Math.ceil(index)] - sorted[i]) * (index - i);
}

export function matchValue(m: MetricMatch, f: Measure): number | null {
  // Observed time includes every processed match, even those too short to rank.
  if (m.counted === false && f.key !== "observed_frac") return null;
  if (f.key === "def_share") {
    return finite(m.def_s) &&
      finite(m.teleop_tracked_s) &&
      m.teleop_tracked_s > 0
      ? (100 * m.def_s) / m.teleop_tracked_s
      : null;
  }
  if (f.key === "mean_cycle_s" || f.key === "median_cycle_s") {
    const times = Array.isArray(m.cycle_return_times)
      ? m.cycle_return_times.filter(finite)
      : [];
    if (!times.length) return null;
    return f.key === "mean_cycle_s"
      ? times.reduce((a, b) => a + b, 0) / times.length
      : quantile(
          times.sort((a, b) => a - b),
          0.5,
        );
  }
  const n = m[matchFields[f.key]];
  return finite(n) ? n * (f.percent ? 100 : 1) : null;
}

export function samples(row: MetricRow | undefined, f: Measure) {
  if (!Array.isArray(row?.matches)) return [];
  return row.matches.flatMap((match) => {
    const n = matchValue(match, f);
    return n === null ? [] : [{ match, n }];
  });
}

export function summary(values: number[]) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  return {
    min: sorted[0],
    max: sorted[sorted.length - 1],
    median: quantile(sorted, 0.5),
    q1: sorted.length >= 2 ? quantile(sorted, 0.25) : null,
    q3: sorted.length >= 2 ? quantile(sorted, 0.75) : null,
  };
}

export function axisLimit(n: number, percent?: boolean) {
  if (percent && n <= 100) return 100;
  if (n <= 0) return 1;
  const unit = Math.pow(10, Math.floor(Math.log10(n))) / 4;
  return Math.ceil(n / unit) * unit;
}

export type PathTrack = {
  match: string;
  alliance: string;
  auto: number;
  endgame: number;
  period: number;
  points: [number, number, number][];
  segments: [number, number][];
  seen: { auto: number; teleop: number };
  jumps: number;
};

// Use exactly the same segments, phase cuts and duration cap for the heatmap
// and zone totals. Never bridge a gap in the underlying path.
export function visitPositions(
  track: PathTrack,
  phase: string,
  visit: (x: number, y: number, dt: number, startSegment: boolean) => void,
) {
  for (const [a, b] of track.segments) {
    let last = "";
    for (let i = a; i <= b; i++) {
      const [t, x, y] = track.points[i];
      const period =
        t < track.auto ? "Auto" : t < track.endgame ? "Teleop" : "Endgame";
      if (
        (phase !== "All phases" && phase !== period) ||
        x < 0 ||
        x > 1 ||
        y < 0 ||
        y > 1
      ) {
        last = "";
        continue;
      }
      const dt =
        i < b
          ? Math.min(track.period, track.points[i + 1][0] - t)
          : track.period;
      visit(x, y, Math.max(0, dt), last !== period);
      last = period;
    }
  }
}

export function zones(tracks: PathTrack[], phase: string, boundary: number) {
  const seconds = [0, 0, 0];
  for (const track of tracks)
    visitPositions(track, phase, (x, _, dt) => {
      seconds[x <= boundary ? 0 : x >= 1 - boundary ? 2 : 1] += dt;
    });
  return seconds;
}

// Compare equally sized halves of qualification play only. For odd counts
// the middle match is left out, and playoff games never change this split.
export function qualificationSplit(matches: MetricMatch[]) {
  const scored = matches
    .filter(
      (m) =>
        m.comp_level === "qm" &&
        finite(m.match_number) &&
        m.counted !== false &&
        finite(m.total_points),
    )
    .sort((a, b) => Number(a.match_number) - Number(b.match_number));
  const size = Math.floor(scored.length / 2);
  if (size < 3) return null;
  const mean = (ms: MetricMatch[]) =>
    ms.reduce((sum, m) => sum + Number(m.total_points), 0) / size;
  return {
    size,
    first: mean(scored.slice(0, size)),
    last: mean(scored.slice(-size)),
  };
}

// Give each measured match equal weight across events. Sustained speed is
// the median of match maxima, as in the movement metric.
export function benchmark(
  events: Record<string, MetricRow>[],
  team: string,
  f: Measure,
) {
  const pool = new Map<string, number[]>();
  for (const rows of events) {
    for (const [id, row] of Object.entries(rows)) {
      const numbers = samples(row, f).map(({ n }) => n);
      if (numbers.length) pool.set(id, [...(pool.get(id) ?? []), ...numbers]);
    }
  }
  function aggregate(id: string, values: number[]) {
    // Prefer the scorer's published aggregate (computed before rounding
    // individual matches) when a single event is in scope.
    const reported = events.length === 1 ? events[0][id]?.[f.key] : null;
    if (finite(reported)) return reported;
    const v =
      f.key === "max_sustained_mps"
        ? summary(values)!.median
        : values.reduce((sum, n) => sum + n, 0) / values.length;
    return Number(v.toFixed(2));
  }
  const own = pool.get(team) || [];
  const n = own.length ? aggregate(team, own) : null;
  const peers = [...pool]
    .filter(([, a]) => a.length >= 3)
    .map(([id, a]) => aggregate(id, a));
  const rank =
    n === null || own.length < 3 ? null : 1 + peers.filter((v) => v > n).length;
  return { n, count: own.length, rank, peers };
}

export function playoff(key: string) {
  return /_(?:ef|qf|sf|f)\d+m\d+$/.test(key);
}

export function defenseFrequency(
  row: MetricRow | undefined,
  f: Measure,
  threshold: number,
) {
  const items = (row?.matches ?? []).map((match) => ({
    key: match.match_key,
    seconds: matchValue(match, f),
  }));
  const counted = items.filter((m) => m.seconds !== null);
  return {
    items,
    count: counted.length,
    hits: counted.filter((m) => m.seconds! >= threshold).length,
  };
}
