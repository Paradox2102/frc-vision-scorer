export type Match = {
  key: string;
  label: string;
  video_key?: string;
  blue_score: number | null;
  red_score: number | null;
  blue_teams: string[];
  red_teams: string[];
};
export type Competition = {
  event_key: string;
  event_name: string;
  matches: Match[];
  teams: Record<string, { name: string }>;
};
export type Replay = {
  id: string;
  match_key: string;
  status: string;
  thumb_url: string;
  video_url: string;
  render_status?: "queued" | "rendering" | "rendered" | "render_failed" | null;
  layers_url?: string | null;
};

export function rendering(r: Replay) {
  return r.render_status === "queued" || r.render_status === "rendering";
}

export function videoNotice(r: Replay) {
  if (rendering(r))
    return "Preparing the annotated video locally. It will appear here when ready.";
  if (r.render_status === "render_failed")
    return "The local video render failed. Match data is still available.";
  return null;
}

export function reviewUrl(match: string, replay?: string) {
  return "/?" + new URLSearchParams({ match, ...(replay ? { replay } : {}) });
}

export function eligibleTiming(job: {
  reuse_gpu?: boolean;
  failed_at?: string;
  cleanup_failed?: boolean;
  key_pending?: boolean;
  released?: number;
  rental_start?: number;
  deadline?: number;
  minutes: number;
}) {
  const start = job.rental_start,
    end = job.released;
  return (
    !!start &&
    !!end &&
    end > start &&
    !job.reuse_gpu &&
    !job.failed_at &&
    !job.cleanup_failed &&
    !job.key_pending &&
    end <= (job.deadline ?? start + job.minutes * 60)
  );
}
export type Frame = {
  robots?: import("./position").RobotSample[];
  frame_num: number;
  t: number;
  scores: { red: number; blue: number };
};
export type Grade = {
  value: number | null;
  reason: string;
  confidence: string | null;
};
export type Stage = {
  evidence?: { observed_s: number };
  key: string;
  label: string;
  performance: Grade;
  drive: Grade;
  stability: Grade;
  defense: Grade;
};
export type Report = {
  match: string;
  alliance: string;
  scores: [number, number] | null;
  replay: string;
  source_fps: number;
  broadcast: boolean;
  ratings: Stage[];
  phases: {
    duration_s: number;
    phase: string;
    start_s: number;
    end_s: number;
  }[];
  notes: {
    t_video: number;
    type: string;
    quote: string;
    cameras?: {
      verdict: "agree" | "against" | "open";
      at: number | null;
      until: number | null;
      why: string;
    };
  }[];
  actions: { robot: string; action: string; t_start: number; t_end: number }[];
  points: { phase: string; t: number; splits: Record<string, number> }[];
};
export async function api<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  const data = await r.json();
  if (!r.ok || data.error)
    throw Error(data.error || data.detail || r.statusText);
  return data;
}
export const stamp = (t: number) =>
  Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
export function atTime(frames: Frame[], seconds: number, fps: number) {
  let l = 0,
    r = frames.length;
  while (l < r) {
    const m = (l + r) >> 1;
    if (frames[m].frame_num <= seconds * fps + 0.00001) l = m + 1;
    else r = m;
  }
  return frames[l - 1] as Frame | undefined;
}

// The scorer emits timestamped batches, sometimes several at one instant.
// Show only recorded changes. Interpolation would invent scoring times.
export function lastUpdate(points: Report["points"], time: number) {
  let at = -Infinity;
  for (const p of points) if (p.t <= time && p.t > at) at = p.t;
  const deltas: Record<string, number> = {};
  for (const p of points)
    if (p.t === at)
      for (const [team, n] of Object.entries(p.splits))
        deltas[team] = (deltas[team] || 0) + n;
  return { at, deltas };
}
export function phaseAt(phases: Report["phases"], time: number) {
  const contains = (key: string) =>
    phases.some((p) => p.phase === key && p.start_s <= time && time < p.end_s);
  return ["auto", "endgame", "teleop"].find(contains);
}

// Reserve seeks for discontinuities. Re-seeking for every small decode delay
// prevents the muted player from ever presenting its next frame.
export function followerSync(
  drift: number,
  running: boolean,
  interval: number,
) {
  const distance = Math.abs(drift);
  return {
    seek: distance > (running ? Math.max(0.35, interval * 3) : 0.01),
    rate:
      !running || distance < 0.015
        ? 1
        : 1 + Math.min(0.25, Math.max(-0.25, drift * 2)),
    visible: distance <= Math.max(0.115, interval),
  };
}

export type ScorerProgress = {
  phase?: string;
  progress?: number | null;
  poll_failed?: boolean;
  polled_at?: number;
  progress_seen?: number;
  processing_start?: number;
  started?: number;
};

export function scorerProgress(record: ScorerProgress, now: number) {
  const phase = record.phase ?? "Processing · stage unavailable";
  if (phase === "Transferring replay") return phase;
  const value = record.progress;
  const percent =
    phase === "Tracking pipeline" && value != null && value >= 0 && value <= 100
      ? " · " + value + "%"
      : "";
  const last = record.polled_at ?? record.processing_start ?? record.started;
  if (record.poll_failed || (last && now - last > 45 && record.phase))
    return "Update delayed · last reported " + phase + percent;
  if (record.progress_seen && now - record.progress_seen >= 90)
    return (
      phase +
      percent +
      " · unchanged for " +
      stamp(Math.floor(now - record.progress_seen))
    );
  return phase + percent;
}

export function trackingMessage(message?: string) {
  return !!message && /^\[[^\]]+\] (Exporting frames \(|View ')/.test(message);
}
