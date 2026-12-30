import type { Frame } from "./model";

export type RobotSample = {
  team_number?: string | number | null;
  field_pos?: number[] | null;
  state?: string;
  confirmed?: boolean;
  alliance?: string;
};

export const kinds = ["measured", "tentative", "estimated", "unknown"] as const;
type Kind = (typeof kinds)[number];
type Span = { start: number; end: number; kind: Kind; count: number };

export function classify(frame: Frame, team: string, side: string): Kind {
  if (!Array.isArray(frame.robots)) return "unknown";
  const rows = frame.robots.filter((r) => r && String(r.team_number) === team);
  if (rows.length !== 1) return "unknown";
  const r = rows[0];
  if (
    (r.alliance && r.alliance !== side) ||
    !Array.isArray(r.field_pos) ||
    r.field_pos.length !== 2 ||
    !r.field_pos.every(Number.isFinite)
  )
    return "unknown";
  if (r.state === "visible")
    return r.confirmed === true ? "measured" : "tentative";
  return r.state === "coasting" || r.state === "estimated"
    ? "estimated"
    : "unknown";
}

// Source time includes cuts that are absent from the encoded HUD. Never span those cuts.
export function evidence(
  frames: Frame[],
  fps: number,
  team: string,
  side: string,
) {
  if (
    !Number.isFinite(fps) ||
    fps <= 0 ||
    frames.length < 2 ||
    !frames.some(
      (f) =>
        Array.isArray(f.robots) &&
        f.robots.some((r) =>
          ["visible", "coasting", "estimated"].includes(r?.state ?? ""),
        ),
    )
  )
    return null;
  const deltas = frames
    .slice(1)
    .map((f, i) => f.frame_num - frames[i].frame_num);
  if (
    !Number.isFinite(frames[0].frame_num) ||
    deltas.some((d) => d <= 0 || !Number.isFinite(d))
  )
    return null;
  const step = deltas.sort((a, b) => a - b)[
    Math.floor((deltas.length - 1) / 2)
  ];
  // An irregular recording must not paint one sample over another.
  if (deltas[0] < step) return null;
  const spans: Span[] = [];
  const counts = { measured: 0, tentative: 0, estimated: 0, unknown: 0 };
  for (const f of frames) {
    const kind = classify(f, team, side);
    counts[kind]++;
    const last = spans.at(-1);
    if (last && last.kind === kind && last.end === f.frame_num) {
      last.end += step;
      last.count++;
    } else
      spans.push({
        start: f.frame_num,
        end: f.frame_num + step,
        kind,
        count: 1,
      });
  }
  const first = spans[0].start,
    end = spans.at(-1)!.end;
  const longest = (kind: Kind) =>
    spans.filter((s) => s.kind === kind).sort((a, b) => b.count - a.count)[0];
  return {
    counts,
    spans,
    first,
    end,
    step,
    best: longest("measured"),
    gap: longest("unknown"),
    tentative: longest("tentative"),
  };
}
