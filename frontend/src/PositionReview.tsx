import { useMemo } from "react";
import { classify, evidence, kinds } from "./position";
import { stamp, type Frame, type Match, type Report } from "./model";
import "./position.css";
const labels = {
  measured: "Measured",
  tentative: "Tentative ID",
  estimated: "Estimated",
  unknown: "Unknown",
};
export function PositionReview({
  frames,
  data,
  team,
  choose,
  match,
  time,
  seek,
  frame,
}: {
  frames: Frame[];
  data: Report;
  team: string;
  choose: (s: string) => void;
  match: Match;
  time: number;
  seek: (t: number, inspect?: boolean) => void;
  frame?: Frame;
}) {
  const fps = data.source_fps;
  const side = match.red_teams.includes(team) ? "red" : "blue";
  const track = useMemo(
    () => evidence(frames, fps, team, side),
    [frames, fps, team, side],
  );
  const gradient = useMemo(
    () =>
      track?.spans
        .map((s, i) => {
          const width = track.end - track.first;
          const previous = track.spans[i - 1];
          const cut =
            previous && previous.end < s.start
              ? "white " +
                (100 * (previous.end - track.first)) / width +
                "% " +
                (100 * (s.start - track.first)) / width +
                "%,"
              : "";
          return (
            cut +
            "var(--" +
            s.kind +
            ") " +
            (100 * (s.start - track.first)) / width +
            "% " +
            (100 * (s.end - track.first)) / width +
            "%"
          );
        })
        .join(","),
    [track],
  );
  const action = useMemo(
    () =>
      data.actions
        .filter(
          (a) =>
            String(a.robot) === team &&
            Number.isFinite(a.t_start) &&
            a.t_start >= 0,
        )
        .sort((a, b) => a.t_start - b.t_start),
    [data.actions, team],
  ).find((a) => a.t_start > time + 2);
  if (!track) return null;
  const { counts, best, gap, tentative, first, end, step } = track;
  const position = (time * fps - first) / (end - first);
  const status = frame
    ? labels[classify(frame, team, side)]
    : "Outside samples";
  function jump(t: number, inspect = true) {
    seek(t, inspect);
    document
      .querySelector(".workspace .screen")
      ?.scrollIntoView({ block: "nearest" });
  }
  const cue = best ?? tentative;
  const duration = (n: number) => ((n * step) / fps).toFixed(1) + " s";
  return (
    <div className="position-review">
      <div className="position-head">
        <strong>Position evidence</strong>
        <span>
          {stamp(time)} · {status}
        </span>
      </div>
      <div
        className="position-teams"
        role="group"
        aria-label="Position evidence team"
      >
        {[...match.red_teams, ...match.blue_teams].map((t) => (
          <button
            key={t}
            className={match.red_teams.includes(t) ? "red" : "blue"}
            aria-pressed={team === t}
            onClick={() => choose(t)}
          >
            {t}
          </button>
        ))}
      </div>
      <div
        className="position-track"
        aria-hidden="true"
        style={{
          backgroundImage: "linear-gradient(to right," + gradient + ")",
        }}
      >
        {position >= 0 && position <= 1 && (
          <i style={{ left: position * 100 + "%" }} />
        )}
      </div>
      <div className="position-counts">
        {kinds.map((k) => (
          <span key={k}>
            <i style={{ backgroundColor: "var(--" + k + ")" }} />
            {labels[k]} <b>{counts[k].toLocaleString()}</b>
          </span>
        ))}
      </div>
      {!best && (
        <p>
          Team {team} has no measured position with a confirmed ID. Gaps do not
          establish absence or inactivity.
        </p>
      )}
      <div className="position-cues">
        {cue && (
          <button onClick={() => jump(cue.start / fps)}>
            {stamp(cue.start / fps)} · Longest{" "}
            {best ? "measured run" : "tentative ID"} · {duration(cue.count)}
          </button>
        )}
        {gap && (
          <button onClick={() => jump(gap.start / fps)}>
            {stamp(gap.start / fps)} · Longest gap · {duration(gap.count)}
          </button>
        )}
        {action && data.broadcast && (
          <button onClick={() => jump(action.t_start - 2, false)}>
            ▶ {stamp(action.t_start)} · Next {action.action} clip
          </button>
        )}
      </div>
      <details>
        <summary>How to read {frames.length.toLocaleString()} samples</summary>
        Measured means a visible track with a machine-confirmed team label. A
        visible track without that confirmation has a tentative ID. Estimated
        includes coasting positions. Unknown means no unique usable team
        position. White breaks are unsampled time. Counts cover the replay,
        including lead-in. They do not measure accuracy. Times use the source
        clock. Position and gap buttons pause at the first sample.
      </details>
    </div>
  );
}
