import test from "node:test";
import assert from "node:assert/strict";
import { atTime } from "./src/model.ts";

// The HUD is contiguous even when source camera frames are skipped.
const frames = [270, 276, 282, 306, 312].map((frame_num, i) => ({
  frame_num,
  t: i / 10,
}));
test("source time is independent of the encoded HUD clock", () => {
  assert.equal(atTime(frames, 4.4, 60), undefined);
  assert.equal(atTime(frames, 4.5, 60).t, 0);
  assert.equal(atTime(frames, 4.65, 60).t, 0.1);
  assert.equal(atTime(frames, 5.1, 60).t, 0.3);
  assert.equal(atTime(frames, 5.2, 60).t, 0.4);
  assert.equal(atTime(frames, 4.7, 60).t, 0.2);
});
test("a gap holds the preceding score and never pulls future data", () => {
  assert.equal(atTime(frames, 5, 60).t, 0.2);
  assert.equal(atTime(frames, 200, 60).t, 0.4);
  assert.equal(atTime([], 2, 60), undefined);
});
import { lastUpdate, phaseAt } from "./src/model.ts";
test("playback holds batches across gaps and rewinds without future points", () => {
  const events = [
    { t: 90, splits: { 3128: 1 } },
    { t: 109.4, splits: { 6497: 71.8 } },
    { t: 109.4, splits: { 2724: 2.2 } },
  ];
  assert.deepEqual(lastUpdate(events, 107.69).deltas, { 3128: 1 });
  assert.deepEqual(lastUpdate(events, 109.4).deltas, { 6497: 71.8, 2724: 2.2 });
  assert.deepEqual(lastUpdate(events, 8).deltas, {});
});
test("endgame takes precedence over the overlapping teleop clock", () => {
  const phases = [
    { phase: "teleop", start_s: 31.1, end_s: 171.1 },
    { phase: "endgame", start_s: 141.1, end_s: 171.1 },
  ];
  assert.equal(phaseAt(phases, 30.8), undefined);
  assert.equal(phaseAt(phases, 141), "teleop");
  assert.equal(phaseAt(phases, 141.1), "endgame");
});
import { followerSync } from "./src/model.ts";
test("a decoder one frame behind can keep playing while it catches up", () => {
  const late = followerSync(0.1, true, 0.1);
  assert.equal(late.seek, false);
  assert.equal(late.visible, true);
  assert.ok(late.rate > 1);
  assert.ok(followerSync(-0.1, true, 0.1).rate < 1);
  assert.equal(followerSync(0.005, true, 0.1).rate, 1);
});
test("large jumps and paused scrubbing still reposition the annotated video", () => {
  assert.equal(followerSync(8, true, 0.1).seek, true);
  assert.equal(followerSync(0.2, true, 0.1).seek, false);
  assert.equal(followerSync(0.2, false, 0.1).seek, true);
});
import { trend, groups } from "./src/trends.ts";
const observation = (date, n) => ({
  event: { start_date: date },
  row: {
    n_counted: 2,
    total_points_per_match: n,
    mean_cycle_s: n,
    def_s_per_match: n,
  },
});
test("season changes are chronological and skip missing values", () => {
  const points = groups[0].fields[0];
  const rows = [
    observation("2026-05-01", 15),
    observation(null, 90),
    observation("2026-03-05", 10),
    observation("2026-06-01", null),
  ];
  assert.deepEqual(trend(rows, points), { status: "Improved", delta: 5 });
  assert.equal(trend(rows.slice(0, 1), points), null);
  assert.equal(trend([rows[0], rows[0]], points), null);
  assert.equal(
    trend(
      [
        ...rows,
        {
          event: { start_date: "2026-07-01" },
          row: { n_counted: 0, total_points_per_match: 99 },
        },
      ],
      points,
    ).delta,
    5,
  );
});
test("shorter cycles improve, less defensive time is descriptive", () => {
  const rows = [observation("2026-03-05", 15), observation("2026-04-05", 11)];
  assert.equal(trend(rows, groups[3].fields[3]).status, "Improved");
  assert.equal(trend(rows, groups[4].fields[0]).status, "Down");
  assert.equal(trend(rows, groups[0].fields[0]).status, "Declined");
});

import { classify, evidence } from "./src/position.ts";
const robot = {
  state: "visible",
  team_number: 6479,
  alliance: "blue",
  field_pos: [1, 2],
  confirmed: true,
};
const position = (robots) => classify({ robots }, "6479", "blue");
test("team identity and position evidence are independent", () => {
  assert.equal(position([robot]), "measured");
  assert.equal(position([{ ...robot, confirmed: false }]), "tentative");
  for (const state of ["coasting", "estimated"])
    assert.equal(position([{ ...robot, state }]), "estimated");
  for (const robots of [
    [],
    [robot, robot],
    [{ ...robot, field_pos: null }],
    [{ ...robot, field_pos: [NaN, 2] }],
    [{ ...robot, team_number: null }],
    [{ ...robot, alliance: "red" }],
    [{ ...robot, state: "empty" }],
  ])
    assert.equal(position(robots), "unknown");
});
test("a rostered robot can have no confirmed measurements and no evidence of absence", () => {
  const frames = [270, 276, 282, 288, 600, 606, 612].map((frame_num, i) => ({
    frame_num,
    robots:
      i === 0
        ? [{ ...robot, confirmed: false }]
        : i === 6
          ? [{ ...robot, state: "coasting" }]
          : [],
  }));
  const result = evidence(frames, 60, "6479", "blue");
  assert.deepEqual(result.counts, {
    measured: 0,
    tentative: 1,
    estimated: 1,
    unknown: 5,
  });
  assert.equal(result.best, undefined);
  assert.equal(result.gap.start, 276);
  assert.equal(result.gap.count, 3);
  assert.equal(result.gap.end, 294);
  assert.equal(result.spans.length, 4);
  assert.equal(result.tentative.start, 270);
});
test("legacy frames and malformed timing do not manufacture evidence", () => {
  const frames = [
    { frame_num: 1, robots: [robot] },
    { frame_num: 7, robots: [robot] },
  ];
  assert.equal(
    evidence(
      frames.map(({ frame_num }) => ({ frame_num })),
      60,
      "6479",
      "blue",
    ),
    null,
  );
  assert.equal(evidence(frames, 0, "6479", "blue"), null);
  assert.equal(evidence([...frames].reverse(), 60, "6479", "blue"), null);
  assert.equal(evidence(frames, 60, "6479", "blue").best.count, 2);
});

import { movementSummary } from "./src/trends.ts";
test("movement comparisons separate unsupported time from inactivity", () => {
  const field = groups.find((g) => g.key === "movement").fields.at(-1);
  assert.equal(field.key, "observed_frac");
  assert.equal(field.percent, true);
  const text = movementSummary(
    {
      observed_s: 0,
      measured_s: 0,
      tentative_s: 0.5,
      coasting_s: 2.1,
      estimated_s: 0,
      unknown_s: 157.4,
    },
    false,
  );
  assert.match(text, /Too little observed time/);
  assert.match(text, /0 s with usable speed/);
  assert.match(text, /2.1 s coasting/);
  assert.match(text, /157.4 s unknown/);
  assert.doesNotMatch(movementSummary({ observed_s: 120 }, true), /Too little/);
});

import { scorerProgress, trackingMessage } from "./src/model.ts";
test("show only phase-specific progress and distinguish polling from unchanged records", () => {
  const task = {
    phase: "Tracking pipeline",
    progress: 97,
    polled_at: 100,
    progress_seen: 95,
  };
  assert.equal(scorerProgress(task, 110), "Tracking pipeline · 97%");
  assert.equal(
    scorerProgress(
      { ...task, phase: "Reader startup reported", progress: 55 },
      111,
    ),
    "Reader startup reported",
  );
  assert.match(scorerProgress(task, 151), /Update delayed/);
  assert.match(
    scorerProgress({ ...task, poll_failed: true }, 110),
    /Update delayed/,
  );
  assert.match(
    scorerProgress({ ...task, polled_at: 199 }, 200),
    /unchanged for 1:45/,
  );
  assert.equal(
    scorerProgress({ progress: 55 }, 110),
    "Processing · stage unavailable",
  );
  assert.equal(
    scorerProgress({ ...task, phase: "Transferring replay" }, 200),
    "Transferring replay",
  );
  assert.equal(
    trackingMessage(
      "Starting local Gemma 4 FRC Judge for bumper & lineup reads…",
    ),
    false,
  );
  assert.equal(
    trackingMessage("[SAM 3] View 'main': tracking frame 90/100..."),
    true,
  );
});
