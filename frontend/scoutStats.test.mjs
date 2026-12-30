import test from "node:test";
import assert from "node:assert/strict";
import { groups, value } from "./src/trends.ts";
import {
  axisLimit,
  matchValue,
  qualificationSplit,
  samples,
  summary,
  zones,
} from "./src/scoutStats.ts";

const measure = (key) =>
  groups.flatMap((g) => g.fields).find((f) => f.key === key);
test("match spread keeps zeros, skips missing or excluded data and uses the saved event statistic", () => {
  const speed = measure("avg_speed_mps");
  const row = {
    avg_speed_mps: 1.71,
    matches: [
      { avg_speed_mps: 0, counted: true },
      { avg_speed_mps: 1, counted: false },
      { avg_speed_mps: 2, counted: true },
      { avg_speed_mps: null },
      { avg_speed_mps: NaN },
    ],
  };
  assert.deepEqual(
    samples(row, speed).map((o) => o.n),
    [0, 2],
  );
  assert.equal(value(row, speed), 1.71);
  assert.equal(
    matchValue(
      { observed_frac: 0.25, counted: false },
      measure("observed_frac"),
    ),
    25,
  );
  assert.equal(
    matchValue({ alliance_share: 0.15 }, measure("alliance_score_share")),
    15,
  );
  assert.equal(
    matchValue(
      { total_points: 117, shots_counted: 98 },
      measure("total_points_per_match"),
    ),
    117,
  );
  assert.equal(
    matchValue(
      { total_points: 117, shots_counted: 98 },
      measure("shots_counted_per_match"),
    ),
    98,
  );
  assert.deepEqual(samples({ n_mentions: 3 }, measure("n_mentions")), []);
});
test("box plots interpolate the middle half from two measurements onward", () => {
  assert.equal(summary([]), null);
  assert.deepEqual(summary([7]), {
    min: 7,
    max: 7,
    q1: null,
    q3: null,
    median: 7,
  });
  assert.deepEqual(summary([1, 5]), {
    min: 1,
    q1: 2,
    median: 3,
    q3: 4,
    max: 5,
  });
  const small = summary([293.7, 247, 433.5]);
  assert.equal(small.median, 293.7);
  assert.equal(small.q1, 270.35);
  assert.equal(small.q3, 363.6);
  assert.equal(summary([5, 1, 2]).q3, 3.5);
  assert.deepEqual(summary([12, 0, 8, 4]), {
    min: 0,
    max: 12,
    q1: 3,
    median: 6,
    q3: 9,
  });
  assert.equal(axisLimit(98, true), 100);
  assert.ok(axisLimit(0) > 0 && axisLimit(227) >= 227);
});
test("cycle times and defense shares have explicit denominators", () => {
  const row = {
    cycle_return_times: [3, 18, 6, null],
    def_s: 19,
    teleop_tracked_s: 76,
  };
  assert.equal(matchValue(row, measure("mean_cycle_s")), 9);
  assert.equal(matchValue(row, measure("median_cycle_s")), 6);
  assert.equal(matchValue(row, measure("def_share")), 25);
  assert.equal(
    matchValue({ def_s: 0, teleop_tracked_s: 0 }, measure("def_share")),
    null,
  );
  assert.equal(
    matchValue({ cycle_return_times: [] }, measure("mean_cycle_s")),
    null,
  );
});
test("qualification comparisons ignore playoffs, gaps and the unmatched middle game", () => {
  const matches = [7, 6, 5, 4, 3, 2, 1].map((i) => ({
    comp_level: "qm",
    match_number: i,
    total_points: i === 4 ? 90 : i,
  }));
  assert.equal(qualificationSplit(matches.slice(2)), null);
  assert.deepEqual(
    qualificationSplit([
      ...matches,
      { comp_level: "sf", match_number: 1, total_points: 190 },
      { comp_level: "qm", match_number: 8, total_points: null },
    ]),
    { first: 2, last: 6, size: 3 },
  );
});
test("zone times follow phase selection and never count an entire tracking gap", () => {
  const track = {
    period: 1,
    auto: 2,
    endgame: 8,
    segments: [
      [0, 1],
      [2, 4],
    ],
    points: [
      [0, 0.1, 0.5],
      [0.5, 0.23, 0.4],
      [4, 0.25, 0.2],
      [8, 0.8, 0.4],
      [9, 1.2, 0.7],
    ],
  };
  assert.deepEqual(zones([track], "All phases", 0.24), [1.5, 1, 1]);
  assert.deepEqual(zones([track], "Teleop", 0.24), [0, 1, 0]);
  assert.deepEqual(zones([track], "Endgame", 0.24), [0, 0, 1]);
});
