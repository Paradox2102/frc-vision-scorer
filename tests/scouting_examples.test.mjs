import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const guide = readFileSync(join(root, "docs/scouting-export/README.md"), "utf8")
  .replaceAll("\r\n", "\n");

function run(script, ...args) {
  return execFileSync(process.execPath, [`docs/scouting-export/${script}.cjs`, ...args],
    { cwd: root, encoding: "utf8" }).trimEnd();
}

for (const script of ["list-teams", "path-distance"]) {
  test(`${script} matches the output in the import guide`, () => {
    const command = `node docs/scouting-export/${script}.cjs\n`;
    const example = guide.split(command)[1]?.match(/^```\s+```text\n([\s\S]*?)\n```/);
    assert.ok(example, `Missing command or output for ${script}`);
    assert.equal(run(script), example[1]);
  });
}

function exportFile(t, matches) {
  const dir = mkdtempSync(join(tmpdir(), "scouting-"));
  t.after(() => rmSync(dir, { recursive: true }));
  const file = join(dir, "event.json");
  writeFileSync(file, JSON.stringify({ matches }));
  return file;
}

test("lineups retain missing paths and unknown alliances across matches", (t) => {
  const file = exportFile(t, [
    { match_key: "qm1", robots: [
      { team_number: 1, alliance: null, alliance_position: null },
      { team_number: 2, alliance: "red", alliance_position: 2, path: { n_points: 5, t: [] } },
    ] },
    { match_key: "qm2", robots: [
      { team_number: 3, alliance: "blue", alliance_position: 1, path: { n_points: 0, t: [0] } },
    ] },
  ]);
  assert.equal(run("list-teams", file), [
    "qm1",
    "Unknown ? | Team 1 | No path recorded",
    "Red 2 | Team 2 | No path recorded",
    "qm2",
    "Blue 1 | Team 3 | Path recorded",
  ].join("\n"));
});

test("distance counts connected steps and distinguishes missing data from rest", (t) => {
  const file = exportFile(t, [{ match_key: "qm1", robots: [
    { team_number: 1, path: {
      t: [0, 1, 1.1, 3, 4], x: [0, 3, 10, 11, 11], y: [0, 4, 4, 4, 6],
      segments: [[0, 1], [2, 4]],
    } },
    { team_number: 2, path: { t: [0, 1], x: [2, 2], y: [3, 3], segments: [[0, 1]] } },
    { team_number: 3, path: { t: [0], x: [1], y: [2], segments: [[0, 0]] } },
    { team_number: 4 },
  ] }]);
  assert.equal(run("path-distance", file), [
    "qm1",
    "Team 1 | 7.00 m",
    "Team 2 | 0.00 m",
    "Team 3 | No connected points",
    "Team 4 | No path recorded",
  ].join("\n"));
});
