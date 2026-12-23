const { readFileSync } = require("node:fs");
const { matches } = process.argv[2]
  ? JSON.parse(readFileSync(process.argv[2], "utf8"))
  : require("./example-match.json");

function recordedDistance(path) {
  if (!path?.t?.length) return "No path recorded";
  const { t, x, y, segments } = path;
  let metres = 0;
  let steps = 0;
  for (const [first, last] of segments) {
    // Segment endpoints are inclusive. Never join two separate tracks.
    for (let i = first + 1; i <= last && i < t.length; i++) {
      const dt = t[i] - t[i - 1];
      // The shortened example can also have a time gap inside a segment.
      if (dt <= 0 || dt > 1) continue;
      metres += Math.hypot(x[i] - x[i - 1], y[i] - y[i - 1]);
      steps++;
    }
  }
  return steps ? `${metres.toFixed(2)} m` : "No connected points";
}

for (const match of matches) {
  console.log(match.match_key);
  for (const robot of match.robots ?? []) {
    console.log(`Team ${robot.team_number} | ${recordedDistance(robot.path)}`);
  }
}
