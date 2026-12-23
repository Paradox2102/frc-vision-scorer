const { matches } = require("./example-match.json");

for (const match of matches) {
  console.log(match.match_key);
  for (const robot of match.robots ?? []) {
    const alliance = robot.alliance === "red" ? "Red" : "Blue";
    const station = robot.alliance_position ?? "?";
    const status = robot.path?.t?.length ? "Path recorded" : "No path recorded";
    console.log(`${alliance} ${station} | Team ${robot.team_number} | ${status}`);
  }
}
