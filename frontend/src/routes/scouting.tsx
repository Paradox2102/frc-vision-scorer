import {
  MatchSpread,
  CompareTeams,
  EventProfile,
  MatchBars,
} from "../ScoutCharts";
import { EventPicker } from "../EventPicker";
import { FieldViews } from "../FieldViews";
import { TeamProfile } from "../TeamProfile";
import { createFileRoute } from "@tanstack/react-router";
import { useQuery, useQueries } from "@tanstack/react-query";
import { useState, useEffect } from "react";
import {
  Alert,
  Button,
  CopyButton,
  Loader,
  SegmentedControl,
  Select,
  TextInput,
} from "@mantine/core";
import {
  IconSearch,
  IconLink,
  IconArrowUpRight,
  IconChevronDown,
  IconChartBar,
} from "@tabler/icons-react";
import { TopBar, useSidebar } from "../TopBar";
import { api, type Competition, type Report } from "../model";
import {
  groups,
  trend,
  value,
  type MetricRow,
  type EventInfo,
  type Observation,
  type Measure,
} from "../trends";

export const Route = createFileRoute("/scouting")({
  component: Scouts,
  validateSearch: (s: Record<string, unknown>) => ({
    event: s.event ? String(s.event) : undefined,
    team: s.team ? String(s.team) : undefined,
    view:
      s.view === "compare" ||
      s.view === "table" ||
      s.view === "team" ||
      s.view === "spread"
        ? s.view
        : undefined,
    versus:
      typeof s.versus === "string" || typeof s.versus === "number"
        ? String(s.versus)
        : undefined,
    scope: s.scope === "season" ? "season" : undefined,
    measure: s.measure ? String(s.measure) : undefined,
    metric: s.metric ? String(s.metric) : undefined,
  }),
});
type Team = { team_number: number; n_matches: number };
type Envelope = {
  teams: Record<string, MetricRow>;
  sources?: { match_key: string; clock_periods?: string[] }[];
  skipped?: { match_key: string; reason: string }[];
};

function MatchCoverage({
  event,
  metric,
}: {
  event: EventInfo;
  metric?: Envelope;
}) {
  // Reuse the same saved schedule as the field views, including for shared URLs
  // where the active scorer may be set to a different event.
  const schedule = useQuery({
    queryKey: ["saved", event.event_key],
    queryFn: () =>
      api<Competition>(
        "/api/event/saved/" + encodeURIComponent(event.event_key),
      ),
    retry: false,
  });
  if (!metric?.sources || !schedule.data?.matches.length) return null;
  const scheduled = new Map(
    schedule.data.matches.map((m) => [m.key, m.label || m.key]),
  );
  const loaded = new Set(metric.sources.map((m) => m.match_key));
  const skipped = new Map(metric.skipped?.map((m) => [m.match_key, m.reason]));
  const missing = [...scheduled.keys()].filter(
    (key) => !loaded.has(key) && !skipped.has(key),
  );
  const count = [...scheduled.keys()].filter((key) => loaded.has(key)).length;
  const extra = loaded.size - count;
  const partial = metric.sources.filter((m) => m.clock_periods?.length === 1);
  return (
    <details className="match-coverage">
      <summary>
        {count} of {scheduled.size} scheduled{" "}
        {scheduled.size === 1 ? "match" : "matches"}{" "}
        {count === 1 ? "has" : "have"} scouting data
      </summary>
      <div>
        {missing.length > 0 && (
          <p>
            <b>No completed replay</b> ·{" "}
            {missing.map((key) => scheduled.get(key)).join(", ")}
          </p>
        )}
        {[...skipped].map(([key, reason]) => (
          <p key={key}>
            <b>{scheduled.get(key) || key}</b> · Replay skipped (
            {reason === "no match clock (summary.periods)"
              ? "no match clock"
              : reason}
            )
          </p>
        ))}
        {partial.map(({ match_key, clock_periods }) => (
          <p key={match_key}>
            <b>{scheduled.get(match_key) || match_key}</b> · Only the{" "}
            {clock_periods?.[0] === "auto" ? "autonomous" : "teleop"} clock was
            detected
          </p>
        ))}
        {extra > 0 && (
          <p>
            {extra} additional {extra === 1 ? "match is" : "matches are"}{" "}
            outside the saved schedule.
          </p>
        )}
        <p>
          Each match counts once, even after a rerun. A team's chart only
          includes matches with a measurement for the selected statistic.
        </p>
      </div>
    </details>
  );
}
function number(n: number | null, suffix = "") {
  return n == null
    ? "—"
    : Number(n.toFixed(2)).toLocaleString("en-US") + suffix;
}
function Scouts() {
  const search = Route.useSearch(),
    nav = Route.useNavigate();
  const [collapsed, collapse] = useSidebar();
  const [open, setOpen] = useState(false),
    [term, setTerm] = useState(""),
    [sort, setSort] = useState(""),
    [descending, desc] = useState(true);
  const events = useQuery({
    queryKey: ["events"],
    queryFn: () => api<EventInfo[]>("/api/scouting/events"),
  });
  const current = useQuery({
    queryKey: ["event"],
    queryFn: async () => {
      const r = await fetch("/api/event/current");
      if (r.status === 404) return null;
      if (!r.ok) throw Error("Could not load current event");
      return (await r.json()) as Competition;
    },
  });
  const eventKey =
    search.event || current.data?.event_key || events.data?.[0]?.event_key;
  const ev = events.data?.find((e) => e.event_key === eventKey);
  const saved = useQuery({
    queryKey: ["saved", eventKey],
    enabled: !!ev && current.data?.event_key !== eventKey,
    queryFn: () =>
      api<Competition>("/api/event/saved/" + encodeURIComponent(eventKey!)),
    retry: false,
  });
  const base = "/api/scouting/" + encodeURIComponent(eventKey || "");
  const roster = useQuery({
    queryKey: ["teams", eventKey],
    enabled: !!ev,
    queryFn: () => api<{ teams: Team[] }>(base + "/teams"),
  });
  const available = groups.filter((g) =>
    ev?.metrics.some((m) => m.key === g.key),
  );
  const group =
    available.find((g) => g.label === search.metric) ||
    available[0] ||
    groups[0];
  const metric = useQuery({
    queryKey: ["comparison", eventKey, group.key],
    enabled: !!ev && available.length > 0,
    queryFn: () => api<Envelope>(base + "/metric/" + group.key),
  });
  const teams = roster.data?.teams || [];
  const id = (t: Team) => String(t.team_number);
  const team =
    search.team && /^\d+$/.test(search.team)
      ? search.team
      : teams.length
        ? id(teams[0])
        : "";
  const lineup =
    current.data?.event_key === eventKey
      ? current.data?.matches.filter(
          (m) => m.red_teams.includes(team) || m.blue_teams.includes(team),
        ) || []
      : [];
  const unprocessed =
    team && !roster.isPending && !teams.some((t) => id(t) === team);
  const season = search.scope === "season";
  const rows = metric.data?.teams || {};
  const data = rows[team];
  const name = (t: string) =>
    current.data?.event_key === eventKey
      ? current.data?.teams?.[t]?.name
      : saved.data?.teams?.[t]?.name;
  const allIds = teams.map(id);
  const others = [...new Set(search.versus?.split(",") || [])]
    .filter((t) => t !== team && allIds.includes(t))
    .slice(0, 3);
  const focus =
    group.fields.find((f) => f.key === search.measure) || group.fields[0];
  const spread = group.key !== "announcer";
  const view =
    search.view ||
    (search.event && search.team && !search.metric && !search.versus
      ? "team"
      : spread
        ? "spread"
        : "table");
  const profile = view === "team";
  const list = teams.filter((t) =>
    (id(t) + " " + (name(id(t)) || ""))
      .toLowerCase()
      .includes(term.trim().toLowerCase()),
  );
  const order = group.fields.find((f) => f.key === sort) || group.fields[0];
  const sorted = [...list].sort((a, b) => {
    const x = value(rows[id(a)], order),
      y = value(rows[id(b)], order);
    if (x === null || y === null)
      return Number(x === null) - Number(y === null);
    return (descending ? y - x : x - y) || a.team_number - b.team_number;
  });
  const set = (options: Partial<typeof search>) =>
    nav({
      search: { ...search, event: eventKey, team, view, ...options },
      resetScroll: false,
    });
  const selectTeam = (next: string, openProfile = false) => {
    const swap = others
      .map((t) => (t === next ? team : t))
      .filter((t) => t !== next && allIds.includes(t));
    set({
      team: next,
      view: openProfile ? "team" : view,
      versus: swap.join(",") || undefined,
    });
  };
  useEffect(() => {
    document.title = profile
      ? "Parallax · Team " + team
      : "Parallax · Scouting";
    document
      .querySelector("#teamList [aria-current=true]")
      ?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [team, roster.isPending, profile]);
  useEffect(() => {
    if (profile) document.querySelector("main.scout")?.scrollTo(0, 0);
  }, [team, profile]);
  const matchLink = (key: string) =>
    "/?" + new URLSearchParams({ match: key, team });
  const active = ev?.event_name || current.data?.event_name || eventKey;
  const classic =
    "/scouting/classic?" + new URLSearchParams({ event: eventKey || "", team });
  return (
    <>
      <TopBar
        scouting
        collapsed={collapsed}
        collapse={collapse}
        onEvent={() => setOpen(true)}
        event={active && active + " · " + eventKey?.slice(0, 4)}
        matchLink={
          current.data?.event_key === eventKey
            ? "/"
            : data?.matches && Array.isArray(data.matches) && data.matches[0]
              ? matchLink(data.matches[0].match_key)
              : "/"
        }
      />
      <EventPicker
        opened={open}
        eventKey={eventKey}
        onClose={() => setOpen(false)}
        onLoaded={(event) => {
          setOpen(false);
          setTerm("");
          setSort("");
          desc(true);
          set({
            event,
            team: undefined,
            view: undefined,
            scope: undefined,
            versus: undefined,
            metric: undefined,
            measure: undefined,
          });
        }}
      />
      {events.isPending || current.isPending ? (
        <Loader m="xl" />
      ) : events.error || roster.error ? (
        <Alert color="red">Could not load scouting data.</Alert>
      ) : !ev ? (
        <section className="empty">
          <h2>
            No processed matches for {team ? "Team " + team + " at " : ""}
            {active || "this event"}
          </h2>
          <Button mt="md" onClick={() => setOpen(true)}>
            Choose event
          </Button>
        </section>
      ) : (
        <div className={collapsed ? "shell closed" : "shell"}>
          <aside id="teamList">
            <div className="tools">
              <div className="line">
                <h2>Teams</h2>
                <small>
                  {list.length} of {teams.length}
                </small>
              </div>
              <TextInput
                leftSection={<IconSearch size={17} />}
                placeholder="Team number or name"
                value={term}
                onChange={(e) => setTerm(e.target.value)}
              />
            </div>
            <div className="list">
              {list.map((t) => (
                <button
                  key={id(t)}
                  aria-current={team === id(t)}
                  onClick={() => selectTeam(id(t), view !== "compare")}
                >
                  <div className="line">
                    <b>{id(t)}</b>
                    <small>
                      {t.n_matches} {t.n_matches === 1 ? "match" : "matches"}
                    </small>
                  </div>
                  <small>{name(id(t))}</small>
                </button>
              ))}
              {!list.length && !roster.isPending && <p>No matching teams</p>}
            </div>
          </aside>
          <main className="scout">
            <div className="line heading">
              <div>
                <small>
                  {ev.event_name} · {ev.year} / {ev.n_matches}{" "}
                  {ev.n_matches === 1
                    ? "match with a replay"
                    : "matches with replays"}
                </small>
                <h1>
                  {profile ? (
                    <>
                      <span className="team-number">{team}</span>{" "}
                      {name(team) || "Team profile"}
                    </>
                  ) : (
                    "Scouting"
                  )}
                </h1>
                {!profile && <MatchCoverage event={ev} metric={metric.data} />}
              </div>
              <div className="buttons">
                {team && (
                  <Button
                    onClick={() =>
                      set({
                        view: profile ? (spread ? "spread" : "table") : "team",
                      })
                    }
                  >
                    {profile ? "Event comparison" : "Team profile · " + team}
                  </Button>
                )}
                <CopyButton
                  value={
                    window.location.origin +
                    "/scouting?" +
                    new URLSearchParams({
                      event: ev.event_key,
                      team,
                      metric: group.label,
                      measure: profile
                        ? search.measure || "total_points_per_match"
                        : focus.key,
                      ...(season ? { scope: "season" } : {}),
                      view,
                      ...(others.length ? { versus: others.join(",") } : {}),
                    })
                  }
                >
                  {({ copy, copied }) => (
                    <Button
                      variant="default"
                      leftSection={<IconLink />}
                      onClick={copy}
                    >
                      {copied ? "Copied" : "Copy link"}
                    </Button>
                  )}
                </CopyButton>
                <Button
                  variant="default"
                  component="a"
                  href={classic}
                  rightSection={<IconArrowUpRight />}
                >
                  Classic scouting
                </Button>
              </div>
            </div>
            {available.length === 0 ? (
              <Alert>This season has no comparison metrics yet.</Alert>
            ) : (
              <>
                {!profile && (
                  <section
                    className={view === "spread" ? "board plot-board" : "board"}
                  >
                    <div className="line">
                      <h2>Event comparison</h2>
                      <SegmentedControl
                        size="xs"
                        aria-label="Event view"
                        value={view}
                        data={[
                          ...(spread
                            ? [{ value: "spread", label: "Box plot" }]
                            : []),
                          { value: "compare", label: "Compare teams" },
                          { value: "table", label: "Table" },
                        ]}
                        onChange={(v) => set({ view: v })}
                      />
                    </div>
                    <div className="scout-controls">
                      <Select
                        aria-label="Compare metric"
                        allowDeselect={false}
                        data={available.map((g) => g.label)}
                        value={group.label}
                        onChange={(v) => {
                          setSort("");
                          desc(true);
                          set({
                            metric: v || undefined,
                            measure: undefined,
                            view:
                              v === "Commentary" && view === "spread"
                                ? "table"
                                : view,
                          });
                        }}
                      />
                      {view === "spread" && (
                        <Select
                          aria-label="Chart measure"
                          allowDeselect={false}
                          data={group.fields.map((f) => ({
                            value: f.key,
                            label: f.label,
                          }))}
                          value={focus.key}
                          onChange={(v) => set({ measure: v || undefined })}
                        />
                      )}
                    </div>
                    {metric.error ? (
                      <Alert color="red">Metric unavailable</Alert>
                    ) : metric.isPending ? (
                      <p className="chart-loading" role="status">
                        <Loader size="sm" />
                        Loading {group.label.toLowerCase()} for {ev.n_matches}{" "}
                        {ev.n_matches === 1 ? "match" : "matches"}…
                      </p>
                    ) : view === "spread" ? (
                      <MatchSpread
                        followTeam={!!search.team}
                        key={ev.event_key + focus.key}
                        field={focus}
                        teams={list.map(id)}
                        rows={rows}
                        team={team}
                        name={name}
                        select={selectTeam}
                      />
                    ) : view === "compare" ? (
                      <CompareTeams
                        teams={allIds}
                        rows={rows}
                        team={team}
                        name={name}
                        select={selectTeam}
                        fields={group.fields}
                        others={others}
                        setOthers={(ids) =>
                          set({ versus: ids.join(",") || undefined })
                        }
                      />
                    ) : (
                      <div className="boardscroll">
                        <table>
                          <thead>
                            <tr>
                              <th>Team</th>
                              <th>Counted</th>
                              {group.fields.map((f) => (
                                <th
                                  key={f.key}
                                  aria-sort={
                                    order === f
                                      ? descending
                                        ? "descending"
                                        : "ascending"
                                      : "none"
                                  }
                                >
                                  <button
                                    onClick={() => {
                                      setSort(f.key);
                                      desc(order === f ? !descending : true);
                                    }}
                                  >
                                    {f.label}
                                    {order === f && (
                                      <IconChevronDown
                                        size={13}
                                        style={{
                                          transform: descending
                                            ? ""
                                            : "rotate(180deg)",
                                        }}
                                      />
                                    )}
                                  </button>
                                </th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {sorted.map((t) => {
                              const n = id(t),
                                row = rows[n];
                              return (
                                <tr
                                  key={n}
                                  aria-selected={team === n}
                                  onClick={() => selectTeam(n)}
                                >
                                  <td>
                                    <button>{n}</button>{" "}
                                    <small>{name(n)}</small>
                                  </td>
                                  <td>
                                    {row?.n_counted ?? "—"} / {t.n_matches}
                                  </td>
                                  {group.fields.map((f) => (
                                    <td key={f.key}>
                                      {number(
                                        value(row, f),
                                        f.percent ? "%" : "",
                                      )}
                                    </td>
                                  ))}
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    )}
                    {view === "table" && (
                      <small>
                        Counted matches / processed matches. Select a team in
                        the sidebar or table. Values are estimates.
                      </small>
                    )}
                  </section>
                )}
                {unprocessed && (
                  <section className="board">
                    <h2>
                      Team {team} {name(team)}
                    </h2>
                    <p>
                      No processed matches for this team at {ev.event_name}.
                    </p>
                    <div className="buttons">
                      {lineup.map((m) => (
                        <Button
                          key={m.key}
                          component="a"
                          variant="light"
                          size="xs"
                          href={matchLink(m.key)}
                        >
                          {m.label}
                        </Button>
                      ))}
                    </div>
                  </section>
                )}
                {team && (!unprocessed || season) && (
                  <Profile
                    key={ev.event_key + team}
                    profile={profile}
                    team={team}
                    name={name(team)}
                    event={ev}
                    events={events.data || []}
                    group={group}
                    data={data}
                    rows={rows}
                    season={season}
                    measure={search.measure}
                    setMeasure={(measure) =>
                      set({
                        measure,
                        metric:
                          available.find((g) =>
                            g.fields.some((f) => f.key === measure),
                          )?.label ?? group.label,
                      })
                    }
                    setSeason={(s) => set({ scope: s ? "season" : undefined })}
                    matchLink={matchLink}
                    classic={classic}
                  />
                )}
              </>
            )}
          </main>
        </div>
      )}
    </>
  );
}
function Profile({
  profile,
  team,
  name,
  event,
  events,
  group,
  data,
  rows,
  season,
  setSeason,
  measure,
  setMeasure,
  matchLink,
  classic,
}: {
  profile: boolean;
  team: string;
  name?: string;
  event: EventInfo;
  events: EventInfo[];
  group: (typeof groups)[number];
  data?: MetricRow;
  rows: Record<string, MetricRow>;
  season: boolean;
  setSeason: (s: boolean) => void;
  measure?: string;
  setMeasure: (s: string) => void;
  matchLink: (k: string) => string;
  classic: string;
}) {
  const others =
    season && !profile
      ? events.filter(
          (e) =>
            e.year === event.year &&
            e.event_key !== event.event_key &&
            e.metrics.some((m) => m.key === group.key),
        )
      : [];
  const related = useQueries({
    queries: others.map((e) => ({
      queryKey: ["detail", e.event_key, group.key, team],
      queryFn: () =>
        api<Envelope>(
          "/api/scouting/" +
            e.event_key +
            "/metric/" +
            group.key +
            "?team=" +
            team,
        ),
      retry: false,
    })),
  });
  const history: Observation[] = data ? [{ event, row: data }] : [];
  related.forEach((q, i) => {
    const row = q.data?.teams[team];
    if (row) history.push({ event: others[i], row });
  });
  history.sort((a, b) =>
    (a.event.start_date || "9999").localeCompare(b.event.start_date || "9999"),
  );
  const scoped = (
    season ? events.filter((e) => e.year === event.year) : [event]
  ).sort((a, b) =>
    (a.start_date || "9999").localeCompare(b.start_date || "9999"),
  );
  const reports = useQueries({
    queries: scoped.map((event) => ({
      queryKey: ["grades", event.event_key, team],
      queryFn: () =>
        api<Report[]>("/api/scouting/" + event.event_key + "/ratings/" + team),
    })),
  });
  const results = {
    data: reports.flatMap((q) => q.data || []),
    isPending: reports.some((q) => q.isPending),
    error: reports.every((q) => q.isError),
  };

  const focus = group.fields.find((f) => f.key === measure) || group.fields[0];
  return (
    <>
      {profile ? (
        <TeamProfile
          team={team}
          events={scoped}
          season={season}
          setSeason={setSeason}
          reports={results.data}
          matchLink={matchLink}
          measure={measure}
          choose={setMeasure}
        />
      ) : (
        <section className="board">
          <div className="line">
            <div>
              <h2>
                {team} {name && " · " + name}{" "}
                {data?.low_data && <em>Limited data</em>}
              </h2>
              <small>
                {group.label} ·{" "}
                {season ? event.year + " season" : event.event_name}
              </small>
            </div>
            <SegmentedControl
              size="xs"
              data={["Current event", "All events"]}
              value={season ? "All events" : "Current event"}
              onChange={(v) => setSeason(v === "All events")}
            />
          </div>
          {season ? (
            <>
              {related.some((q) => q.isPending) ? (
                <Loader m="md" />
              ) : (
                <>
                  {related.some((q) => q.isError) && (
                    <Alert color="orange">
                      Some events could not be loaded.
                    </Alert>
                  )}
                  <div className="line trendhead">
                    <b>
                      <IconChartBar size={17} /> Season trend
                    </b>
                    <Select
                      aria-label="Trend measure"
                      size="xs"
                      data={group.fields.map((f) => ({
                        label: f.label,
                        value: f.key,
                      }))}
                      value={focus.key}
                      allowDeselect={false}
                      onChange={(v) => setMeasure(v || "")}
                    />
                  </div>
                  {history.length > 1 && (
                    <div className="figures changes">
                      {group.fields.map((f) => {
                        const change = trend(history, f);
                        return (
                          <button
                            key={f.key}
                            aria-pressed={focus.key === f.key}
                            onClick={() => setMeasure(f.key)}
                          >
                            <small>{f.label}</small>
                            <strong>
                              {change
                                ? (change.delta > 0 ? "+" : "") +
                                  number(change.delta, f.percent ? " pp" : "")
                                : "—"}
                            </strong>
                            <small
                              data-direction={change?.status}
                              className="trendtext"
                            >
                              {change?.status || "Insufficient data"}
                            </small>
                          </button>
                        );
                      })}
                    </div>
                  )}
                  <Season rows={history} focus={focus} team={team} />
                  <small>
                    Includes processed events for this team in {event.year}.
                    Changes compare the earliest and latest dated events.
                    Missing values are excluded.
                  </small>
                </>
              )}
            </>
          ) : (
            <EventProfile
              team={team}
              rows={rows}
              fields={group.fields}
              focus={focus}
              choose={setMeasure}
            />
          )}
          {(!season || !related.some((q) => q.isPending)) && (
            <MatchBars history={history} focus={focus} matchLink={matchLink} />
          )}
        </section>
      )}
      <FieldViews team={team} events={scoped} matchLink={matchLink} />
      <section className="board" id="team-ratings">
        <div className="line">
          <h2>Match history · {season ? event.year : event.event_name}</h2>
          <a href={classic}>Review ratings & maps ↗</a>
        </div>
        {results.isPending ? (
          <Loader />
        ) : results.error ? (
          <Alert>Ratings unavailable</Alert>
        ) : (
          <div className="boardscroll">
            <table>
              <thead>
                <tr>
                  <th>Match</th>
                  <th>Alliance</th>
                  <th>Official R / B</th>
                  <th>Speed observed</th>
                  <th>Auto</th>
                  <th>Teleop</th>
                  <th>Endgame</th>
                  <th>Drive</th>
                  <th>Stability</th>
                  <th>Defense</th>
                </tr>
              </thead>
              <tbody>
                {results.data.map((r) => (
                  <tr key={r.replay}>
                    <td>
                      <a href={matchLink(r.match)}>
                        {season
                          ? r.match
                          : r.match.split("_").pop()?.toUpperCase()}{" "}
                        ↗
                      </a>
                    </td>
                    <td className={r.alliance}>{r.alliance}</td>
                    <td>{r.scores?.join(" / ") || "—"}</td>
                    <td>
                      {r.ratings.slice(0, 3).every((s) => s.evidence)
                        ? Math.round(
                            r.ratings
                              .slice(0, 3)
                              .reduce(
                                (sum, s) => sum + (s.evidence?.observed_s ?? 0),
                                0,
                              ),
                          ) + " s"
                        : "—"}
                    </td>
                    {r.ratings.slice(0, 3).map((s) => (
                      <td key={s.key} title={s.performance.reason}>
                        {grade(r, team, s, "performance")}
                      </td>
                    ))}
                    {(["drive", "stability", "defense"] as const).map((k) => (
                      <td key={k}>
                        {r.ratings
                          .slice(0, 3)
                          .map((s) => grade(r, team, s, k))
                          .join(" → ")}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <small>
          Ratings out of 5 in autonomous → teleop → endgame order. ? needs
          review · * local edit · — unrated. Phases with less than half their
          time observed are left unrated.
        </small>
      </section>
    </>
  );
}
function grade(
  r: Report,
  team: string,
  s: Report["ratings"][number],
  key: "performance" | "stability" | "drive" | "defense",
) {
  const id = s.key + "." + key;
  try {
    const edits = JSON.parse(
      localStorage.getItem("parallax.ratings.v1." + r.replay + "." + team) ||
        "{}",
    );
    if (Object.hasOwn(edits, id)) return (edits[id] ?? "—") + "*";
  } catch {}
  return (
    String(s[key].value ?? "—") +
    (s[key].confidence === "Needs review" ? "?" : "")
  );
}
function Season({
  rows,
  focus,
  team,
}: {
  rows: Observation[];
  focus: Measure;
  team: string;
}) {
  const change = trend(rows, focus);
  const max = Math.max(1, ...rows.map((r) => value(r.row, focus) || 0));
  return (
    <>
      {change ? (
        <p className="trendtext" data-direction={change.status}>
          {change.status} · {change.delta > 0 ? "+" : ""}
          {number(change.delta, focus.percent ? " percentage points" : "")}{" "}
          since the first observation
        </p>
      ) : (
        <p>Two dated events with this metric are needed to show a change.</p>
      )}
      {rows.map(({ event: e, row: r }) => {
        const n = value(r, focus);
        return (
          <div className="barline" key={e.event_key}>
            <a
              href={
                "/scouting?" +
                new URLSearchParams({
                  event: e.event_key,
                  team,
                  metric:
                    groups.find((g) => g.fields.includes(focus))?.label ||
                    "Scoring",
                  measure: focus.key,
                })
              }
            >
              {e.event_name}
              <small>
                {e.start_date || "Date unavailable"} · {r.n_counted ?? 0}{" "}
                counted
              </small>
            </a>
            <div>
              <i style={{ width: ((n || 0) / max) * 100 + "%" }} />
            </div>
            <b>{number(n, focus.percent ? "%" : "")}</b>
          </div>
        );
      })}
    </>
  );
}
