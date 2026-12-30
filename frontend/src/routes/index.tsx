import { ProcessVideo } from "../Cloud";
import { EventPicker } from "../EventPicker";
import { TopBar, useSidebar } from "../TopBar";
import { createFileRoute } from "@tanstack/react-router";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import {
  Alert,
  CopyButton,
  Button,
  TextInput,
  Select,
  Loader,
  SegmentedControl,
  FileButton,
} from "@mantine/core";
import {
  IconLink,
  IconSearch,
  IconBrandYoutube,
  IconCircleCheckFilled,
  IconUpload,
  IconVideo,
  IconExternalLink,
} from "@tabler/icons-react";
import { useState, useEffect } from "react";
import {
  api,
  rendering,
  videoNotice,
  type Competition,
  type Match,
  type Replay,
} from "../model";
import { Review } from "../Review";
export const Route = createFileRoute("/")({
  component: Studio,
  validateSearch: (s: Record<string, unknown>) => ({
    match: s.match ? String(s.match) : undefined,
    team: s.team ? String(s.team) : undefined,
    replay: s.replay ? String(s.replay) : undefined,
  }),
});
function Studio() {
  const client = useQueryClient(),
    nav = Route.useNavigate(),
    search = Route.useSearch();
  const [open, setOpen] = useState(false),
    [term, setTerm] = useState(""),
    [filter, setFilter] = useState("All"),
    [key, setKey] = useState("");
  const [collapsed, collapse] = useSidebar();
  const current = useQuery({
    queryKey: ["event"],
    queryFn: async () => {
      const r = await fetch("/api/event/current");
      if (r.status === 404) return null;
      if (!r.ok) throw Error("Could not reach scorer");
      return (await r.json()) as Competition;
    },
  });
  const replays = useQuery({
    queryKey: ["replays"],
    queryFn: () => api<Replay[]>("/api/replays"),
    refetchInterval: (q) => (q.state.data?.some(rendering) ? 5000 : false),
  });
  const active = useQuery({
    queryKey: ["job"],
    queryFn: () => api<{ job_id: string | null }>("/api/job/active"),
    refetchInterval: 10000,
  });
  const load = useMutation({
    mutationFn: (url: string) =>
      api("/api/event/load", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url }),
      }),
    onSuccess: async () => {
      await client.invalidateQueries({ queryKey: ["event"] });
      setOpen(false);
      setTerm("");
      setFilter("All");
      setKey("");
      const loaded = client.getQueryData<Competition>(["event"]);
      if (loaded?.event_key !== search.match?.split("_")[0])
        nav({
          search: { match: undefined, team: undefined, replay: undefined },
        });
    },
  });
  const requested = search.match?.split("_")[0];
  const archived =
    !!requested && requested !== current.data?.event_key && !current.isPending;
  const saved = useQuery({
    queryKey: ["saved", requested],
    enabled: archived,
    queryFn: () =>
      api<Competition>("/api/event/saved/" + encodeURIComponent(requested!)),
  });
  const event = archived ? saved.data : current.data;
  const ready = (m: Match) =>
    replays.data?.find((r) => r.match_key === m.key && r.status === "complete");
  const matches = event?.matches || [];
  const list = matches.filter(
    (m) =>
      (filter === "All" || (filter === "Processed" ? ready(m) : !ready(m))) &&
      [m.label, m.key, ...m.blue_teams, ...m.red_teams]
        .join(" ")
        .toLowerCase()
        .includes(term.trim().toLowerCase()),
  );
  const m = search.match
    ? matches.find((m) => m.key === search.match)
    : matches.find(ready) || matches[0];
  useEffect(() => {
    document
      .querySelector('.list [aria-current="true"]')
      ?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [m?.key]);
  useEffect(() => {
    if (m && !search.match && !replays.isPending)
      nav({
        search: { match: m.key, team: undefined, replay: undefined },
        replace: true,
      });
  }, [m?.key, search.match, replays.isPending]);
  const versions = (replays.data ?? []).filter(
    (r) => r.match_key === m?.key && r.status === "complete",
  );
  const sources = useQuery({
    queryKey: ["review-source", event?.event_key, versions.map((v) => v.id)],
    enabled: !!event && versions.length > 1,
    queryFn: async () => {
      const response = await api<{
        sources: { match_key: string; replay_id: string }[];
      }>("/api/scouting/" + event!.event_key + "/metrics");
      return (
        response.sources.find((r) => r.match_key === m?.key)?.replay_id ?? null
      );
    },
  });
  const chosen = search.replay ?? sources.data;
  const replay = chosen ? versions.find((r) => r.id === chosen) : versions[0];
  const process = useMutation({
    mutationFn: async (file?: File) => {
      if (!m || archived) throw Error("Select an active match");
      if ((await api<{ job_id: string | null }>("/api/job/active")).job_id)
        throw Error("A job is already running. Open the scorer to follow it.");
      const body = new FormData();
      body.set("match_key", m.key);
      if (file) body.set("video_file", file);
      else if (m.video_key) body.set("youtube_url", youtube(m));
      else throw Error("No recording available");
      const job = await api<{ job_id: string }>("/api/infer", {
        method: "POST",
        body,
      });
      if (!job.job_id) throw Error("Job did not start");
      window.location.assign("/analyze?match=" + encodeURIComponent(m.key));
    },
  });
  const busy = process.isPending || load.isPending;
  return (
    <>
      <TopBar
        collapsed={collapsed}
        collapse={collapse}
        busy={busy}
        onEvent={() => setOpen(true)}
        event={event && event.event_name + " · " + event.event_key.slice(0, 4)}
        scoutLink={
          event
            ? "/scouting?" +
              new URLSearchParams({
                event: event.event_key,
                ...(search.team ? { team: search.team } : {}),
              })
            : "/scouting"
        }
      />
      <EventPicker
        opened={open || (current.data === null && !requested)}
        required={current.data === null && !requested}
        eventKey={key || event?.event_key}
        onClose={() => setOpen(false)}
        onLoaded={() => {
          setOpen(false);
          setKey("");
          setTerm("");
          setFilter("All");
          nav({
            search: { match: undefined, team: undefined, replay: undefined },
          });
        }}
      />
      {load.error && <Alert color="red">{load.error.message}</Alert>}
      {archived && saved.error ? (
        <Alert color="red">
          This match is unavailable on this scorer.{" "}
          <button
            onClick={() => {
              setKey(requested);
              setOpen(true);
            }}
          >
            Load event
          </button>
        </Alert>
      ) : current.error ? (
        <Alert color="red">{current.error.message}</Alert>
      ) : !event ? (
        <Loader m="xl" />
      ) : (
        <div className={collapsed ? "shell closed" : "shell"}>
          <aside id="matchList">
            <div className="tools">
              <div className="line">
                <h2>Matches</h2>
                <small>
                  {list.length} of {matches.length}
                </small>
              </div>
              <TextInput
                placeholder="Match or team"
                leftSection={<IconSearch size={17} />}
                value={term}
                onChange={(e) => setTerm(e.target.value)}
              />
              <SegmentedControl
                fullWidth
                size="xs"
                data={["All", "Processed", "Pending"]}
                value={filter}
                onChange={setFilter}
              />
            </div>
            <div className="list">
              {list.map((x) => (
                <article
                  key={x.key}
                  className="match-card"
                  aria-current={m === x}
                  inert={busy}
                >
                  <div className="line">
                    <a
                      className="open-match"
                      aria-label={"Open " + x.label}
                      href={"/?" + new URLSearchParams({ match: x.key })}
                      onClick={(e) => {
                        if (
                          e.metaKey ||
                          e.ctrlKey ||
                          e.shiftKey ||
                          e.altKey ||
                          e.button !== 0
                        )
                          return;
                        e.preventDefault();
                        process.reset();
                        nav({
                          search: {
                            match: x.key,
                            team: undefined,
                            replay: undefined,
                          },
                        });
                      }}
                    >
                      <b>{x.label}</b>
                    </a>
                    {ready(x) ? (
                      <IconCircleCheckFilled
                        aria-label="Processed"
                        style={{ color: "var(--accent)" }}
                      />
                    ) : x.video_key ? (
                      <IconBrandYoutube aria-label="Video available" />
                    ) : null}
                  </div>
                  {(["red", "blue"] as const).map((c) => (
                    <div className={"row " + c} key={c}>
                      <span className="team-links">
                        {(c === "red" ? x.red_teams : x.blue_teams).map((t) => (
                          <a
                            key={t}
                            href={
                              "/scouting?" +
                              new URLSearchParams({
                                event: event.event_key,
                                team: t,
                              })
                            }
                            title={"Scout team " + t}
                            aria-label={"Scout team " + t}
                          >
                            {t}
                          </a>
                        ))}
                      </span>
                      <strong>
                        {x[(c + "_score") as "red_score" | "blue_score"] ?? "—"}
                      </strong>
                    </div>
                  ))}
                </article>
              ))}
              {!list.length && <p>No matching results</p>}
            </div>
          </aside>
          <main>
            {replays.isError && (
              <Alert color="red">Could not load replays.</Alert>
            )}
            {!m ? (
              <p>Match unavailable. Choose another match from the list.</p>
            ) : (
              <>
                <div className="line heading">
                  <div>
                    <small>
                      {event.event_name} &nbsp;/&nbsp;{" "}
                      {event.event_key.slice(0, 4)}
                    </small>
                    <h1>
                      {m.label.replace("Quals ", "Qualification ")}{" "}
                      {replay && <em>Processed</em>}
                    </h1>
                  </div>
                  <div className="buttons">
                    <CopyButton
                      value={
                        new URL(
                          "/?" +
                            new URLSearchParams({
                              match: m.key,
                              ...(search.replay
                                ? { replay: search.replay }
                                : {}),
                              ...(search.team ? { team: search.team } : {}),
                            }),
                          window.location.origin,
                        ).href
                      }
                    >
                      {({ copied, copy }) => (
                        <Button
                          variant="default"
                          leftSection={<IconLink />}
                          onClick={copy}
                          title="Recipients need access to this scorer"
                        >
                          {copied ? "Copied" : "Copy link"}
                        </Button>
                      )}
                    </CopyButton>
                    {m.video_key && (
                      <Button
                        component="a"
                        href={youtube(m)}
                        target="_blank"
                        rel="noopener"
                        color="gray"
                        variant="default"
                        leftSection={<IconBrandYoutube color="#dc3838" />}
                      >
                        Watch on YouTube
                      </Button>
                    )}
                    {active.data?.job_id ? (
                      <Button component="a" href="/analyze">
                        Running job
                      </Button>
                    ) : archived ? (
                      <Button
                        loading={load.isPending}
                        onClick={() => load.mutate(event.event_key)}
                      >
                        Activate event
                      </Button>
                    ) : m.video_key ? (
                      <ProcessVideo
                        matches={matches}
                        m={m}
                        loading={process.isPending}
                        disabled={busy || replays.isPending}
                        local={() => process.mutate(undefined)}
                      />
                    ) : (
                      <FileButton
                        onChange={(f) => f && process.mutate(f)}
                        accept="video/*"
                      >
                        {(props) => (
                          <Button
                            {...props}
                            loading={process.isPending}
                            leftSection={<IconUpload />}
                          >
                            Upload video
                          </Button>
                        )}
                      </FileButton>
                    )}
                  </div>
                </div>
                {process.error && (
                  <Alert color="red">
                    {process.error.message}{" "}
                    <a href={"/analyze?match=" + m.key}>Try manual setup</a>
                  </Alert>
                )}
                {process.isPending && (
                  <Alert>
                    Preparing video on this scorer. Keep this tab open.
                  </Alert>
                )}
                {versions.length > 1 && (
                  <Select
                    label="Replay"
                    mb="md"
                    value={replay?.id ?? null}
                    allowDeselect={false}
                    data={versions.map((r, i) => ({
                      value: r.id,
                      label:
                        (r.id === sources.data ? "Scouting · " : "") +
                        (i === 0 ? "Newest · " : "") +
                        r.id,
                    }))}
                    onChange={(id) =>
                      nav({
                        search: {
                          ...search,
                          match: m.key,
                          replay: id ?? undefined,
                        },
                      })
                    }
                  />
                )}
                {replays.isPending ||
                (versions.length > 1 && sources.isPending) ? (
                  <Loader />
                ) : chosen && !replay ? (
                  <Alert>
                    Requested replay is unavailable.{" "}
                    <a href={"/?match=" + m.key}>Open the match</a>
                  </Alert>
                ) : replay && sources.data && sources.data !== replay.id ? (
                  <>
                    <Alert>
                      Scouting grades and timing belong to a different run.{" "}
                      <a href={"/?match=" + m.key}>Open scouting replay</a>
                    </Alert>
                    {videoNotice(replay) ? (
                      <Alert>{videoNotice(replay)}</Alert>
                    ) : (
                      <video
                        controls
                        src={replay.video_url}
                        style={{ width: "100%" }}
                      />
                    )}
                  </>
                ) : replay ? (
                  <Review
                    key={replay.id}
                    event={event}
                    m={m}
                    replay={replay}
                    team={search.team}
                    choose={(team) =>
                      nav({
                        search: { ...search, match: m.key, team },
                        replace: true,
                        resetScroll: false,
                      })
                    }
                  />
                ) : (
                  <section className="empty">
                    <IconVideo size={42} />
                    <h2>
                      {m.video_key ? "Broadcast ready" : "No broadcast listed"}
                    </h2>
                    <p>
                      {m.video_key
                        ? "Process the YouTube recording from The Blue Alliance on this scorer. No upload needed."
                        : "Upload a recording to start analysis."}
                    </p>
                    {(["red", "blue"] as const).map((c) => (
                      <p key={c} className={c}>
                        {(c === "red" ? m.red_teams : m.blue_teams).join(" · ")}{" "}
                        &nbsp;{" "}
                        <strong>
                          {c === "red" ? m.red_score : m.blue_score}
                        </strong>
                      </p>
                    ))}
                    <a href={"/analyze?match=" + m.key}>
                      Manual setup & upload <IconExternalLink size={14} />
                    </a>
                  </section>
                )}
              </>
            )}
          </main>
        </div>
      )}
    </>
  );
}
function youtube(m: Match) {
  return "https://www.youtube.com/watch?v=" + encodeURIComponent(m.video_key!);
}
