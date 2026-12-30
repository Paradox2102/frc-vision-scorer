"""HTTP API for the scouting metrics (``/api/scouting``) — feeds web/static/scouting.html.

  GET /api/scouting/events                      events with complete replays + their metrics
  GET /api/scouting/events/{year}               Blue Alliance event directory for a season
  GET /api/scouting/{event}/metrics             applicable metrics + the replay per match used
  GET /api/scouting/{event}/teams               teams seen (lineup or label) + match counts
  GET /api/scouting/{event}/metric/{key}        one metric envelope (?team=N, ?<param>=v,
                                                ?exclude_dead=1: leave out each team's
                                                dead-robot matches, see registry.run_metric)
  GET /api/scouting/{event}/export              every applicable metric + per-match video
                                                timeline + every robot's whole-match path
                                                (?paths=false drops the paths; format:
                                                docs/scouting-export/README.md)
  GET /api/scouting/{event}/match/{match_key}   one match: lineup, timeline, robot paths,
                                                unidentified tracks + the camera
                                                calibrations it used (?team=N for one robot)
  GET /api/scouting/{event}/fuel/{match_key}/playback
                                                floor-fuel playback for one match: density
                                                frames, clusters, pieces, robots, pickups
  GET /api/scouting/field-image/{year}[/meta]   AdvantageScope field2d jpg + its corner pixels
  GET  /api/scouting/roborecon/status           RoboRecon connection/auth check (no token echoed)
  POST /api/scouting/{event}/push-roborecon     push metric envelopes to RoboRecon
                                                (?metrics=auto_paths,... ; default all)

Everything blocking (sqlite, meta.json parsing, metric compute) runs in a worker
thread. Event loading is cached by registry on the replay-set fingerprint, so the
page's several calls for one event parse the replays once.
"""
from __future__ import annotations

import asyncio
import sqlite3
import threading
from datetime import datetime, timezone
from functools import lru_cache
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response

from web.scouting import export, geometry, loader, registry, timeline

router = APIRouter(prefix="/api/scouting", tags=["scouting"])

# Tests point this at a scratch sqlite file; None = the app's DB.
DB_PATH = None


def _db():
    return DB_PATH or loader.default_db_path()


def _year(event_key: str) -> int:
    return loader.event_season_year(event_key)


def _load(event_key: str) -> tuple:
    """(matches, skipped) through registry's fingerprint-keyed load cache."""
    db = DB_PATH
    fp = loader.source_fingerprint(event_key, db)
    return registry._load_cached(event_key, fp, db, loader.load_event)


# ----------------------------------------------------------------- field image
# Declared before the /{event_key}/... routes so "field-image" is never read as
# an event key.
@router.get("/field-image/{year}")
async def field_image(year: int):
    fi = geometry.field_image(year)
    if not fi:
        raise HTTPException(404, f"no field image for {year}")
    return FileResponse(fi["path"], media_type="image/jpeg")


@router.get("/field-image/{year}/meta")
async def field_image_meta(year: int):
    fi = geometry.field_image(year)
    if not fi:
        raise HTTPException(404, f"no field image for {year}")
    out = {k: v for k, v in fi.items() if k != "path"}
    from web.scouting.field_rules import auto_rules

    rules = auto_rules(year)
    if rules and rules.alliance_zone_x > 0:
        # Same alliance-relative coordinates as the normalized team paths.
        out["alliance_zone_fraction"] = rules.alliance_zone_x / rules.field_m[0]
    out["year"] = int(year)
    out["url"] = f"/api/scouting/field-image/{int(year)}"
    return out


# ----------------------------------------------------------------- events
def _events_sync() -> list:
    conn = sqlite3.connect(str(_db()))
    try:
        rows = conn.execute(
            "SELECT event_key, COUNT(DISTINCT match_key) FROM replays "
            "WHERE status = 'complete' AND event_key IS NOT NULL AND event_key != '' "
            "AND match_key IS NOT NULL AND match_key != '' "
            "GROUP BY event_key").fetchall()
        dates = {key: (name, start) for key, name, start in conn.execute(
            "SELECT event_key, event_name, start_date FROM events")}
    finally:
        conn.close()
    out = []
    for event_key, n in rows:
        year = _year(event_key)
        name, start = dates.get(event_key, (event_key, None))
        out.append({"event_key": event_key, "n_matches": int(n), "year": year,
                    "event_name": name, "start_date": start,
                    "metrics": [m.info() for m in registry.available_metrics(year)]})
    out.sort(key=lambda e: (-e["n_matches"], e["event_key"]))
    return out


@router.get("/events")
async def events():
    return await asyncio.to_thread(_events_sync)


@router.get("/events/{year}")
async def event_directory(year: int, response: Response):
    """Browsing the directory never changes the active event or starts analysis."""
    import httpx

    from web.tba import get_year_events

    if not 1992 <= year <= datetime.now(timezone.utc).year + 1:
        raise HTTPException(400, "Choose a valid competition year.")
    try:
        events = await get_year_events(year)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in (401, 403):
            raise HTTPException(503, "Check the Blue Alliance key on the scorer.") from exc
        raise HTTPException(502, "The Blue Alliance could not return events for that year.") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(502, "Could not connect to The Blue Alliance. Try again.") from exc
    except ValueError as exc:
        raise HTTPException(503, "Check the Blue Alliance connection and key on the scorer.") from exc
    response.headers["Cache-Control"] = "private, max-age=300"
    return events


# ----------------------------------------------------------------- per event
def _metrics_sync(event_key: str) -> dict:
    year = _year(event_key)
    matches, skipped = _load(event_key)
    return {"event_key": event_key, "year": year,
            "metrics": [m.info() for m in registry.available_metrics(year)],
            "sources": [m.source_ref() for m in matches], "skipped": list(skipped)}


@router.get("/{event_key}/metrics")
async def event_metrics(event_key: str):
    return await asyncio.to_thread(_metrics_sync, event_key)


def _teams_sync(event_key: str) -> dict:
    matches, _ = _load(event_key)
    seen: dict = {}
    for md in matches:
        lineup = {int(t) for a in ("red", "blue") for t in (md.alliances.get(a) or [])
                  if t is not None}
        labelled = {int(t) for t, tm in md.teams.items() if tm.samples or tm.auto_path}
        for t in lineup | labelled:
            row = seen.setdefault(t, {"team_number": t, "n_matches": 0, "n_labelled": 0})
            row["n_matches"] += 1
            row["n_labelled"] += t in labelled
    return {"event_key": event_key, "n_matches": len(matches),
            "teams": [seen[t] for t in sorted(seen)]}


@router.get("/{event_key}/teams")
async def event_teams(event_key: str):
    return await asyncio.to_thread(_teams_sync, event_key)


_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def _params_from_query(metric, query) -> dict:
    """Query-string overrides for keys the metric declares in default_params."""
    out = {}
    for k, default in metric.default_params.items():
        if k not in query:
            continue
        raw = query.get(k)
        try:
            if isinstance(default, bool):
                low = str(raw).strip().lower()
                if low not in _TRUE | _FALSE:
                    raise ValueError(raw)
                out[k] = low in _TRUE
            elif isinstance(default, int):
                out[k] = registry.check_param(metric, k, int(raw))
            elif isinstance(default, float):
                out[k] = registry.check_param(metric, k, float(raw))
            else:
                out[k] = raw
        except (TypeError, ValueError) as e:
            raise HTTPException(400, f"bad value for {k!r}: {raw!r} ({e})")
    return out


def _check_metric(event_key: str, key: str):
    metric = registry.get_metric(key)
    if metric is None:
        raise HTTPException(404, f"unknown metric {key!r}")
    year = _year(event_key)
    if not metric.applies_to(year):
        raise HTTPException(400, f"metric {key!r} does not apply to {year}")
    return metric


@router.get("/{event_key}/metric/{key}")
async def event_metric(event_key: str, key: str, request: Request,
                       team: Optional[int] = None):
    metric = _check_metric(event_key, key)
    params = _params_from_query(metric, request.query_params)
    # 1/true/yes/on; anything else (absent, 0, unknown) = off
    exclude_dead = str(request.query_params.get("exclude_dead", "")).strip().lower() in _TRUE
    env = await asyncio.to_thread(registry.run_metric, event_key, key, params, DB_PATH,
                                  exclude_dead=exclude_dead)
    return export.filter_team(env, team) if team is not None else env


def _export_sync(event_key: str, paths: bool = True) -> dict:
    year = _year(event_key)
    envs = [registry.run_metric(event_key, m.key, None, DB_PATH)
            for m in registry.available_metrics(year)]
    matches, skipped = _load(event_key)
    return export.event_export(event_key, year, matches, skipped, envs,
                               {m.match_key: timeline.for_match(m) for m in matches},
                               paths=paths)


@router.get("/{event_key}/export")
async def event_export(event_key: str, paths: bool = True):
    return await asyncio.to_thread(_export_sync, event_key, paths)


def _match_sync(event_key: str, match_key: str, team: Optional[int]) -> dict:
    matches, skipped = _load(event_key)
    md = next((m for m in matches if m.match_key == match_key), None)
    if md is None:
        why = next((s.get("reason") for s in skipped if s.get("match_key") == match_key), None)
        raise HTTPException(404, f"{match_key}: {why}" if why
                            else f"no analysed match {match_key!r} in {event_key}")
    # The file stands alone: its own camera bit order + the calibrations it uses.
    legend = export.camera_legend([md])
    row = export.match_row(md, timeline.for_match(md), paths=True, legend=legend)
    if team is not None:
        row["robots"] = [r for r in row["robots"] if r["team_number"] == int(team)]
        if not row["robots"]:
            raise HTTPException(404, f"team {team} is not in {match_key}")
    return {"schema": export.MATCH_SCHEMA, "schema_version": export.EXPORT_SCHEMA_VERSION,
            "event_key": event_key, "year": md.year,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "path_frame": export.path_frame(md.year), "camera_legend": legend,
            "cameras": export.cameras_block(event_key, [md]), "match": row}


@router.get("/{event_key}/match/{match_key}")
async def match_export(event_key: str, match_key: str, team: Optional[int] = None):
    return await asyncio.to_thread(_match_sync, event_key, match_key, team)


# ----------------------------------------------------------------- fuel playback
def _fuel_playback_sync(event_key: str, match_key: str, params: dict) -> dict:
    from web.scouting import fuel_playback
    matches, skipped = _load(event_key)
    md = next((m for m in matches if m.match_key == match_key), None)
    if md is None:
        why = next((s.get("reason") for s in skipped if s.get("match_key") == match_key), None)
        raise HTTPException(404, f"{match_key}: {why}" if why
                            else f"no analysed match {match_key!r} in {event_key}")
    try:
        return fuel_playback.playback(md, params)
    except LookupError as e:
        raise HTTPException(404, str(e))


@router.get("/{event_key}/fuel/{match_key}/playback")
async def fuel_playback(event_key: str, match_key: str, request: Request):
    """One match's floor fuel frame by frame + robots, pickups and team totals
    (params: the fuel_harvest metric's, e.g. ?pickup_radius_m=1.2)."""
    metric = _check_metric(event_key, "fuel_harvest")
    params = registry.merged_params(metric, _params_from_query(metric, request.query_params))
    body, gz = await asyncio.to_thread(_fuel_playback_sync, event_key, match_key, params)
    if "gzip" in (request.headers.get("accept-encoding") or "").lower():
        return Response(gz, media_type="application/json",
                        headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"})
    return Response(body, media_type="application/json")


# ----------------------------------------------------------------- RoboRecon push
def push_event(event_key: str, metrics: Optional[list] = None, sink=None,
               team: Optional[int] = None) -> dict:
    """Run the event's metrics (all applicable, or just ``metrics``) and push the
    envelopes to RoboRecon. Each team's payload covers every match of the event
    (RoboRecon replaces per event/metric/team), so re-running after a match is
    (re)analysed sends that match's newest result exactly once.
    Raises RoboReconError if the push as a whole fails."""
    year = _year(event_key)
    available = {m.key for m in registry.available_metrics(year)}
    keys = [k for k in (metrics or sorted(available))]
    unknown = [k for k in keys if k not in available]
    if unknown:
        raise ValueError(f"metric(s) not available for {year}: {', '.join(unknown)}")
    envs = [registry.run_metric(event_key, k, None, DB_PATH) for k in keys]
    if team is not None:
        envs = [export.filter_team(e, team) for e in envs]
    out = (sink or export.RoboReconSink()).push(envs)
    return {"event_key": event_key, "metrics": keys, **out}


# No /{event_key}/status route exists, so "roborecon" is never read as an event key.
@router.get("/roborecon/status")
async def roborecon_status():
    """Connection check plus the auto-push config and last result per event."""
    from web.scouting import autopush
    try:
        conn = await asyncio.to_thread(lambda: export.RoboReconSink().check())
    except export.RoboReconError as e:
        conn = {"ok": False, "error": str(e)}
    return {"connection": conn, "auto_push": autopush.status()}


@router.post("/{event_key}/push-roborecon")
async def push_roborecon(event_key: str, metrics: Optional[str] = None):
    keys = [k.strip() for k in metrics.split(",") if k.strip()] if metrics else None
    try:
        return await asyncio.to_thread(push_event, event_key, keys)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except export.RoboReconError as e:
        raise HTTPException(502, str(e))


@lru_cache(maxsize=32)
def _ratings_lock(event_key: str):
    # Each replay requests six team reports concurrently. Share the expensive
    # first event load and metric computations through the registry cache.
    return threading.Lock()


def _ratings_inputs(event_key: str, team: int):
    with _ratings_lock(event_key):
        matches, _ = _load(event_key)
        available = {m.key for m in registry.available_metrics(_year(event_key))}
        metrics = {}
        for key in ("defense_types", "announcer"):
            if key in available:
                env = registry.run_metric(event_key, key, db_path=DB_PATH)
                metrics[key] = env["teams"].get(str(team), {})
        return matches, metrics


def _ratings_sync(event_key: str, team: int) -> list:
    from web.scouting.ratings import RATINGS_VERSION, card

    matches, metrics = _ratings_inputs(event_key, team)
    rows = {key: {r["match_key"]: r for r in data.get("matches", [])}
            for key, data in metrics.items()}
    notes = metrics.get("announcer", {}).get("notes", [])
    with sqlite3.connect(str(_db())) as conn:
        scores = {k: [red, blue] for k, red, blue in conn.execute(
            "SELECT tba_match_key, tba_red_score, tba_blue_score FROM matches WHERE tba_match_key LIKE ?",
            (event_key + "_%",))}
    result = []
    for md in matches:
        alliance, _ = md.station_of(team)
        if not alliance:
            continue
        key = md.match_key
        comments = [n for n in notes if n["match_key"] == key and n.get("matched")]
        defense = rows.get("defense_types", {}).get(key, {})
        clock = timeline.for_match(md) or {}
        phases = clock.get("phases", [])
        fuel = md.fuel_attribution or {}
        actions = [{k: v.get(k) for k in ("robot", "action", "t_start", "t_end")}
                   for v in fuel.get("volleys") or []]
        points = [{"t": e["t"], "splits": e["splits"], "phase": e.get("shift") or e.get("period")}
                  for e in (fuel.get("point_attribution") or {}).get("events") or []
                  if e.get("t") is not None and e.get("splits")
                  and e.get("method") != "non_fuel_ignored"]
        result.append({"match": key, "replay": md.replay_id, "alliance": alliance,
                       "scores": scores.get(key), "notes": comments,
                       "broadcast": _broadcast_path(md) is not None,
                       "phases": phases, "source_fps": (clock.get("video") or {}).get("fps"),
                       "actions": actions, "points": points,
                       "ratings_version": RATINGS_VERSION, "ratings": card(md, team, defense, comments, phases)})
    return result


@router.get("/{event_key}/ratings/{team}")
async def match_ratings(event_key: str, team: int):
    return await asyncio.to_thread(_ratings_sync, event_key, team)


def _broadcast_path(md):
    from pathlib import Path

    if not md.video_path:
        return None
    source = Path(md.video_path).resolve()
    root = Path(__file__).resolve().parents[2]
    if (source.suffix.lower() == ".mp4" and source.is_file()
            and source.parent in (root / "data/videos", root / "web/uploads")):
        return source
    return None


@router.get("/{event_key}/broadcast/{replay_id}")
async def broadcast(event_key: str, replay_id: str):
    matches, _ = await asyncio.to_thread(_load, event_key)
    md = next((m for m in matches if m.replay_id == replay_id), None)
    path = _broadcast_path(md) if md else None
    if not path:
        raise HTTPException(404, "Source broadcast unavailable")
    return FileResponse(path, media_type="video/mp4")


def _team_paths(event_key: str, team: int) -> dict:
    """Compact tracks for one team, oriented with its own alliance wall on the left."""
    from web.scouting.clock import MatchClock

    matches, _ = _load(event_key)
    year = _year(event_key)
    tracks = []
    for md in sorted(matches, key=export.match_order):
        alliance, _ = md.station_of(team)
        tm = md.teams.get(team)
        if not alliance and tm is None:
            continue
        alliance = alliance or tm.alliance
        period = float(md.frame_period_s or 0.2)
        path = export.robot_path(tm, period)
        clock = MatchClock(md.periods)
        lengths = timeline.PERIOD_S.get(year, {})
        auto = float(clock.auto_len or lengths.get("auto", 15))
        tele = float(lengths.get("teleop", 135))
        endgame = timeline.ENDGAME_REMAINING_S.get(year, timeline.DEFAULT_ENDGAME_REMAINING_S)
        points = []
        for t, x, y in zip(path["t"], path["x"], path["y"]):
            ax, ay = geometry.to_alliance(x, y, alliance, year)
            points.append([t, *geometry.normalise(ax, ay, year)])
        tracks.append({"match": md.match_key, "alliance": alliance, "auto": auto,
                       "endgame": auto + tele - endgame, "period": period,
                       "points": points, "segments": path["segments"],
                       "seen": path["seen_s"], "jumps": path["n_jumps"]})
    return {"tracks": tracks, "field": geometry.frame_info(year)}


@router.get("/{event_key}/paths/{team}")
async def team_paths(event_key: str, team: int):
    return await asyncio.to_thread(_team_paths, event_key, team)
