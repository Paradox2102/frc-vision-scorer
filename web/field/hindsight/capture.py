"""Private, fail-open capture. Never call a model or feed decisions back to a job."""

import functools
import gzip
import hashlib
import importlib.metadata
import json
import math
import os
import re
import subprocess
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HOME = ROOT / ".parallax-dev/hindsight/captures"
VERSION = "hindsight.capture.1"
TOL = 1e-6


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return json.dumps(
        value, default=lambda v: v.tolist(), allow_nan=False, separators=(",", ":")
    ).encode()


def copy(value):
    return json.loads(encode(value))


def guarded(method):
    @functools.wraps(method)
    def write(self, *args, **kwargs):
        if self.failed:
            return
        try:
            method(self, *args, **kwargs)
        except Exception as error:  # noqa: BLE001 - optional recording must never fail a job
            self.failed = True
            print(
                f"[hindsight] incomplete at {method.__name__} ({type(error).__name__})"
            )

    return write


def start(job):
    if not getattr(job.config, "hindsight_capture", False):
        return None
    try:
        return Capture(job)
    except Exception as error:  # noqa: BLE001 - optional recording must never fail a job
        print(f"[hindsight] unavailable ({type(error).__name__})")
        return None


def revision():
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=ROOT,
                stderr=subprocess.DEVNULL,
                timeout=2,
            )
            .decode()
            .strip()
        )
    except (OSError, subprocess.SubprocessError):
        commit = os.getenv("PARALLAX_REVISION", "")
    files = [ROOT / "web/app.py", ROOT / "web/job_config.py", Path(__file__)]
    files.extend(sorted((ROOT / "web/field").glob("*.py")))
    return {
        "commit": commit if re.fullmatch("[a-f0-9]{40}", commit) else None,
        "source_sha256": sha(b"".join(f.read_bytes() for f in files)),
    }


def settings(cfg):
    # Never serialize arbitrary user-provided strings or environment variables.
    return {
        k: v
        for k, v in cfg.to_dict().items()
        if not re.search("token|pass|secret|auth|url|key|header", k, re.IGNORECASE)
        and (
            type(v) in (int, float, bool)
            or k in ("tracking_backend", "window_labels_reader", "team_reader")
            and re.fullmatch(r"[a-z0-9_]+", str(v))
        )
    }


def tracker_output(tracker, outs):
    return {
        "assigned": {str(i): int(s) for i, s in tracker.last_det_to_slot.items()},
        "gated": list(tracker.last_gated_det_indices),
        "events": tracker.slot_events,
        "bindings": tracker.binding_events,
        "tracks": [
            {
                "slot": int(o.slot_id),
                "state": o.state,
                "prediction": o.pos,
                "corner_only": bool(o.corner_only),
            }
            for o in outs
        ],
    }


def slot(s):
    return ("B" if s < 3 else "R") + str(s % 3 + 1)


def compact_frames(frames):
    return [
        {
            "frame_num": f["frame_num"],
            "robots": [
                {k: r.get(k) for k in ("slot", "team_number", "field_pos", "state")}
                for r in f.get("robots") or []
            ],
        }
        for f in frames
    ]


class Capture:
    def __init__(self, job, home=HOME, *, cap=256 << 20, assets=16 << 20):
        self.job, self.failed, self.started = job, False, time.monotonic()
        self.id = str(job.job_id)
        if not re.fullmatch("[a-zA-Z0-9_-]{1,100}", self.id):
            raise ValueError("invalid job id")
        # An interrupted diagnostic capture is immutable. A retry writes elsewhere.
        attempt = getattr(job, "attempt", None)
        self.path = home / self.id
        if attempt and self.path.exists():
            self.path = home / f"{self.id}-attempt-{attempt.number}"
        self.path.mkdir(mode=0o700, parents=True)
        self.cap, self.assets, self.size, self.omitted = cap, assets, 0, 0
        self.chunks, self.buffer, self.vectors = [], [], {}
        self.links, self.grids = {}, {}
        self.meta = {
            "schema": VERSION,
            "id": self.id,
            "match": job.match_key,
            "config": settings(job.config),
            "fps": job.video_fps,
            "skip": job.frame_skip,
            "tracker": copy(job.field_tracker.config_dict()),
            "roster": {
                str(t): c
                for c, ts in (
                    ("red", job.match_red_teams),
                    ("blue", job.match_blue_teams),
                )
                for t in ts
            },
        }
        self.epochs = {}
        self.seen = set()

    def append(self, kind, record):
        self.buffer.append(encode({"kind": kind, "data": record}) + b"\n")
        if len(self.buffer) >= 64:
            self.flush()

    def flush(self):
        if not self.buffer:
            return
        blob = gzip.compress(b"".join(self.buffer), compresslevel=2, mtime=0)
        self.size += len(blob)
        if self.size > self.cap:
            raise ValueError("bundle cap")
        name = f"{len(self.chunks):05d}.jsonl.gz"
        with (self.path / name).open("xb") as target:
            target.write(blob)
        self.chunks.append({"name": name, "size": len(blob), "sha256": sha(blob)})
        self.buffer.clear()

    def detection(self, d, oid):
        row = {
            k: getattr(d, k)
            for k in (
                "pos",
                "box",
                "color",
                "track_id",
                "score",
                "cams",
                "tracker_prob",
                "det_conf",
            )
        }
        row["id"] = oid
        if d.embedding is not None:
            vec = np.asarray(d.embedding, dtype="<f4")
            ref = sha(vec.tobytes())
            if (
                ref not in self.vectors
                and vec.nbytes <= self.assets
                and np.isfinite(vec).all()
            ):
                self.assets -= vec.nbytes
                self.vectors[ref] = True
                self.append("vector", {"id": ref, "values": vec})
            if ref in self.vectors:
                row["embedding"] = ref
            else:
                self.omitted += 1
        return copy(row)

    @guarded
    def raw(self, frame, per_camera, centers):
        self.frame = {"frame": int(frame), "raw": [], "fusion": [], "registry": []}
        self.lookup = defaultdict(deque)
        self.parent = {}
        for cam, dets in per_camera.items():
            for n, (d, crop) in enumerate(dets):
                row = self.detection(d, f"{self.id}/{frame}/{cam}/{n}")
                row["view"] = cam
                center = centers.get(cam)
                if center is not None:
                    row["center"] = list(map(float, center[:2]))
                    row["bearing"] = math.atan2(
                        d.pos[1] - center[1], d.pos[0] - center[0]
                    )
                self.frame["raw"].append(row)
                self.lookup[cam, id(crop), tuple(map(float, d.pos))].append(row["id"])
        epochs = {}
        for v in getattr(self.job, "views", ()):
            cal = getattr(v, "calibration", None)
            if cal is not None:
                if v.name not in self.epochs or self.epochs[v.name][0] is not cal:
                    self.epochs[v.name] = cal, sha(encode(cal.to_json()))
                epochs[v.name] = self.epochs[v.name][1]
        self.frame["epochs"] = epochs

    @guarded
    def fusion(self, fused):
        for n, o in enumerate(fused):
            row = self.detection(
                o.detection, f"{self.id}/{self.frame['frame']}/fusion/{n}"
            )
            row["parents"] = []
            for ev in o.evidence:
                cam, crop, _, pos = ev
                row["parents"].append(self.lookup[cam, id(crop), tuple(pos)].popleft())
                self.parent[id(ev)] = row["id"]
            self.frame["fusion"].append(row)

    @guarded
    def registry(self, fused):
        for i, o in enumerate(fused):
            self.frame["registry"].append(
                {"parent": self.frame["fusion"][i]["id"], "track_id": o.track_id}
            )

    @guarded
    def before(self, frame, observations, flags, dt, portals, early=False):
        if early:
            self.frame = {"frame": int(frame), "raw": [], "fusion": [], "registry": []}
        elif frame in self.seen:
            raise ValueError("repeated source frame")
        else:
            self.seen.add(frame)
        dets = []
        for i, o in enumerate(observations):
            if early:
                row = self.detection(o, f"{self.id}/{frame}/seed/{i}")
                row["parents"] = []
            else:
                row = self.detection(o.detection, f"{self.id}/{frame}/merged/{i}")
                row["parents"] = list(
                    dict.fromkeys(self.parent[id(ev)] for ev in o.evidence)
                )
            dets.append(row)
        zone = self.job.field_tracker.blind_zone
        self.frame.update(
            dets=dets,
            early=early,
            flags=copy(
                {
                    int(i): {k: bool(v.get(k)) for k in ("view_occluded", "blind")}
                    for i, v in (flags or {}).items()
                }
            ),
            dt=float(dt),
            portals=copy(portals),
            zone=copy(zone.summary()) if zone is not None else None,
        )

    @guarded
    def after(self, outs):
        rec = self.frame
        rec.update(tracker_output(self.job.field_tracker, outs))
        rec["unassigned"] = [
            d["id"] for i, d in enumerate(rec["dets"]) if str(i) not in rec["assigned"]
        ]
        if not rec["early"]:
            for i, s in rec["assigned"].items():
                key = rec["frame"], slot(s)
                self.links[key] = (
                    rec["dets"][int(i)]["id"] if key not in self.links else None
                )
        self.append("update", rec)
        self.frame = None

    @guarded
    def student(self, by_sample, crops, boxes, reads):
        for (wid, k), ids in by_sample.items():
            self.append(
                "student",
                {
                    "wid": wid,
                    "k": k,
                    "alternatives": [
                        {
                            "box": boxes[i],
                            "fingerprint": sha(crops[i].tobytes()),
                            "response": reads[i],
                        }
                        for i in ids
                    ],
                },
            )

    @guarded
    def digits(self, frames, windows, tiles, want, params, dc):
        self.meta["reader"] = {
            "seed": params.seed,
            "model": dc.get("model_key"),
            "s1": dc.get("s1_model"),
            "view": params.view,
            "event_lineup": params.event_lineup,
            "deinterlace": params.deinterlace,
        }
        self.append("provisional", compact_frames(frames))
        coords = {
            (wid, k): list(xy) for views in want.values() for wid, k, *xy in views
        }
        for w in windows:
            wid = w.wid
            samples = []
            for k, tile in sorted(tiles.get(wid, {}).items()):
                fn = int(frames[w.samples[k - 1]]["frame_num"])
                samples.append(
                    {
                        "k": k,
                        "frame": fn,
                        "target": coords[wid, k],
                        "obs": self.links.get((fn, w.slot)),
                        "tile": sha(tile.tobytes()),
                    }
                )
            self.grids[wid] = sha(encode([x["tile"] for x in samples]))
            self.append(
                "digits",
                {
                    "wid": wid,
                    "slot": w.slot,
                    "samples": samples,
                    "fingerprint": dc["fingerprints"].get(wid),
                    "grid": self.grids[wid],
                    "source": dc.get("sources", {}).get(wid, "jev"),
                    "calls": dc["calls"].get(wid, []),
                    "s1": dc.get("s1_calls", {}).get(wid, []),
                    "colors": dc.get("s1_colours", {}).get(wid, []),
                },
            )

    @guarded
    def lineup(self, name, letters, card, sources, todo, answered, rows, failed=False):
        refs = {t: [sha(tile.tobytes()) for tile in rows[t]] for t in letters.values()}
        self.append(
            "lineup",
            {
                "card": sha(card),
                "name": name,
                "letters": letters,
                "references": refs,
                "sources": sources,
                "failed": failed,
                "answers": [
                    {
                        "wid": w,
                        "fingerprint": sha(encode([sha(card), self.grids[w], letters])),
                        "scores": answered[i] if i < len(answered) else None,
                    }
                    for i, w in enumerate(todo)
                ],
            },
        )

    @guarded
    def finish(self, frames, summary, status):
        from web.field.ground_truth import video_fingerprint

        wl = summary.get("window_labels") or {}
        if (
            status != "complete"
            or summary.get("stopped")
            or not self.seen
            or (
                self.meta["config"].get("window_labels")
                and (wl.get("aborted") or "reader" not in self.meta)
            )
        ):
            return
        self.append("boundaries", getattr(self.job, "_slot_boundaries", []))
        self.append("delivered", compact_frames(frames))
        self.flush()
        path = Path(self.job.video_path)
        with path.open("rb") as src:
            self.meta.update(
                video_sha256=hashlib.file_digest(src, "sha256").hexdigest(),
                fingerprint=video_fingerprint(path),
            )
        keys = (
            "processing_ranges",
            "periods",
            "fps",
            "frame_count",
            "calibration_version",
            "camera_orientation",
            "tracking_backend_used",
            "output_center_push",
            "timer_gate_fallback",
            "timings",
        )
        small = {k: summary[k] for k in keys if k in summary}
        small.update(
            frame_count=len(frames),
            fps=summary.get("fps") or self.meta["fps"] / self.meta["skip"],
        )
        small["window_labels"] = {
            k: v for k, v in wl.items() if isinstance(v, (int, float, bool))
        }
        small["reader_failed"] = bool(
            wl.get("lineup_failed")
            or wl.get("deadline_partial")
            or (wl.get("student") or {}).get("fallback")
        )
        small["warnings"] = len(summary.get("degradation_warnings") or [])
        small["corners"] = {
            k: v.get("version_id")
            for k, v in (summary.get("corner_calibration") or {}).items()
        }
        versions = {}
        for dep in ("torch", "sam3", "ultralytics", "transformers"):
            try:
                versions[dep] = importlib.metadata.version(dep)
            except importlib.metadata.PackageNotFoundError:
                pass
        models = {}
        for key in ("model", "person_model", "bumper_model", "corner_model"):
            model = getattr(self.job, key, None)
            if getattr(model, "ckpt_path", None):
                ckpt = Path(model.ckpt_path)
                if ckpt.is_file():
                    with ckpt.open("rb") as f:
                        models[key] = hashlib.file_digest(f, "sha256").hexdigest()
        self.meta.update(
            summary=small,
            models=models,
            code=revision(),
            packages=versions,
            chunks=self.chunks,
            assets_omitted=self.omitted,
            elapsed=time.monotonic() - self.started,
            complete=True,
        )
        content = encode(self.meta)
        if self.size + len(content) > self.cap:
            raise ValueError("manifest cap")
        tmp = self.path / "manifest.tmp"
        tmp.write_bytes(content)
        tmp.replace(self.path / "manifest.json")


def load_bundle(path):
    """Consume only committed, ordered, checksummed chunks."""
    path = Path(path)
    meta = json.loads((path / "manifest.json").read_bytes())
    if meta.get("schema") != VERSION or meta.get("complete") is not True:
        raise ValueError("incomplete capture")
    result = defaultdict(list)
    for n, c in enumerate(meta["chunks"]):
        if c["name"] != f"{n:05d}.jsonl.gz":
            raise ValueError("invalid chunk order")
        data = (path / c["name"]).read_bytes()
        if sha(data) != c["sha256"] or len(data) != c["size"]:
            raise ValueError("chunk checksum mismatch")
        for line in gzip.decompress(data).splitlines():
            rec = json.loads(line)
            if rec["kind"] == "vector":
                if (
                    sha(np.asarray(rec["data"]["values"], dtype="<f4").tobytes())
                    != rec["data"]["id"]
                ):
                    raise ValueError("changed vector")
                continue
            result[rec["kind"]].append(rec["data"])
    if not result["update"] or len(result["delivered"]) != 1:
        raise ValueError("missing observations or delivered output")
    return meta, result


def verify(meta, bundle):
    """Replay all updates, including the early seed. No output-derived visibility."""
    from web.field.blind_zone import BlindZone
    from web.field.tracker import FieldDetection, FieldTracker

    tracker = FieldTracker(**meta["tracker"])
    gap = 0.0
    frames = []
    counts = {"visible": 0, "coasting": 0, "empty": 0}
    for rec in bundle["update"]:
        fn = rec["frame"]
        if not rec["early"]:
            frames.append(fn)
        tracker.blind_zone = (
            BlindZone.from_summary(rec["zone"]) if rec["zone"] else None
        )
        dets = [
            FieldDetection(
                **{
                    k: tuple(v) if isinstance(v, list) else v
                    for k, v in d.items()
                    if k not in ("id", "parents", "embedding")
                }
            )
            for d in rec["dets"]
        ]
        flags = {int(k): v for k, v in rec["flags"].items()}
        portals = (
            {int(k): tuple(v) for k, v in rec["portals"].items()}
            if rec["portals"] is not None
            else None
        )
        outs = tracker.update(dets, flags, rec["dt"], frame_num=fn, portals=portals)
        check = copy(tracker_output(tracker, outs))
        for key in ("assigned", "gated"):
            if rec[key] != check[key]:
                raise ValueError(f"tracker mismatch at {fn} in {key}")
        for a, b in zip(rec["tracks"], check["tracks"], strict=True):
            if any(a[k] != b[k] for k in ("slot", "state", "corner_only")):
                raise ValueError(f"state mismatch at {fn}")
            counts[a["state"]] += 1
            if a["prediction"] != b["prediction"]:
                err = math.dist(a["prediction"], b["prediction"])
                if not math.isfinite(err) or err > TOL:
                    raise ValueError(f"position mismatch at {fn}")
                gap = max(gap, err)
    if frames != [f["frame_num"] for f in bundle["delivered"][0]]:
        raise ValueError("replay frame mismatch")
    return dict(frames=len(frames), max_error=gap, **counts)
