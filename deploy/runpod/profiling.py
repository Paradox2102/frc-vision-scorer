"""Offline profile readers and text reports for ``runpod_cli.py tune``.

The native pod job owns sampling, process lifetime and sidecar generation.
This module also reads profiles from older Python scorers. For example, a
collapsed line contains root-to-leaf frames followed by a sample count::

    <module> (app.py:16018);run (uvicorn/main.py:606);leaf (field/occ.py:149) 7
"""
from __future__ import annotations

import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP_DIR = HERE.parents[1]

THIRD_PARTY_PROJECT = ("sam3", "sam2")   # vendored-ish model code we tune
_WALK_SKIP = {"static", "uploads", "replays", "logs", "node_modules", "__pycache__"}
_FRAME_RE = re.compile(r"^(?P<func>.*?) \((?P<file>[^()]*?)(?::(?P<line>\d+))?\)$")


# ------------------------------------------------------------------ py-spy
def project_roots(app_dir: Path | str = APP_DIR) -> set:
    """First path segments that mark a frame as ours: every top-level module /
    package in web/ and src/ (as py-spy shortens them), plus sam3/sam2."""
    roots = set(THIRD_PARTY_PROJECT)
    for sub in ("web", "src"):
        d = Path(app_dir) / sub
        try:
            for p in d.iterdir():
                if p.name.startswith((".", "_")):
                    continue
                if p.is_dir() or p.suffix == ".py":
                    roots.add(p.name)
        except OSError:
            pass
        # py-spy keeps only the *package* part of a path (it walks up while
        # dirs have __init__.py): a module in a plain subdir shows as its
        # bare basename, so add those too.
        for dirpath, dirnames, filenames in os.walk(d):
            dirnames[:] = [n for n in dirnames if not n.startswith((".", "_"))
                           and n not in _WALK_SKIP]
            if dirpath != str(d) and "__init__.py" not in filenames:
                roots.update(f for f in filenames if f.endswith(".py"))
    if len(roots) == len(THIRD_PARTY_PROJECT):     # no checkout here: known layout
        roots |= {"app.py", "field", "students", "scouting", "analysis_prefetch.py",
                  "bumper_register.py", "clef_reader.py", "jev_reader.py", "embedder.py",
                  "hud_draw.py", "hud_render.py", "reid.py", "database.py"}
    # Keep archived profiles interpretable after migration to native serving.
    roots.update(("app.py", "web", "model_worker.py", "field", "students"))
    return roots


def parse_frame(frame: str) -> tuple[str, str, int | None]:
    """'func (path/file.py:123)' -> ('func', 'path/file.py', 123). Frames
    without a parenthesised location come back as (frame, '', None)."""
    m = _FRAME_RE.match(frame.strip())
    if not m:
        return frame.strip(), "", None
    line = m.group("line")
    return m.group("func"), m.group("file"), int(line) if line else None


def frame_key(frame: str) -> str:
    """Function identity without the line number: 'func (path/file.py)'."""
    func, file, _ = parse_frame(frame)
    return f"{func} ({file})" if file else func


def parse_collapsed(text: str) -> list[tuple[list[str], int]]:
    """py-spy raw output -> [(frames root..leaf, count)]. Malformed lines are
    skipped; an empty stack (' 4') is kept with no frames (it still counts
    towards the sample total)."""
    out = []
    for raw in text.splitlines():
        line = raw.rstrip("\n")
        if not line.strip():
            continue
        stack, sep, cnt = line.rpartition(" ")
        if not sep:
            continue
        try:
            n = int(cnt)
        except ValueError:
            continue
        if n <= 0:
            continue
        frames = [f for f in stack.split(";") if f.strip()] if stack.strip() else []
        out.append((frames, n))
    return out


def is_project_file(file: str, roots: set) -> bool:
    if not file or file.startswith("<"):
        return False
    parts = [p for p in file.replace("\\", "/").split("/") if p]
    if not parts:
        return False
    if file.startswith("/"):      # --full-filenames style
        if "site-packages" in parts or "dist-packages" in parts:
            i = max(i for i, p in enumerate(parts) if p in ("site-packages", "dist-packages"))
            return i + 1 < len(parts) and parts[i + 1] in THIRD_PARTY_PROJECT
        return "web" in parts or "src" in parts
    return parts[0] in roots


def _top(counter: dict, total: int, n: int) -> list:
    rows = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:n]
    return [{"frame": k, "samples": v, "share": round(v / total, 4) if total else 0.0}
            for k, v in rows]


def summarise_pyspy(text: str, roots: set | None = None, top_inclusive: int = 15,
                    top_self: int = 10, passthrough_frac: float = 0.98) -> dict:
    """GIL-held sample summary of a ``py-spy record --gil --format raw`` dump.

    gil_top:   project/sam3 functions by INCLUSIVE share (a function counts at
               most once per stack, line numbers stripped): "of the time some
               thread held the GIL, how much was under this function". Pure
               pass-through frames are dropped (see below); each row also
               carries its self_share.
    self_top: leaf frames (any code) by SELF share: where the GIL time is
               actually spent.
    project_self_top: innermost project frame of each stack (who to blame).
    """
    roots = project_roots() if roots is None else roots
    stacks = parse_collapsed(text)
    total = sum(n for _, n in stacks)
    incl: dict = {}
    self_: dict = {}
    proj_self: dict = {}
    edge: dict = {}            # (F, next distinct function below F) -> samples
    proj_samples = 0
    for frames, n in stacks:
        if not frames:
            continue
        keys = [frame_key(f) for f in frames]
        isproj = [is_project_file(parse_frame(f)[1], roots) for f in frames]
        seen = set()
        inner_proj = None
        for i, k in enumerate(keys):
            if not isproj[i]:
                continue
            inner_proj = k
            if k in seen or i == 0:     # root frame (<module> (app.py)) = "main thread"
                continue
            seen.add(k)
            incl[k] = incl.get(k, 0) + n
            # next distinct PROJECT function below (through torch/stdlib frames)
            child = next((c for c, p in zip(keys[i + 1:], isproj[i + 1:]) if p and c != k), None)
            edge[(k, child)] = edge.get((k, child), 0) + n
        leaf = keys[-1]
        self_[leaf] = self_.get(leaf, 0) + n
        if inner_proj:
            proj_samples += n
            proj_self[inner_proj] = proj_self.get(inner_proj, 0) + n
    # Pure pass-throughs (>= passthrough_frac of a function's samples go on
    # to one and the same project callee: websocket_infer ->
    # _run_job_serialized -> process_video, sam3's handle_stream_request
    # chain) repeat the callee's number; keep only the deepest frame of such
    # a chain. The innermost project frame is never hidden.
    best_child: dict = {}
    for (k, child), v in edge.items():
        if child is not None and v > best_child.get(k, 0):
            best_child[k] = v
    hidden = {k for k, v in incl.items() if v and best_child.get(k, 0) >= passthrough_frac * v}
    shown = {k: v for k, v in incl.items() if k not in hidden}
    gil_top = _top(shown, total, top_inclusive)
    for r in gil_top:
        r["self_share"] = round(self_.get(r["frame"], 0) / total, 4) if total else 0.0
    return {
        "pyspy_samples": total,
        "pyspy_stacks": len(stacks),
        "project_share": round(proj_samples / total, 4) if total else 0.0,
        "gil_top": gil_top,
        "passthrough_hidden": len(hidden),
        "self_top": _top(self_, total, top_self),
        "project_self_top": _top(proj_self, total, top_self),
    }


# ------------------------------------------------------------------ GPU
def _num(s: str) -> float | None:
    s = s.strip().rstrip("%").replace("MiB", "").strip()
    if s in ("", "-", "N/A", "[N/A]", "[Not Supported]"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_gpu_samples(text: str) -> list[dict]:
    """GPU samples -> [{'gpu': idx, 'util': %, 'mem': MiB}] from either

    * ``nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used
      --format=csv[,nounits] -l 1`` (header line required; repeated headers
      and unit suffixes tolerated), or
    * ``nvidia-smi dmon -s um`` (``# gpu sm mem enc dec ... fb`` header).
    """
    out = []
    cols: list | None = None
    mode = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            names = line.lstrip("#").split()
            if "gpu" in names or "Idx" in names:
                if "sm" in names:
                    cols, mode = [n.lower() for n in names], "dmon"
            continue
        if "utilization.gpu" in line or "memory.used" in line:
            cols = [re.sub(r"\s*\[.*?\]", "", c).strip().lower() for c in line.split(",")]
            mode = "csv"
            continue
        if cols is None:
            continue
        if mode == "csv":
            vals = [v.strip() for v in line.split(",")]
            if len(vals) != len(cols):
                continue
            row = dict(zip(cols, vals))
            util = _num(row.get("utilization.gpu", ""))
            mem = _num(row.get("memory.used", ""))
            idx = _num(row.get("index", "0"))
        else:
            vals = line.split()
            if len(vals) != len(cols):
                continue
            row = dict(zip(cols, vals))
            util = _num(row.get("sm", ""))
            mem = _num(row.get("fb", "")) if "fb" in row else None
            idx = _num(row.get("gpu", row.get("idx", "0")))
        if util is None and mem is None:
            continue
        out.append({"gpu": int(idx or 0), "util": util, "mem": mem})
    return out


def _median(xs: list) -> float:
    s = sorted(xs)
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2


def summarise_gpu(samples: list[dict], busy_pct: float = 50.0) -> dict:
    """Mean / median util, fraction of samples >= busy_pct, peak memory, for
    the lowest-index GPU (the pod has one)."""
    if not samples:
        return {"gpu_samples": 0}
    g0 = min(s["gpu"] for s in samples)
    rows = [s for s in samples if s["gpu"] == g0]
    utils = [s["util"] for s in rows if s["util"] is not None]
    mems = [s["mem"] for s in rows if s["mem"] is not None]
    out = {"gpu_samples": len(rows)}
    if utils:
        out.update(gpu_util_mean=round(sum(utils) / len(utils), 1),
                   gpu_util_p50=round(_median(utils), 1),
                   gpu_busy_frac=round(sum(u >= busy_pct for u in utils) / len(utils), 3))
    if mems:
        out["gpu_mem_peak_mib"] = int(max(mems))
    return out


# ------------------------------------------------------------------ reports (local)
def format_profile_report(name: str, prof: dict) -> str:
    if not prof:
        return f"{name}: no profile recorded (run without --no-profile, or `pull` + re-summarise)"
    head = [f"{prof.get('pyspy_samples', 0)} GIL samples"
            + (f" (GIL held {100 * prof['gil_held_frac']:.0f}% of wall)" if prof.get("gil_held_frac") is not None else "")]
    if prof.get("profiled_s") is not None:
        head.insert(0, f"profiled {prof['profiled_s']} s")
    if prof.get("pyspy_mode"):
        head.append(f"py-spy {prof['pyspy_mode']} @ {prof.get('pyspy_rate', '?')} Hz")
    if prof.get("server_cpu_cores_mean") is not None:
        head.append(f"server CPU {prof['server_cpu_cores_mean']} cores avg")
    lines = [f"profile {name}: " + ", ".join(head)]
    if prof.get("gpu_samples"):
        lines.append(f"GPU: util mean {prof.get('gpu_util_mean', '-')}% p50 {prof.get('gpu_util_p50', '-')}% "
                     f"busy(>=50%) {_pct(prof.get('gpu_busy_frac'))} peak mem "
                     f"{prof.get('gpu_mem_peak_mib', '-')} MiB ({prof['gpu_samples']} samples)")
    for k in ("pyspy_error", "gpu_error", "profile_error"):
        if prof.get(k):
            lines.append(f"{k}: {prof[k]}")
    for title, key in (("project/sam3 functions by INCLUSIVE share of GIL samples", "gil_top"),
                       ("leaf frames by SELF share", "self_top"),
                       ("innermost project frame (self)", "project_self_top")):
        rows = prof.get(key) or []
        if not rows:
            continue
        lines.append(f"\n  {title}:")
        if key == "gil_top":
            lines.append(f"  {'incl':>6} {'self':>6} {'samples':>7}  function")
        for r in rows:
            selfcol = f"{100 * r['self_share']:5.1f}% " if "self_share" in r else ""
            lines.append(f"  {100 * r['share']:5.1f}% {selfcol}{r['samples']:>7}  {r['frame']}")
    return "\n".join(lines)


def _pct(v) -> str:
    return "-" if v is None else f"{100 * v:.0f}%"


def format_host_line(host: dict) -> str:
    """One-line host fingerprint for the start of `tune`."""
    if not host:
        return "host: (no fingerprint)"
    if host.get("error"):
        return f"host: fingerprint failed: {host['error']}"
    cpu = host.get("cpu") or {}
    b = host.get("bench") or {}
    gpu = host.get("gpu") or {}
    quota = cpu.get("cgroup_cpu_quota")
    parts = [
        f"{cpu.get('model', '?')}"
        + (f" (max {cpu['mhz_max']:.0f} MHz)" if cpu.get("mhz_max") else ""),
        f"{cpu.get('affinity', '?')}/{cpu.get('logical', '?')} cpus"
        + (f", quota {quota:g}" if quota else ", no quota"),
        f"{host.get('ram_gb', '?')} GB RAM"
        + (f" (cgroup {host['cgroup_mem_gb']} GB)" if host.get("cgroup_mem_gb") else ""),
    ]
    if gpu.get("name"):
        parts.append(f"{gpu['name']} drv {gpu.get('driver', '?')}")
    if b:
        parts.append(f"1T: py {b.get('py_mops', '?')} Mops/s, SAM3 frame load "
                     f"{b.get('load_ms_per_frame', '?')} ms (PIL {b.get('pil_ms_per_frame', '?')} ms); "
                     f"{b.get('load_threads', '?')}T load {b.get('thread_speedup', '?')}x")
    return "host: " + " | ".join(parts)
