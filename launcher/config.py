"""Hardware recommendations and the shared CLI / desktop launch contract."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from deploy.runpod.profiles import REPO_DEFAULTS, tier_for_vram
from web.cpu_budget import effective_cpu_count

ROOT = Path(__file__).resolve().parents[1]
WEB_PORT = 8003
KEYS = ("TBA_API_KEY", "HF_TOKEN", "JEV_TYPESAFE_API_TOKEN")
DEFAULTS = {
    "profile": "auto",
    "runtime": "native",
    "startup_updates": "manual",
    "mode": "balanced",
    "reader": "auto",
    "port": 8004,
    "workers": 0,
    "frame_workers": 0,
    "jobs": 0,
    "parallel_analysis": "auto",
    "chunk": REPO_DEFAULTS["sam3_chunk_frames"],
}
MAX_JOBS = 4
ANALYSIS_MODES = ("auto", "on", "off")
RUNTIMES = ("native", "docker")
UPDATE_POLICIES = ("manual", "check", "install")
MODES = {"speed": 5, "balanced": int(REPO_DEFAULTS["sam3_track_fps"]), "detail": 15}


@dataclass(frozen=True)
class Profile:
    label: str
    backend: str
    max_views: int = 1
    resident: bool = False


PROFILES = {
    "nvidia-24gb": Profile("NVIDIA · up to 24 GB", "CUDA"),
    "nvidia-32gb": Profile("NVIDIA · 32 GB", "CUDA", 2),
    "nvidia-48gb": Profile("NVIDIA · 48 GB", "CUDA", 3, True),
    "nvidia-80gb": Profile("NVIDIA · 80 GB and up", "CUDA", 3, True),
    "nvidia-spark": Profile("DGX Spark · GB10", "CUDA"),
    "amd-rocm": Profile("AMD · ROCm", "ROCm"),
    "apple-silicon": Profile("Apple Silicon · Metal", "MPS"),
    "colab": Profile("Colab · sequential", "CUDA"),
    "cpu": Profile("CPU · diagnostics only", "CPU"),
}


def probe(*args):
    try:
        return subprocess.check_output(
            args, text=True, timeout=5, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


@dataclass(frozen=True)
class Hardware:
    system: str
    arch: str
    gpu: str
    vram: int  # MiB, zero if unknown or shared
    cpus: int
    ram: int  # GiB
    colab: bool = False
    free_vram: int | None = None  # MiB at detection, never a permanent limit
    driver: str = ""
    cpu: str = ""

    @property
    def unified_memory(self):
        return self.recommended in ("nvidia-spark", "apple-silicon")

    @property
    def reason(self):
        if self.recommended == "cpu":
            return "No supported GPU was detected for this operating system and architecture."
        if self.recommended == "colab":
            return "Colab sessions start with one camera and one job."
        if self.unified_memory:
            return "The CPU and GPU share system memory. Start with one camera and one job."
        if self.recommended == "amd-rocm":
            return "AMD graphics detected on Linux. Use ROCm and a hosted reader."
        if not self.vram:
            return "GPU memory is unknown. Start with one camera and one job."
        return f"{self.vram / 1024:g} GiB dedicated GPU memory, {self.cpus} available CPUs and {self.ram} GiB system RAM."

    @property
    def recommended(self):
        if self.system == "Darwin" and self.arch == "arm64":
            return "apple-silicon"
        if self.system != "Linux":
            return "cpu"
        if self.arch in ("aarch64", "arm64"):
            return "nvidia-spark" if "GB10" in self.gpu.upper() else "cpu"
        if self.arch != "x86_64":
            return "cpu"
        if self.gpu.startswith("AMD"):
            return "amd-rocm"
        if not self.gpu:
            return "cpu"
        if self.colab:
            return "colab"
        tier = tier_for_vram(self.vram).name
        if tier == "t24":
            return "nvidia-32gb" if self.vram >= 29 * 1024 else "nvidia-24gb"
        return "nvidia-48gb" if tier == "t48" else "nvidia-80gb"


def _read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def _number(value):
    return int(value) if value.strip().isdigit() else None


def _amd_device():
    # Do not combine the integrated GPU's name with a different card's memory.
    cards = []
    for vendor in sorted(Path("/sys/class/drm").glob("card[0-9]*/device/vendor")):
        if _read(vendor) == "0x1002":
            cards.append(vendor.parent)
    visible = os.getenv(
        "ROCR_VISIBLE_DEVICES", os.getenv("HIP_VISIBLE_DEVICES", "0")
    ).split(",")[0]
    if visible.isdigit() and int(visible) < len(cards):
        device = cards[int(visible)]
        total = _number(_read(device / "mem_info_vram_total")) or 0
        used = _number(_read(device / "mem_info_vram_used"))
        name = _read(device / "product_name") or "Radeon"
        free = max(0, total - used) // 2**20 if total and used is not None else None
        return f"AMD {name}".replace("AMD AMD ", "AMD "), total // 2**20, free
    return "", 0, None


def detect():
    system, arch = platform.system(), platform.machine()
    gpu, vram, ram = "", 0, 0
    free, driver, cpu = None, "", ""
    if system == "Darwin":
        gpu = cpu = probe("sysctl", "-n", "machdep.cpu.brand_string")
        ram = _number(probe("sysctl", "-n", "hw.memsize")) or 0
        driver = platform.mac_ver()[0]
    elif system == "Linux":
        cpu = next(
            (
                line.partition(":")[2].strip()
                for line in _read("/proc/cpuinfo").splitlines()
                if line.startswith("model name")
            ),
            "",
        )
        ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        for cap in (
            "/sys/fs/cgroup/memory.max",
            "/sys/fs/cgroup/memory/memory.limit_in_bytes",
        ):
            ram = min(ram, _number(_read(cap)) or ram)
        visible = os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
        if visible and visible != "-1":
            line = probe(
                "nvidia-smi",
                "-i",
                visible,
                "--query-gpu=name,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            )
            if line:
                fields = [s.strip() for s in line.splitlines()[0].split(",")]
                gpu, size, remaining, driver = (fields + [""] * 3)[:4]
                vram, free = _number(size) or 0, _number(remaining)
            else:
                # Some unified-memory drivers cannot report dedicated VRAM.
                gpu = probe(
                    "nvidia-smi",
                    "-i",
                    visible,
                    "--query-gpu=name",
                    "--format=csv,noheader",
                )
        if not gpu:
            gpu, vram, free = _amd_device()
            if gpu:
                driver = _read("/sys/module/amdgpu/version") or platform.release()
    return Hardware(
        system,
        arch,
        gpu,
        vram,
        effective_cpu_count(refresh=True),
        round(ram / 2**30),
        "COLAB_RELEASE_TAG" in os.environ,
        free,
        driver,
        cpu,
    )


def settings(values):
    if not isinstance(values, dict) or values.keys() - DEFAULTS.keys():
        raise ValueError("Unknown launcher setting.")
    cfg = DEFAULTS | values
    for key, options in (
        ("profile", ["auto", *PROFILES]),
        ("runtime", RUNTIMES),
        ("startup_updates", UPDATE_POLICIES),
        ("mode", MODES),
        ("reader", ("auto", "local", "hosted")),
        ("parallel_analysis", ANALYSIS_MODES),
    ):
        if not isinstance(cfg[key], str) or cfg[key] not in options:
            raise ValueError(f"Invalid {key}.")
    for key, low, high in (
        ("port", 1024, 65535),
        ("workers", 0, 3),
        ("frame_workers", 0, 64),
        ("jobs", 0, MAX_JOBS),
        ("chunk", 16, 2000),
    ):
        if type(cfg[key]) is not int or not low <= cfg[key] <= high:
            raise ValueError(f"{key} must be an integer from {low} to {high}.")
    return cfg


def read_json(path):
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise TypeError(f"Invalid {path.name}")
    return data


def write_private(path, data):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def valid_key(value):
    return bool(
        value
        and value.strip()
        and value.strip() not in ("...", "hf_...", "your-tba-read-key")
    )


class Store:
    def __init__(self, root=ROOT, directory=None):
        self.root = root
        self.directory = directory or Path(
            os.getenv("PARALLAX_CONFIG_DIR", Path.home() / ".config/parallax")
        )
        self.preferences = self.directory / "settings.json"
        self.update_policies = self.directory / "updates.json"
        self.tuning = self.directory / "benchmark.json"
        self.keys = self.directory / "credentials.json"

    def load(self):
        # An opt-in for one installation must never update a different clone.
        values = read_json(self.preferences)
        policies = read_json(self.update_policies)
        values["startup_updates"] = policies.get(str(self.root.resolve()), "manual")
        return settings(values)

    def save(self, values, keys):
        cfg = settings(values)
        if not isinstance(keys, dict) or keys.keys() - set(KEYS):
            raise ValueError("Unknown credential.")
        if keys:
            saved = read_json(self.keys)
            for key, value in keys.items():
                if (
                    not isinstance(value, str)
                    or len(value) > 4096
                    or any(c in value for c in "\r\n\0")
                ):
                    raise ValueError("Invalid credential.")
                if value.strip():
                    saved[key] = value.strip()
                else:
                    saved.pop(key, None)
            write_private(self.keys, saved)
        policy = cfg.pop("startup_updates")
        write_private(self.preferences, cfg)
        policies = read_json(self.update_policies)
        checkout = str(self.root.resolve())
        if policies.get(checkout, "manual") != policy:
            if policy == "manual":
                policies.pop(checkout)
            else:
                policies[checkout] = policy
            write_private(self.update_policies, policies)

    def inputs(self):
        from dotenv import dotenv_values

        existing = dotenv_values(self.root / ".env", interpolate=False)
        saved = read_json(self.keys)
        # Never expand a preference file into arbitrary child environment variables.
        return {
            key: os.environ.get(key, saved.get(key, existing.get(key))) or ""
            for key in (
                *KEYS,
                "SAM3_CHECKPOINT",
                "PARALLAX_GPU_ACCESS",
                "PARALLAX_IMAGE",
                "PARALLAX_ROCM_IMAGE",
                "PARALLAX_RENDER_GID",
                "PARALLAX_KFD_GID",
                "PARALLAX_HOME",
            )
        }


def parallel_recommendations(hw, profile, large, cfg):
    """Use the Curie trials as starting points. Admission checks run in the scorer."""
    # A resident reader and the primary predictor left about 24 GiB on
    # 48 GB cards. Two views needed 19.5 GiB free, three needed 30.2 GiB.
    workers = auto_jobs = 1
    if large and hw.cpus >= 8 and hw.ram >= 44:
        workers = 2
        # Both 14-CPU hosts benefited from overlap. Leave the 8-CPU
        # A40 result opt-in until a full queue confirms its RAM headroom.
        if hw.cpus >= 14 and hw.ram >= 56:
            auto_jobs = 2
            if hw.cpus >= 16 and (hw.vram >= 56 * 1024 or cfg["reader"] == "hosted"):
                workers = 3

    # Analysis uses one CPU helper per match. A single-camera RTX 3090
    # benefited even when it couldn't fit a second tracking process.
    jobs = cfg["jobs"] or auto_jobs
    analysis_capable = (
        profile.backend == "CUDA"
        and profile is not PROFILES["colab"]
        and not hw.unified_memory
        and not hw.colab
        and hw.vram >= 22 * 1024
        and (large or not profile.resident)
    )
    return {
        "workers": min(profile.max_views, workers),
        "jobs": auto_jobs,
        "parallel_analysis": analysis_capable
        and hw.ram >= 28
        and jobs <= 2
        and hw.cpus >= 4 * jobs,
    }


def resolve(hw, values, inputs):
    cfg = settings(values)
    name = hw.recommended if cfg["profile"] == "auto" else cfg["profile"]
    profile = PROFILES[name]
    issues, notes = [], []
    runtime = cfg["runtime"]
    # Installation can run before credentials are provided. Only hardware and
    # runtime compatibility should prevent provisioning the environment.
    install_issue = ""
    if profile.backend == "CPU":
        install_issue = "CPU mode provides diagnostics only."
    elif profile.backend != PROFILES[hw.recommended].backend:
        install_issue = (
            "This profile does not match the detected GPU or operating system."
        )
    elif runtime == "docker" and (
        hw.system != "Linux" or profile.backend not in ("CUDA", "ROCm")
    ):
        install_issue = (
            "Docker requires NVIDIA or AMD ROCm on Linux. Choose Native for this GPU."
        )
    if install_issue:
        issues.append(install_issue)
    if hw.recommended == "nvidia-spark":
        notes.append(
            "Experimental DGX Spark support. Verify inference before scouting."
        )
    if profile.backend == "ROCm" and "MI350" in hw.gpu.upper():
        notes.append(
            "On MI350, SAM 3 uses CPU mask cleanup to avoid a GPU kernel stall. "
            "Test a complete match before using this GPU at an event."
        )
    if profile.backend == "CUDA" and not hw.unified_memory and hw.vram < 22 * 1024:
        notes.append(
            "Below the 24 GB planning target. Check available memory before scouting."
        )
    # A manual profile must not assume that the host has more memory than detected.
    large = profile.resident and not hw.unified_memory and hw.vram >= 40 * 1024
    two_views = name == "nvidia-32gb" and not hw.unified_memory and hw.vram >= 29 * 1024
    limit = profile.max_views if large or two_views else 1
    recommended = parallel_recommendations(hw, profile, large, cfg)
    workers = cfg["workers"] or recommended["workers"]
    jobs = cfg["jobs"] or recommended["jobs"]
    analysis = cfg["parallel_analysis"]
    parallel_analysis = (
        recommended["parallel_analysis"] if analysis == "auto" else analysis == "on"
    )
    if profile.resident and not large:
        notes.append(
            "This profile needs at least 40 GiB of dedicated GPU memory for automatic "
            "parallel processing. This host defaults to one camera and one job."
        )
    elif large and recommended["jobs"] == 1:
        notes.append(
            "Auto uses one job here. Two jobs are recommended with at least 14 CPUs and 56 GiB of system RAM."
        )
    if workers > limit:
        issues.append(
            f"Choose Auto or set the camera limit to {limit} or less on this GPU."
        )
    elif two_views and workers == 2:
        notes.append(
            "Two views fit on the tested RTX 5090, with a small speedup. "
            "The scorer checks free memory again after loading SAM 3."
        )
    if parallel_analysis and hw.cpus < 4:
        issues.append(
            "Parallel analysis needs at least 4 available CPUs. Choose Auto or Off."
        )
    if cfg["chunk"] > REPO_DEFAULTS["sam3_chunk_frames"]:
        notes.append(
            "Larger chunks can exhaust GPU memory and change tracking results."
        )
    local = profile.backend == "CUDA"
    reader = cfg["reader"]
    if reader == "auto":
        reader = "local" if local else "unselected"
    if reader == "unselected" and profile.backend != "CPU":
        issues.append("Local Gemma is unavailable here. Select hosted Jev to opt in.")
    if reader == "local" and not local:
        issues.append("Local Gemma requires NVIDIA. Choose a compatible reader.")
    if jobs > 1 and reader == "local" and not large:
        issues.append(
            "Tracking unloads local Gemma on this setup. Set Parallel jobs to Auto or 1. "
            "Overlapping matches here requires hosted Jev."
        )
    elif jobs > recommended["jobs"]:
        notes.append(
            "More jobs than recommended can exhaust memory or slow down analysis."
        )
    if reader == "hosted" and not valid_key(inputs.get("JEV_TYPESAFE_API_TOKEN")):
        issues.append("Add a hosted Jev token under Credentials.")
    if reader == "hosted":
        notes.append("Hosted Jev sends image crops to TypeSafe and may incur charges.")
    if not valid_key(inputs.get("TBA_API_KEY")):
        notes.append("Add a TBA read key before scouting an event.")
    if not valid_key(inputs.get("HF_TOKEN")) and not inputs.get("SAM3_CHECKPOINT"):
        notes.append("Optional SAM 3 overlays need an approved Hugging Face token or cached weights.")
    env = {
        "FRC_HOST": "127.0.0.1",
        "FRC_PORT": str(cfg["port"]),
        "TRACKING_BACKEND": "detector",
        "WHOLE_MATCH": "1",
        "SAM3_TRACK_FPS": str(MODES[cfg["mode"]]),
        "SAM3_CHUNK_FRAMES": str(cfg["chunk"]),
        "CORNER_TRACK_STRIDE": str(REPO_DEFAULTS["corner_track_stride"]),
        "SAM3_VIEW_PROCESSES": str(int(workers > 1)),
        "SAM3_PARALLEL_MAX": str(workers),
        "SAM3_PARALLEL_VIEWS": "0",
        "MAX_CONCURRENT_JOBS": str(jobs),
        "SAM_PHASE_EXCLUSIVE": "1",
        "PARALLEL_ANALYSIS": str(int(parallel_analysis)),
        "SAM3_MULTIPLEX": "0",
        "SAM3_COMPILE": "0",
        "WINDOW_LABELS_READER": "student_only",
        "VLLM_PHASE_EXCLUSIVE": "0",
        "TEAM_READER": "jev",
    }
    if reader == "local":
        env.update(
            JEV_URL="http://127.0.0.1:8105/v1/systemone",
            JUDGE_PHASE_EXCLUSIVE="0" if large else "1",
            WINDOW_LABELS_LINEUP_MIN_P="0.90",
        )
    elif reader == "hosted":
        env.update(JEV_URL="", ANNOUNCER="0")
    if cfg["frame_workers"]:
        env["SAM3_FRAME_LOAD_WORKERS"] = str(cfg["frame_workers"])
    if profile.backend == "MPS":
        env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    if profile.backend == "ROCm":
        env["PYTORCH_MIOPEN_SUGGEST_NHWC"] = "0"
    return {
        "hardware": {
            **asdict(hw),
            "unified_memory": hw.unified_memory,
            "reason": hw.reason,
        },
        "recommended": hw.recommended,
        "recommendations": recommended,
        "profile": name,
        "backend": profile.backend,
        "runtime": runtime,
        "install_issue": install_issue,
        "reader": reader,
        "settings": cfg,
        "env": env,
        "credentials": {k: valid_key(inputs.get(k)) for k in KEYS},
        "issues": issues,
        "notes": notes,
    }
