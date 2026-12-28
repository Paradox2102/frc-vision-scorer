"""Registry of selectable bumper-reader VLM models (all served by vLLM).

Every model is served by the SAME vLLM OpenAI-compatible server
(``VLM_SERVER_URL``, port 8006, web/start_vllm.sh) in native HF format
(safetensors, possibly a quantized repo), so the read path in web/app.py and the
phase-exclusive sleep/wake lifecycle are untouched — switching models is just a
different ``VLM_MODEL_NAME`` (and per-model ``VLM_SERVER_GPU_UTIL``) at launch.

vLLM pulls weights from the HF hub automatically on first serve, so "download if
missing" is native — no second serving stack, no GGUF, no symlinks. ``status``
reports ``ready`` (repo already in the HF cache) or ``needs_download`` (vLLM will
fetch it on first serve) so the UI can annotate the picker.

Nothing here imports web.app (or torch); huggingface_hub is imported lazily
inside ``status`` only. It is safe to import from web/job_config.py at module
load for the ``vlm_model`` knob's choices, and from web/vllm_lifecycle.py for
model-aware start/verify.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional

from web.domain_api import call

#: The default model — byte-for-byte today's behavior (vLLM serving 4B fp16 at
#: gpu-util 0.45). Keep this entry's hf_repo/gpu_util in lockstep with
#: web/start_vllm.sh's defaults.
DEFAULT_KEY = "qwen3-vl-4b"


@dataclass(frozen=True)
class VlmModel:
    key: str
    label: str              # human name for the UI picker
    hf_repo: str            # HF hub id vLLM serves; also the served /v1/models id
    gpu_util: float         # per-model VLM_SERVER_GPU_UTIL (fraction of 24GB)
    notes: str = ""         # UI hint / provenance
    approx_gb: Optional[float] = None  # rough download size for the "needs download" hint
    # Extra `vllm serve` CLI args appended by web/start_vllm.sh at launch (e.g.
    # GLM's reasoning parser). Empty for models that need no special flags.
    extra_serve_args: tuple = ()
    # Extra keys merged TOP-LEVEL into the chat/completions payload by
    # _vlm_chat_payload when this model is active (e.g. disabling GLM's thinking
    # so 64-token reads don't come back empty). Empty for others.
    extra_body: dict = field(default_factory=dict)
    # Which bumper-read prompt/schema web/app.py's _vllm_read_bumpers sends for
    # this model: "incumbent" (the original prompt + _BUMPER_READ_SCHEMA) or
    # "escape" (subject decided first: bumper/no_digits/printed/not_robot, so
    # junk crops have an explicit way out instead of a copied roster number).
    # The escape prompt makes Qwen3-VL models over-conservative, so it is a
    # per-model choice, not a global switch.
    read_prompt: str = "incumbent"
    # Absolute vLLM budget in GiB (weights + KV + encoder/activation headroom)
    # used on cards bigger than the 24 GB reference (see serve_util). None =
    # gpu_util x 24, i.e. the budget proven on the 3090.
    vram_gb: Optional[float] = None


#: The card gpu_util fractions were tuned on (RTX 3090).
REFERENCE_CARD_GB = 24.0
#: Cards below this keep the registry gpu_util fractions untouched.
_BIG_CARD_GB = 30.0


# The Blood catalog owns both the server picker and model worker metadata.
def _from_catalog(row: dict) -> VlmModel:
    row["extra_body"] = json.loads(row.pop("extra_body_json"))
    row["extra_serve_args"] = tuple(row["extra_serve_args"])
    return VlmModel(**row)


_REGISTRY = {r["key"]: _from_catalog(r) for r in call("reader_models", {})}


def model_keys() -> tuple:
    """Registry keys in UI order (default first) — the vlm_model knob choices."""
    return tuple(_REGISTRY.keys())


def get(key: str) -> VlmModel:
    model = _REGISTRY.get(key)
    if model is None:
        raise ValueError(
            f"unknown VLM model: {key!r}; valid: {list(_REGISTRY)}")
    return model


def payload_model(key: str, default: Optional[str] = None) -> str:
    """The value for the chat payload's ``model`` field — the served HF id.

    vLLM matches this against its served model id, which is the launched HF repo.
    """
    try:
        return get(key).hf_repo
    except ValueError:
        return default if default is not None else key


def gpu_util(key: str) -> float:
    return get(key).gpu_util


def serve_util(key: str, card_gb: Optional[float]) -> float:
    """The --gpu-memory-utilization to launch ``key`` with on a ``card_gb`` card.

    vLLM's flag is a fraction of the WHOLE card that this one instance may use.
    The registry fractions were tuned on the 24 GB 3090 (phase-exclusive: vLLM
    had the card to itself). On a big card the same fraction grabs far more
    than the reader needs (0.65 x 96 GB = 62 GB for an 11 GB model), leaving no
    room for SAM3 when vLLM stays resident. So on cards >= 30 GB the budget is
    absolute: ``VLM_SERVER_GPU_GB`` (env, GiB) when set, else the model's
    ``vram_gb``, else ``gpu_util x 24`` (the 3090-proven budget), divided by
    the card size. Smaller cards (or an unknown size) keep ``gpu_util``
    unchanged unless ``VLM_SERVER_GPU_GB`` is set.
    """
    model = get(key)
    override = os.environ.get("VLM_SERVER_GPU_GB", "").strip()
    budget: Optional[float] = None
    if override:
        try:
            budget = float(override)
        except ValueError:
            budget = None
    if not card_gb or card_gb <= 0:
        return model.gpu_util
    if budget is None:
        if card_gb < _BIG_CARD_GB:
            return model.gpu_util
        budget = model.vram_gb or model.gpu_util * REFERENCE_CARD_GB
    return round(min(max(budget / card_gb, 0.05), 0.92), 3)


def extra_serve_args(key: str) -> list:
    """Extra `vllm serve` CLI args for this model (empty list if none)."""
    return list(get(key).extra_serve_args)


def extra_body(key: str) -> dict:
    """Extra chat/completions payload keys for this model (empty dict if none)."""
    return dict(get(key).extra_body)


def read_prompt(key: str) -> str:
    """The bumper-read prompt variant for this model ("incumbent" | "escape").

    Unknown keys get "incumbent" so a bad key never changes the read prompt."""
    try:
        return get(key).read_prompt
    except ValueError:
        return "incumbent"


def served_matches(key: str, served_id: Optional[str]) -> bool:
    """True if ``served_id`` (from GET /v1/models) is the model for ``key``.

    vLLM reports the HF repo it was launched with, so a match means the served
    id equals (or contains) the registry's hf_repo. Substring keeps it robust to
    a trailing revision/suffix vLLM might append.
    """
    if not served_id:
        return False
    return get(key).hf_repo in served_id


def _hf_cached(repo_id: str) -> bool:
    """True if ``repo_id`` has a snapshot in the local HF hub cache."""
    try:
        from huggingface_hub import scan_cache_dir
        info = scan_cache_dir()
        return any(r.repo_id == repo_id for r in info.repos)
    except Exception:
        return False


def status(key: str) -> str:
    """``ready`` if the repo is in the HF cache, else ``needs_download``.

    vLLM fetches an uncached repo automatically on first serve, so
    ``needs_download`` is selectable — it just means the first run pays the
    download. There is no "downloading" race state (vLLM owns the fetch).
    """
    model = get(key)
    return "ready" if _hf_cached(model.hf_repo) else "needs_download"


def describe() -> list[dict]:
    """Registry rows for the /api/vlm_models endpoint / UI picker."""
    return [
        {
            "key": m.key,
            "label": m.label,
            "hf_repo": m.hf_repo,
            "status": status(m.key),
            "notes": m.notes,
            "approx_gb": m.approx_gb,
        }
        for m in _REGISTRY.values()
    ]
