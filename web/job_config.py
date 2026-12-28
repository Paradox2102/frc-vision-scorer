"""Typed registry of per-job inference knobs.

One place defining every job-scoped A/B knob: its override key, env var,
type, default, and valid range. JobConfig resolves
override > runtime setting > env > default at job creation and validates
everything up front, so a bad knob fails the submit with a clear message
instead of failing minutes into inference. Runtime settings come from the
settings UI (/api/settings) and live only until restart.

Adding a knob is one Knob line here plus reading `job.config.<name>` at the
consumption site. Module-level constants consumed at import time by helper
functions are intentionally NOT registered: listing them here would falsely
advertise them as per-job overridable.

`non_defaults()` is the A/B provenance record — everything that differs from
the code default (whether set by env or per-job override) — logged at job
start and echoed in the `complete` payload.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Any

from web import clef_reader, jev_reader, native, vlm_models
from web.domain_api import call

# Frame-denominated tracking knobs (selective_*_frames/trigger/streak,
# evict_dark_frames, dup_reap_updates, ...) and the tracker's hardcoded frame
# budgets were all tuned at sam3_track_fps 5.0 (the default until Nov 17 2026;
# now 10). Their values are
# read as "frames at this reference rate"; with frame_knobs_fps_relative ON the
# runtime objects get them rescaled to the job's actual tracking fps so each
# keeps its wall-clock duration (a 7-frame gap = 1.4 s at 5 fps AND at 10 fps).
FRAME_KNOB_REF_FPS = 5.0


def scale_frames(
    n_ref: int, fps: float, ref_fps: float = FRAME_KNOB_REF_FPS, *, min_value: int = 1
) -> int:
    """Rescale a frame count tuned at ``ref_fps`` to ``fps``, keeping its
    duration in seconds: ``max(min_value, round(n_ref * fps / ref_fps))``.

    ``n_ref <= 0`` is returned unchanged (0 conventionally means disabled /
    uncapped; a negative env sentinel is never turned into a threshold).
    At ``fps == ref_fps`` the result is exactly ``n_ref`` for any
    ``n_ref >= min_value`` (integer * 5.0 / 5.0 is exact in float). Python's
    ``round`` is round-half-to-even, matching view_stride.scale_frame_knob.
    """
    return int(
        native.call(
            "scale", [0, int(n_ref), float(fps), float(ref_fps), int(min_value)]
        )[0]
    )


# Per-update RATES tuned at ref_fps (one application per analysis / tracked
# frame) converted to the same effect per SECOND at ``fps``. Each returns its
# input unchanged (the same float object value, no arithmetic) when
# fps == ref_fps, so the 5 fps reference is byte-identical by construction.


def scale_decay(
    factor: float, fps: float, ref_fps: float = FRAME_KNOB_REF_FPS
) -> float:
    """A multiplicative retention applied once per update (velocity decay
    ``v *= d``): ``d ** (ref_fps / fps)``, so ``fps / ref_fps`` updates
    multiply to the same per-second retention. 0 (stop at once), 1 (no
    decay) and out-of-range values are returned unchanged."""
    return native.call("scale", [1, float(factor), float(fps), float(ref_fps), 0])[0]


def scale_alpha(alpha: float, fps: float, ref_fps: float = FRAME_KNOB_REF_FPS) -> float:
    """An EMA weight on the NEW sample applied once per update
    (``x = (1 - a) * x + a * new``): ``1 - (1 - a) ** (ref_fps / fps)``, so
    the OLD state's per-second retention is unchanged. 0 / 1 and
    out-of-range values are returned unchanged. (For an EMA written as the
    retention of the OLD state, use :func:`scale_decay` on that weight.)"""
    return native.call("scale", [2, float(alpha), float(fps), float(ref_fps), 0])[0]


def scale_step(step: float, fps: float, ref_fps: float = FRAME_KNOB_REF_FPS) -> float:
    """A linear increment applied once per update (confidence ramp, gate
    widening per missed update): ``step * ref_fps / fps``, the same total
    per second."""
    return native.call("scale", [3, float(step), float(fps), float(ref_fps), 0])[0]


def scale_accel_noise(
    q: float, fps: float, ref_fps: float = FRAME_KNOB_REF_FPS
) -> float:
    """Process-noise intensity of a piecewise-constant (per-step) white
    acceleration CV Kalman model (``Q = G q G^T``, ``G = [dt^2/2, dt]``): the
    velocity variance it injects per SECOND is ``q * dt``, so keeping it fixed
    as dt shrinks needs ``q * fps / ref_fps``."""
    return native.call("scale", [4, float(q), float(fps), float(ref_fps), 0])[0]


@dataclass(frozen=True)
class Knob:
    name: str  # override key / config attribute
    env: str  # environment variable for the default
    type: type  # bool | int | float | str
    default: Any
    choices: tuple | None = None
    min: float | None = None
    max: float | None = None
    section: str = "misc"  # settings-UI grouping; see KNOBS comments
    # Legacy names still accepted (Nov 2026 sam2_* -> sam3_* rename): old
    # override keys (persisted config_json / replay configs, A/B profiles,
    # runtime overrides) and old env vars (operator .env files). The canonical
    # name wins when both are given. Never listed by describe_knobs().
    aliases: tuple = ()
    env_aliases: tuple = ()
    status: str = "Supported"  # guidance for contributors, independent of default value


def _model_catalog():
    return {
        "vlm": vlm_models.DEFAULT_KEY,
        "vlm_keys": vlm_models.model_keys(),
        "clef": clef_reader.DEFAULT_MODEL,
        "clef_keys": list(clef_reader.CLEF_MODELS),
        "clef_images": clef_reader.CLEF_MAX_IMAGES,
        "clef_same": clef_reader.DEFAULT_SAME_ROBOT_MIN,
        "jev": jev_reader.DEFAULT_MODEL,
        "jev_keys": list(jev_reader.JEV_MODELS),
        "jev_threshold": jev_reader.DEFAULT_TENTATIVE_MIN_P,
    }


def _catalog():
    for row in call("catalog", _model_catalog()):
        typ = {"int": int, "bool": bool, "float": float, "str": str}[row["kind"]]
        default = row["initial"] == "True" if typ is bool else typ(row["initial"])
        yield Knob(
            row["name"],
            row["env"],
            typ,
            default,
            choices=tuple(row["choices"]) or None,
            min=json.loads(row["lower"] or "null"),
            max=json.loads(row["upper"] or "null"),
            section=row["section"],
            status=row["status"],
            aliases=tuple(row["aliases"]),
            env_aliases=tuple(row["env_aliases"]),
        )


KNOBS = list(_catalog())

_BY_NAME = {k.name: k for k in KNOBS}
# Legacy override key -> canonical knob name.
_ALIASES = {a: k.name for k in KNOBS for a in k.aliases}


def canonical_knob_name(name: str) -> str:
    """The canonical knob name for ``name`` (itself unless it is a legacy
    alias such as ``sam2_track_fps``)."""
    return _ALIASES.get(name, name)


def normalize_overrides(overrides: dict | None) -> dict:
    """Rewrite legacy alias keys in an override/config dict to canonical knob
    names. A canonical key wins over its alias when both are present; keys
    that are neither (unknown knobs, unrelated fields) pass through."""
    overrides = dict(overrides or {})
    out = {k: v for k, v in overrides.items() if k not in _ALIASES}
    for key, value in overrides.items():
        canon = _ALIASES.get(key)
        if canon is not None and canon not in out:
            out[canon] = value
    return out


def knob_default(name: str) -> Any:
    """Code default of the knob named ``name`` (canonical or legacy alias)."""
    return _BY_NAME[canonical_knob_name(name)].default


def _selections(overrides=None):
    # Snapshot each layer once. Only the names of relevant environment variables
    # cross the native boundary. Keep OS access and Python scalar conversions here.
    env = {
        name: value
        for k in KNOBS
        for name in (k.env, *k.env_aliases)
        if (value := os.getenv(name))
    }
    runtime = _runtime_overrides.copy()
    rows = call(
        "resolve_settings",
        {
            "models": _model_catalog(),
            "job": list(overrides or {}),
            "runtime": list(runtime),
            "environment": list(env),
        },
    )
    for knob, row in zip(KNOBS, rows, strict=True):
        launch = env.get(row["environment"], knob.default)
        value = {"job": overrides, "runtime": runtime}.get(row["source"])
        raw = launch if value is None else value[row["key"]]
        yield knob, launch, raw, row["source"]


# Runtime overrides set from the settings UI. They sit between per-job
# overrides and the environment: job override > runtime > env > default.
# Deliberately in-memory: a server restart returns to the launch profile
# (match nights run a known-good env profile; a persisted stale override
# silently shadowing it would be a footgun). Values stored here are already
# coerced and validated.
_runtime_overrides: dict = {}


def set_runtime_override(name: str, value: Any) -> Any:
    """Validate and set a runtime override; ``None`` clears it.

    Returns the coerced value (or None when cleared). Raises ValueError on an
    unknown knob or invalid value.
    """
    name = canonical_knob_name(name)
    knob = _BY_NAME.get(name)
    if knob is None:
        raise ValueError(
            f"unknown config knob: {name}; valid knobs: {sorted(_BY_NAME)}"
        )
    if value is None:
        _runtime_overrides.pop(name, None)
        return None
    coerced = _coerce(knob, value)
    errors = _violations([(knob, coerced)])
    if errors:
        raise ValueError(errors[name])
    _runtime_overrides[name] = coerced
    return coerced


def reset_runtime_overrides() -> None:
    _runtime_overrides.clear()


def describe_knobs() -> list[dict]:
    """Full per-knob metadata + current resolution, for the settings UI."""
    out = []
    for knob, launch_raw, raw, source in _selections():
        try:
            launch_value = _coerce(knob, launch_raw)
        except ValueError:
            launch_value = knob.default
        effective = raw if source == "runtime" else launch_value
        out.append(
            {
                "name": knob.name,
                "env": knob.env,
                "type": knob.type.__name__,
                "section": knob.section,
                "status": knob.status,
                "default": knob.default,
                "choices": list(knob.choices) if knob.choices else None,
                "min": knob.min,
                "max": knob.max,
                "launch_value": launch_value,  # what a restart returns to
                "effective": effective,
                "source": source,  # runtime | env | default
            }
        )
    return out


def _coerce(knob: Knob, value: Any) -> Any:
    if knob.type is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            return call("flag", value.strip())
        raise ValueError(f"{knob.name}: cannot interpret {value!r} as bool")
    try:
        return knob.type(value)
    except (TypeError, ValueError):
        raise ValueError(f"{knob.name}: expected {knob.type.__name__}, got {value!r}")


def _violations(values):
    candidates = []
    for knob, value in values:
        if knob.choices is None and knob.min is None and knob.max is None:
            continue
        # Bounds in the registry are finite. Preserve Python's NaN comparison
        # semantics and handle large integer overrides without a JSON overflow.
        number = 0.0
        if knob.type in (int, float):
            if isinstance(value, float) and math.isnan(value):
                continue
            number = float(max(-1e300, min(1e300, value)))
        candidates.append(
            (
                knob,
                value,
                {
                    "choices": knob.choices or (),
                    "text": str(value),
                    "number": number,
                    "lower": knob.min,
                    "upper": knob.max,
                },
            )
        )
    codes = (
        call("validate_settings", [record for _, _, record in candidates])
        if candidates
        else []
    )
    errors = {}
    for (knob, value, _), code in zip(candidates, codes, strict=True):
        if not code:
            continue
        message = {
            "choice": f"not one of {list(knob.choices or ())}",
            "low": f"below minimum {knob.min}",
            "high": f"above maximum {knob.max}",
        }[code]
        errors[knob.name] = f"{knob.name}: {value!r} is {message}"
    return errors


class JobConfig:
    """Resolved knob values for one inference job: override > env > default."""

    def __init__(self, overrides: dict | None = None):
        overrides = dict(overrides or {})
        unknown = sorted(set(overrides) - set(_BY_NAME) - set(_ALIASES))
        if unknown:
            raise ValueError(
                f"unknown config knob(s): {unknown}; valid knobs: {sorted(_BY_NAME)}"
            )
        errors, values = {}, []
        for knob, _, raw, _ in _selections(overrides):
            try:
                values.append((knob, _coerce(knob, raw)))
            except ValueError as exc:
                errors[knob.name] = str(exc)
        errors.update(_violations(values))
        if errors:
            raise ValueError(
                "; ".join(errors[k.name] for k in KNOBS if k.name in errors)
            )
        for knob, value in values:
            setattr(self, knob.name, value)

    def to_dict(self) -> dict:
        return {knob.name: getattr(self, knob.name) for knob in KNOBS}

    def non_defaults(self) -> dict:
        """Knobs that differ from the code default — the A/B provenance record."""
        return {
            knob.name: getattr(self, knob.name)
            for knob in KNOBS
            if getattr(self, knob.name) != knob.default
        }

    def __repr__(self) -> str:
        nd = self.non_defaults()
        return f"JobConfig({nd if nd else 'all defaults'})"
