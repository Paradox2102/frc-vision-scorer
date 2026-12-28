"""Field season registry: which field an event is played on.

The pipeline used to hard-code the 2026 field ("2026-rebuilt-welded"). An event's
season now follows its year (the first 4 characters of the TBA event key), so a
2025 event calibrates against the 2025 AprilTag layout, draws the 2025 wireframe,
builds 2025 structures and searches the 2025 match clock.

  season_for_event("2025hop")   -> the 2025 REEFSCAPE season (welded layout)
  season_for_event(None / "")   -> the 2026 default (no event: today's behaviour)
  season_for_event("test")      -> the 2026 default (key carries no year)
  season_for_event("2019txho")  -> a season with NO tag layout: auto-calibration
                                   fails with "no AprilTag layout for 2019 ..."

An event can carry an override in web/uploads/field_season_<event>.json (same
upload dir as the per-event composite layouts, so tests redirect it the same way):
{"year": 2025, "variant": "andymark"} plays the event on another year's field
and/or the AndyMark tag-layout variant. Welded is the default variant.

``season_for_layout(stem)`` maps a tag-layout stem (CameraCalibration.field_season,
FieldModel.season) back to its season so drawing / structure code can dispatch.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from functools import lru_cache

from web.domain_api import call
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

DEFAULT_YEAR = 2026
DEFAULT_LAYOUT = "2026-rebuilt-welded"

WIREFRAME_DIR = Path(__file__).resolve().parents[2] / "data" / "field" / "wireframes"

# structure kinds: what fixed structures (no-robot zones, occluders, radar shapes)
# a season's field has. None -> no structures; the pipeline still runs.
STRUCTURE_2026_HUB = "2026_hub"
STRUCTURE_2025_REEF = "2025_reef"

VARIANTS = ("welded", "andymark")


class SeasonError(ValueError):
    """Bad override input (unknown year / variant)."""


@dataclass(frozen=True)
class Season:
    year: int
    name: str
    tag_layout: Optional[str]            # data/field/<stem>.json, None = no AprilTags
    tag_layout_andymark: Optional[str]   # AndyMark-field variant, if one exists
    wireframe: Optional[str]             # data/field/wireframes/<stem>.json, or None
    auto_s: float
    teleop_s: float
    endgame_s: float
    structures: Optional[str]            # STRUCTURE_* or None
    field_m: Optional[tuple] = None      # (length, width) of the welded field
    known: bool = True                   # False: year not in the registry
    # The broadcast re-tiles the camera row when the endgame starts (2025 Champs:
    # the two reef cameras narrow and a barge view appears at 0:20). Auto-
    # calibration then aggregates / motion-checks / validates only BEFORE the
    # endgame, instead of treating the switch as a camera move.
    endgame_layout_switch: bool = False
    variant: str = "welded"
    source: str = "year"                 # "year" | "default" | "override"
    tag_family: str = "tag36h11"         # pupil_apriltags family ("tag16h5" in 2023)
    tag_size_m: float = 0.1651           # inner black-square edge length (6.5 in; 6.0 in in 2023)

    @property
    def has_tags(self) -> bool:
        return bool(self.tag_layout)

    def public(self) -> dict:
        """JSON-able summary for API responses."""
        return {"year": self.year, "name": self.name, "tag_layout": self.tag_layout,
                "variant": self.variant, "has_tags": self.has_tags,
                "tag_family": self.tag_family, "tag_size_m": self.tag_size_m,
                "wireframe": self.wireframe, "structures": self.structures,
                "auto_s": self.auto_s, "teleop_s": self.teleop_s,
                "endgame_s": self.endgame_s, "known": self.known, "source": self.source,
                "endgame_layout_switch": self.endgame_layout_switch,
                "has_andymark": bool(self.tag_layout_andymark)}


def _decode(item):
    if item is None:
        return None
    if item["field_m"] is not None:
        item["field_m"] = tuple(item["field_m"])
    return Season(**item)


SEASONS = {item["year"]: _decode(item) for item in call("seasons", {})}


def _select(year=None, event="", layout=False, variant="welded", override=False):
    return _resolve(tuple(SEASONS.values()), year, event, layout, variant, override)


@lru_cache(maxsize=256)
def _resolve(seasons, year, event, layout, variant, override):
    return _decode(call("season", {"year": year, "event": event, "layout": layout,
                                   "variant": variant, "override_set": override,
                                   "seasons": [asdict(s) for s in seasons]}))


def season_for_year(year: int, variant: str = "welded") -> Season:
    return _select(int(year), variant=str(variant))


def default_season() -> Season:
    return _select()


def event_year(event_key) -> Optional[int]:
    return call("year", str(event_key or ""))


# ----------------------------------------------------------------- per-event override

def _store_helpers():
    # composite_layout._upload_dir reads store.UPLOAD_DIR at call time so tests
    # that point it at a tmp dir also redirect overrides
    from web.field.composite_layout import _safe, _upload_dir
    return _safe, _upload_dir


def override_path(event_key: str) -> Path:
    _safe, _upload_dir = _store_helpers()
    return _upload_dir() / f"field_season_{_safe(event_key)}.json"


def load_override(event_key) -> Optional[dict]:
    _safe, _ = _store_helpers()
    if not event_key or not _safe(event_key):
        return None
    p = override_path(event_key)
    if not p.is_file():
        return None
    try:
        rec = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) else None


def save_override(event_key: str, year: Optional[int] = None,
                  variant: str = "welded") -> Path:
    """Persist {"year", "variant"} for ``event_key``. ``year`` None keeps the key's
    own year (a variant-only override)."""
    _safe, _ = _store_helpers()
    if not event_key or not _safe(event_key):
        raise SeasonError(f"bad event key {event_key!r}")
    if variant not in VARIANTS:
        raise SeasonError(f"variant must be one of {VARIANTS}, got {variant!r}")
    if year is not None:
        year = int(year)
        if year not in SEASONS:
            raise SeasonError(f"no field data for {year}; known: {sorted(SEASONS)}")
        if variant == "andymark" and not SEASONS[year].tag_layout_andymark:
            raise SeasonError(f"{year} has no AndyMark layout")
    rec = {"event_key": event_key, "year": year, "variant": variant,
           "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    p = override_path(event_key)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    os.replace(tmp, p)
    return p


def clear_override(event_key: str) -> bool:
    _safe, _ = _store_helpers()
    if not event_key or not _safe(event_key):
        return False
    p = override_path(event_key)
    if p.is_file():
        p.unlink()
        return True
    return False


# ------------------------------------------------------------------------- resolve

def season_for_event(event_key) -> Season:
    """The season ``event_key`` is played on: its override, else its key's year,
    else (no event / no year in the key) the 2026 default."""
    rec = (load_override(event_key) if event_key else None) or {}
    try:
        year = int(rec["year"]) if rec.get("year") is not None else None
    except (TypeError, ValueError):
        rec, year = {}, None
    return _select(year, str(event_key or ""), variant=str(rec.get("variant")), override=bool(rec))


def layout_for_event(event_key) -> Optional[str]:
    """The tag-layout stem for ``event_key`` (None: its season has no AprilTags)."""
    return season_for_event(event_key).tag_layout


def no_layout_reason(season: Season) -> str:
    return f"no AprilTag layout for {season.year} — calibrate manually"


def season_for_layout(stem) -> Optional[Season]:
    """The season a tag-layout stem belongs to (exact registry match first, then the
    stem's year prefix). ``""``/None -> None (a FieldModel built by hand)."""
    return _select(event=str(stem or ""), layout=True)


def structure_kind(field_model) -> Optional[str]:
    """Which fixed structures ``field_model``'s field has. A FieldModel without a
    season (constructed by hand, e.g. in tests) keeps the historical 2026 hub
    behaviour; a season we do not know has none."""
    stem = getattr(field_model, "season", "") or ""
    if not stem:
        return STRUCTURE_2026_HUB
    s = season_for_layout(stem)
    return s.structures if s is not None else None


def is_2026(field_model) -> bool:
    return structure_kind(field_model) == STRUCTURE_2026_HUB


# ------------------------------------------------------------------------ wireframe

_WIREFRAME_CACHE: dict = {}


def load_wireframe(stem) -> Optional[dict]:
    """{group: (N, 6) float array of [x0,y0,z0,x1,y1,z1]} from
    data/field/wireframes/<stem>.json (cached), or None when there is none."""
    if not stem:
        return None
    if stem in _WIREFRAME_CACHE:
        return _WIREFRAME_CACHE[stem]
    out = None
    p = WIREFRAME_DIR / f"{stem}.json"
    if p.is_file():
        try:
            import numpy as np
            data = json.loads(p.read_text())
            out = {}
            for name, segs in (data.get("groups") or {}).items():
                arr = np.asarray(segs, float).reshape(-1, 6)
                out[name] = arr
        except (OSError, ValueError):
            out = None
    _WIREFRAME_CACHE[stem] = out
    return out


def wireframe_for(field_model) -> Optional[dict]:
    """The GLB wireframe groups for ``field_model``'s season, or None."""
    s = season_for_layout(getattr(field_model, "season", "") or "")
    if s is None:
        return None
    # a variant layout (andymark) uses its own wireframe when one exists
    stem = getattr(field_model, "season", "")
    if (WIREFRAME_DIR / f"{stem}.json").is_file():
        return load_wireframe(stem)
    return load_wireframe(s.wireframe)
