"""Match-order parsing and calibration-epoch selection (pure, no IO).

Match order is the FRC convention parsed from the match key — qual before playoff,
then ascending set/match number — NOT wall-clock time. Calibrations are anchored to
a start match and apply forward in this order until the next epoch.
"""
from __future__ import annotations
from functools import lru_cache

from web.domain_api import call


@lru_cache(maxsize=4096)
def match_sort_key(match_key: str) -> tuple:
    """Unknown match keys sort after all qualification and playoff matches."""
    return tuple(call("match_rank", match_key or ""))


SEGMENT_METHOD = "auto_segment"


def is_segment_version(v) -> bool:
    """A camera_segments version (source.method "auto_segment"): the calibration of
    one steady segment of ONE match, before a mid-match camera move. It is loaded
    by version id only (job slices, HUD) and never becomes an epoch."""
    return ((v or {}).get("source") or {}).get("method") == SEGMENT_METHOD


def is_mid_match_version(v, match_key) -> bool:
    """A version adopted for a LATER steady segment of ``match_key`` (camera_segments:
    the last segment's adoption is anchored at the match it moved in, with
    ``source.segment``). It describes the post-move framing, so it covers the NEXT
    match but not the start of a re-run of ``match_key`` itself."""
    seg = ((v or {}).get("source") or {}).get("segment") or {}
    return bool(match_key) and seg.get("match_key") == match_key


def _select(versions, match_key, at_start):
    versions = list(versions or ())
    if not versions:
        return None
    epochs = []
    for item in versions:
        v = item or {}
        source = v.get("source") or {}
        epochs.append({
            "start": v.get("start_match"),
            "created": str(v.get("created_at") or ""),
            "version": str(v.get("version_id") or ""),
            "method": source.get("method") or "",
            "adopted": (source.get("segment") or {}).get("match_key") or "",
        })
    index = call("epoch", {"epochs": epochs, "key": match_key, "at_start": at_start})
    return versions[index] if index < len(versions) else None


def select_start_epoch(versions, match_key):
    """Select a start-of-match calibration before a camera move during this match."""
    return _select(versions, match_key, True)


def select_epoch(versions, match_key):
    """Select the applicable calibration, preserving the original Python object."""
    return _select(versions, match_key, False)
