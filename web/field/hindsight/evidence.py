"""Archive schema v1. No ground truth, final votes, alliance or inferred slot colors."""

from dataclasses import dataclass
from math import dist

SCHEMA = 1


@dataclass(frozen=True)
class Config:
    version: str = "archive-2"
    max_speed: float = 6.0
    slack: float = 0.65
    step_m: float = 2.5
    birth_dist_m: float = 2.0
    max_gap: float = 1.25
    duplicate_m: float = 0.20
    encounter_m: float = 1.35
    middle_s: float = 0.35
    max_wait: float = 0.035
    velocity_span: float = 0.35
    motion: float = 1.3
    gap: float = 0.85
    coast: float = 0.15
    birth: float = 1.0
    death: float = 1.0
    discard: float = 4.0
    digits: float = 4.0
    lineup: float = 1.0
    burst_s: float = 0.5
    burst_cap: float = 5.0
    min_reads: int = 2
    link_margin: float = 0.08
    team_margin: float = 0.3
    budget_s: float = 300.0


@dataclass(frozen=True)
class Sample:
    frame: int
    fps: float
    index: int
    clock: tuple | None

    @property
    def seconds(self):
        return self.frame / self.fps


@dataclass(frozen=True)
class Observation:
    sample: Sample
    ordinal: int
    slot: str
    xy: tuple[float, float]
    state: str | None = None
    raw: tuple[str, ...] = ()
    view: str | None = None

    @property
    def key(self):
        return self.sample.frame, self.ordinal


@dataclass(frozen=True)
class Boundary:
    frame: int
    slot: str
    reason: str
    exact: bool


@dataclass(frozen=True)
class Assignment:
    slot: str
    start: int
    end: int
    team: str | None
    source: str


@dataclass(frozen=True)
class Fragment:
    id: int
    rows: tuple[Observation, ...]
    reasons: tuple[str, ...]

    @property
    def first(self):
        return self.rows[0]

    @property
    def last(self):
        return self.rows[-1]


@dataclass(frozen=True, order=True)
class Link:
    left: int
    right: int
    cost: float


@dataclass(frozen=True)
class Read:
    fragment: int
    team: str
    weight: float
    ref: str
    burst: str
    start: int
    end: int
    source: str = "window_digits"


def reachable(a, b, cfg):
    dt = b.sample.seconds - a.sample.seconds
    return dt > 0 and dist(a.xy, b.xy) <= cfg.slack + cfg.max_speed * dt
