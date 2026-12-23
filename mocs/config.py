"""Settings of the training recipe, one field per design choice, with the values of the reported recipe as defaults."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import yaml

from .core.profile import Profile
from .core.projection import SolverOptions

TARGETS = (
    "control",  # the host's released target
    "ladder",  # quality ladder of the host's assigned pair
    "astar",  # maximum-weight assignment, ties by score
    "asharp",  # maximum-weight assignment nearest the predictions
    "greedy",  # self-consistent target T*
    "lp_order",  # LP-order rounding of the projection
    "step_deviation",  # local search over the oracle's trajectory
    "projection",  # certified projection T# (MOCS)
)
SECOND = (
    "none",
    "free",  # MOCS-2: free object of the primaries' reference list
    "unassigned",  # an object the reference matching leaves unassigned
    "nearest",  # the most similar gate object
    "assignment",  # partner of the assignment over the enlarged set, else the nearest unassigned gate object
)
SORTING = ("none", "listmle", "within_image", "pooled")


@dataclass(frozen=True)
class MOCSConfig:
    """Everything the criterion needs to know beyond the host's own hyperparameters."""

    # target
    profile: str = "ap"
    target: str = "projection"
    strict: bool = False
    # candidates
    floor: float = 1e-3
    cap: int = 1000
    union: bool = True
    # classification
    sorting: str = "pooled"
    sort_weight: float = 0.2
    sort_width: float = 0.5
    background_ratio: int = 4
    memory: int = 8
    normalizer: str = "batch"
    # regression
    regress_carriers: bool = True
    hinge_weight: float = 1.0
    hinge_margin: float = 0.02
    # coupling
    gamma: float = 0.1
    # second hypothesis
    second: str = "none"
    gate: float = 0.3
    second_box_weight: float = 1.0
    # stage D
    teacher: str = ""
    teacher_share: float = 0.5
    # solver
    node_cap: int = 200
    time_cap: float = 0.020
    workers: int = 8

    def __post_init__(self) -> None:
        for name, allowed in (("target", TARGETS), ("second", SECOND), ("sorting", SORTING), ("normalizer", ("batch", "image"))):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name}={getattr(self, name)!r} is not one of {allowed}")
        if self.second == "assignment" and self.target not in ("astar", "asharp"):
            raise ValueError("second='assignment' belongs to the assignment targets")
        if self.target == "control" and self.second != "none":
            raise ValueError("the released target has no level for a second hypothesis")
        Profile.named(self.profile)

    # -- views ----------------------------------------------------------------------------------------------------
    @property
    def omega(self) -> Profile:
        return Profile.named(self.profile)

    @property
    def solver(self) -> SolverOptions:
        return SolverOptions(node_cap=self.node_cap, time_cap=self.time_cap)

    @property
    def matching_family(self) -> bool:
        """Whether levels come from chains of bases rather than from one assignment."""
        return self.target in ("greedy", "lp_order", "step_deviation", "projection")

    @property
    def has_second(self) -> bool:
        return self.second != "none"

    # -- files ----------------------------------------------------------------------------------------------------
    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "MOCSConfig":
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"unknown settings {unknown}; known settings are {sorted(known)}")
        return cls(**values)

    @classmethod
    def load(cls, path: str | Path, **overrides: Any) -> "MOCSConfig":
        """Read the ``mocs`` section of a YAML file (or the whole file when it has no such section)."""
        raw = yaml.safe_load(Path(path).read_text()) or {}
        return cls.from_dict({**raw.get("mocs", raw), **overrides})

    def save(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump({"mocs": asdict(self)}, sort_keys=False))

    def with_(self, **changes: Any) -> "MOCSConfig":
        return replace(self, **changes)
