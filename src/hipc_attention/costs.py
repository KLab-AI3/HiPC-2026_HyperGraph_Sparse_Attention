"""Cost interface for Algorithms 1–3. All entries in a table share units."""

from dataclasses import asdict, dataclass, field
import json
from math import isfinite
from pathlib import Path


def key(kind, sizes):
    return kind + ":" + ",".join(str(i) for i in sizes)


@dataclass(frozen=True)
class Record:
    latency: float
    shared_bytes: int | None = None
    registers_per_thread: int | None = None
    warps: int | None = None
    occupancy: float | None = None
    feasible: bool = True

    def __post_init__(self):
        if not isfinite(self.latency) or self.latency < 0:
            raise ValueError("invalid task latency")
        if self.occupancy is not None and not 0 <= self.occupancy <= 1:
            raise ValueError("occupancy must be in [0,1]")


@dataclass(frozen=True)
class Limits:
    shared_bytes: int | None = None
    registers_per_thread: int | None = None
    max_warps: int | None = None
    min_occupancy: float | None = None

    def permits(self, r):
        # A configured bound needs actual data. Unknown counters never count as zero.
        pairs = (
            (r.shared_bytes, self.shared_bytes),
            (r.registers_per_thread, self.registers_per_thread),
            (r.warps, self.max_warps),
        )
        return (
            r.feasible
            and all(b is None or (a is not None and a <= b) for a, b in pairs)
            and (
                self.min_occupancy is None
                or (r.occupancy is not None and r.occupancy >= self.min_occupancy)
            )
        )


@dataclass
class Profile:
    signature: dict
    records: dict[str, Record] = field(default_factory=dict)
    reload_cost: float = 0.0
    origin: str = "measured"
    units: str = "ms"

    def __post_init__(self):
        if self.reload_cost < 0 or not isfinite(self.reload_cost):
            raise ValueError("invalid reload cost")

    def cost(self, kind, *sizes, limits=Limits()):
        rec = self.records.get(key(kind, sizes))
        return rec.latency if rec is not None and limits.permits(rec) else float("inf")

    def save(self, path):
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(asdict(self), indent=2, sort_keys=True, allow_nan=False) + "\n")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        data["records"] = {k: Record(**v) for k, v in data["records"].items()}
        return cls(**data)


class DemoCosts:
    """Dimensionless teaching policy. Never exported as a measured device profile."""

    signature = {}
    units = "demo units"
    origin = "illustrative"
    reload_cost = 0.25

    def cost(self, kind, *sizes, limits=Limits()):
        if limits != Limits():
            raise ValueError("resource filtering requires a measured profile")
        if kind == "single":
            return 1.0 + sizes[0]
        if kind == "partial":
            return 1.5 + sizes[0]
        if kind == "reduce":
            return 0.5 + 0.5 * sizes[0]
        if kind == "fused":
            return 1.0 + sum(sizes)
        raise KeyError(kind)
