"""From Block-CSR to an inspectable multi-kernel schedule S = (T, pi, rho)."""

from dataclasses import asdict, dataclass
from itertools import combinations
from math import isfinite
from pathlib import Path
from time import perf_counter
import json

from .costs import Limits
from .hypergraph import build_graph
from .layout import BlockCSR


@dataclass(frozen=True)
class Config:
    slots: int = 16
    splits: tuple[int, ...] = (2, 4, 8)
    light_degree: int = 2
    max_fused: int = 2
    refinement_passes: int = 2
    neighborhood: int = 32
    mode: str = "hypergraph"
    limits: Limits = Limits()

    def __post_init__(self):
        if self.slots < 1 or self.light_degree < 0 or not 1 <= self.max_fused <= 4:
            raise ValueError("invalid slot or fusion limit")
        if self.neighborhood < 1 or self.refinement_passes < 0:
            raise ValueError("invalid refinement parameters")
        if any(type(p) is not int or p < 2 for p in self.splits):
            raise ValueError("split counts must be integers >= 2")
        if self.mode not in ("hypergraph", "pairwise", "rowwise"):
            raise ValueError("invalid scheduling mode")


@dataclass(frozen=True)
class Chunk:
    row: int
    start: int
    end: int
    slot: int = -1  # -1 writes a final output, otherwise writes a partial state


@dataclass(frozen=True)
class Task:
    op: str
    chunks: tuple[Chunk, ...]


@dataclass(frozen=True)
class Group:
    row: int
    first_slot: int
    count: int


@dataclass(frozen=True)
class Plan:
    layout: BlockCSR
    waves: tuple[tuple[Task, ...], ...]
    reductions: tuple[Group, ...]
    threshold: int | None
    objective: float
    units: str
    origin: str
    signature: dict
    config: Config
    planning_ms: dict

    @property
    def state_count(self):
        return sum(g.count for g in self.reductions)

    def summary(self):
        tasks = [task for wave in self.waves for task in wave]
        return dict(
            rows=self.layout.nrows,
            nnz=len(self.layout.col_idx),
            threshold_blocks=self.threshold,
            waves=len(self.waves),
            single=sum(t.op == "single" for t in tasks),
            fused=sum(t.op == "fused" for t in tasks),
            partial=self.state_count,
            reduce=len(self.reductions),
            objective=self.objective,
            units=self.units,
            origin=self.origin,
            planning_ms=self.planning_ms,
        )

    def save(self, path):
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(asdict(self), indent=2, allow_nan=False) + "\n")


def intervals(d, p):
    if not 1 <= p <= d:
        raise ValueError("a split must cover nonempty intervals")
    return tuple((i * d // p, (i + 1) * d // p) for i in range(p))


def best_split(d, costs, cfg):
    """Equation 5, then break exact ties by the smaller number of states."""
    best = (float("inf"), 1)
    for p in cfg.splits:
        if p > d:
            continue
        critical = max(costs.cost("partial", b - a, limits=cfg.limits) for a, b in intervals(d, p))
        best = min(best, (critical + costs.cost("reduce", p, limits=cfg.limits), p))
    return best


def crossover(degrees, costs, cfg):
    """First profitable profiled degree for this shape family, inclusive."""
    for d in sorted(set(degrees)):
        single = costs.cost("single", d, limits=cfg.limits)
        if d > 0 and isfinite(single) and best_split(d, costs, cfg)[0] < single:
            return d
    return None


def decompose(layout, costs, cfg):
    degrees = [b - a for a, b in zip(layout.row_ptr, layout.row_ptr[1:])]
    candidates = set(degrees) - {0}
    if hasattr(costs, "records"):
        candidates.update(int(k.split(":")[1]) for k in costs.records if k.startswith("single:"))
    threshold = crossover(candidates, costs, cfg) if cfg.mode != "rowwise" else None
    groups, chunks, weights, row_costs = [], [], [], {}
    slot = 0
    for r, d in enumerate(degrees):
        if not d:  # the output buffer starts at zero
            continue
        single = costs.cost("single", d, limits=cfg.limits)
        if not isfinite(single):
            raise ValueError(f"missing or infeasible single:{d}, profile this configuration")
        if threshold is not None and d >= threshold:
            time, count = best_split(d, costs, cfg)
            if time < single:
                groups.append(Group(r, slot, count))
                row_costs[r] = costs.cost("reduce", count, limits=cfg.limits)
                for a, b in intervals(d, count):
                    chunks.append(Chunk(r, a, b, slot))
                    weights.append(costs.cost("partial", b - a, limits=cfg.limits))
                    slot += 1
                continue
        chunks.append(Chunk(r, 0, d))
        weights.append(single)
    return chunks, weights, row_costs, tuple(groups), threshold


def fuse(wave, chunks, weights, costs, cfg):
    """Algorithm 3. Bins contain complete rows from one wave only."""
    light = [i for i in wave if chunks[i].slot < 0 and chunks[i].end <= cfg.light_degree]
    bins = []
    if cfg.mode != "rowwise":
        for n in range(2, min(cfg.max_fused, len(light)) + 1):
            for ids in combinations(light, n):
                sizes = [chunks[i].end for i in ids]
                latency = costs.cost("fused", *sizes, limits=cfg.limits)
                saving = sum(weights[i] for i in ids) - latency
                if saving > 0:
                    bins.append((-saving / n, ids))
    used, tasks = set(), []
    for _, ids in sorted(bins):
        if used.isdisjoint(ids):
            tasks.append(Task("fused", tuple(chunks[i] for i in ids)))
            used.update(ids)
    for i in wave:
        if i not in used:
            c = chunks[i]
            tasks.append(Task("partial" if c.slot >= 0 else "single", (c,)))
    return tuple(tasks)


def schedule(layout, costs, config=Config()):
    for field in ("bq", "bk"):
        if field in costs.signature and costs.signature[field] != getattr(layout, field):
            raise ValueError("profile block sizes do not match this mask")
    start = perf_counter()
    chunks, weights, row_costs, groups, threshold = decompose(layout, costs, config)
    decomposed = perf_counter()
    graph = build_graph(layout, chunks, weights, row_costs, costs.reload_cost)
    if config.mode == "pairwise":
        graph = graph.pairwise()
    if config.mode == "rowwise":
        ids = [
            tuple(range(i, min(len(chunks), i + config.slots)))
            for i in range(0, len(chunks), config.slots)
        ]
    else:
        ids = graph.partition(config.slots, config.refinement_passes, config.neighborhood)
    objective = graph.objective(ids)
    placed = perf_counter()
    waves = tuple(fuse(w, chunks, weights, costs, config) for w in ids)
    finished = perf_counter()
    timings = {
        "decomposition": (decomposed - start) * 1000,
        "placement": (placed - decomposed) * 1000,
        "fusion": (finished - placed) * 1000,
    }
    return Plan(
        layout,
        waves,
        groups,
        threshold,
        objective,
        costs.units,
        costs.origin,
        costs.signature,
        config,
        timings,
    )
