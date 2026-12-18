"""Weighted row and K/V nets with a capacity-constrained, two-level partitioner."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import fsum


@dataclass(frozen=True)
class Net:
    kind: str
    index: int
    pins: tuple[int, ...]
    weight: float


@dataclass
class Hypergraph:
    weights: tuple[float, ...]
    nets: list[Net]

    def __post_init__(self):
        self.incident = [set() for _ in self.weights]
        for i, edge in enumerate(self.nets):
            for v in edge.pins:
                self.incident[v].add(i)

    def objective(self, waves):
        """Equation 6. Works on partial assignments too."""
        tails = fsum(max((self.weights[v] for v in w), default=0) for w in waves)
        degree = Counter()
        for w in waves:
            degree.update({e for v in w for e in self.incident[v]})
        return tails + fsum(self.nets[e].weight * (n - 1) for e, n in degree.items())

    def pairwise(self, max_pairs=1_000_000):
        """Exact weighted clique expansion for the Graph ablation."""
        if sum(len(e.pins) * (len(e.pins) - 1) // 2 for e in self.nets) > max_pairs:
            raise ValueError("pairwise expansion exceeds limit, use a smaller mask")
        weights = defaultdict(float)
        for e in self.nets:
            for pair in combinations(e.pins, 2):
                weights[pair] += e.weight / (len(e.pins) - 1)
        return Hypergraph(
            self.weights, [Net("pair", i, p, w) for i, (p, w) in enumerate(weights.items())]
        )

    def _coarsen(self, capacity, neighborhood):
        rating = defaultdict(float)
        if capacity > 1:
            for e in self.nets:
                n = len(e.pins)
                if n <= 1 or not e.weight:
                    continue
                # Bound pair discovery on very large global nets. The objective
                # and all placement deltas still use every original pin.
                for i, u in enumerate(e.pins):
                    for v in e.pins[i + 1 : i + 1 + neighborhood]:
                        rating[u, v] += e.weight / (n - 1)
        matched, groups = set(), []
        for u, v in sorted(rating, key=lambda p: (-rating[p], p)):
            if u not in matched and v not in matched:
                groups.append((u, v))
                matched.update((u, v))
        groups.extend((v,) for v in range(len(self.weights)) if v not in matched)
        return sorted(groups, key=lambda g: (-max(self.weights[v] for v in g), g))

    def partition(self, capacity, passes=2, neighborhood=32):
        """Algorithm 2. The capacity of a supernode equals its fine CTA count."""
        waves, tails, counts = [], [], []
        touched = [set() for _ in self.nets]
        where = {}
        costs = [e.weight for e in self.nets]

        def add(v, w):
            where[v] = w
            waves[w].add(v)
            tails[w] = max(tails[w], self.weights[v])
            for e in self.incident[v]:
                counts[w][e] += 1
                touched[e].add(w)

        for group in self._coarsen(capacity, neighborhood):
            edges = {e for v in group for e in self.incident[v] if touched[e]}
            latency = max(self.weights[v] for v in group)
            opening = latency + fsum(costs[e] for e in edges)
            best = (opening, len(waves))
            for w, wave in enumerate(waves):
                if len(wave) + len(group) <= capacity:
                    delta = max(0, latency - tails[w]) + fsum(
                        costs[e] for e in edges if not counts[w][e]
                    )
                    best = min(best, (delta, w))
            w = best[1]
            if w == len(waves):
                waves.append(set())
                tails.append(0.0)
                counts.append(Counter())
            for v in group:
                add(v, w)

        for _ in range(passes):
            moved = False
            for v, weight in enumerate(self.weights):
                a = where[v]
                edges = self.incident[v]
                adjacent = {w for e in edges for w in touched[e] if w != a}
                if not adjacent:
                    continue
                new_tail = max((self.weights[u] for u in waves[a] if u != v), default=0)
                removed = tails[a] - new_tail + fsum(costs[e] for e in edges if counts[a][e] == 1)
                best = (0.0, a)
                for b in sorted(adjacent):
                    if len(waves[b]) >= capacity:
                        continue
                    added = max(0, weight - tails[b]) + fsum(
                        costs[e] for e in edges if not counts[b][e]
                    )
                    best = min(best, (added - removed, b))
                if best[0] < -1e-12:
                    waves[a].remove(v)
                    tails[a] = new_tail
                    for e in edges:
                        counts[a][e] -= 1
                        if not counts[a][e]:
                            touched[e].remove(a)
                    add(v, best[1])
                    moved = True
            if not moved:
                break
        return [tuple(sorted(w)) for w in waves if w]


def build_graph(layout, chunks, weights, row_costs, reload_cost):
    row, kv = defaultdict(list), defaultdict(list)
    for i, c in enumerate(chunks):
        row[c.row].append(i)
        base = layout.row_ptr[c.row]
        for k in layout.col_idx[base + c.start : base + c.end]:
            kv[k].append(i)
    nets = [Net("row", r, tuple(v), row_costs.get(r, 0.0)) for r, v in row.items()]
    nets.extend(Net("kv", k, tuple(v), reload_cost) for k, v in sorted(kv.items()))
    return Hypergraph(tuple(weights), nets)
