from dataclasses import replace

import pytest

from hipc_attention import BlockCSR, Config, DemoCosts, Limits, Profile, Record, schedule
from hipc_attention.hypergraph import Hypergraph, Net
from hipc_attention.planner import best_split, crossover, intervals


def test_csr_errors():
    with pytest.raises(ValueError, match="duplicate"):
        BlockCSR(8, 8, 8, 8, (0, 2), (0, 0))
    with pytest.raises(ValueError, match="out of range"):
        BlockCSR(8, 8, 8, 8, (0, 1), (1,))
    with pytest.raises(ValueError):
        BlockCSR.from_mask([[1, 2]], bq=2, bk=2)


def test_intervals():
    for d in range(1, 30):
        for p in range(1, d + 1):
            cuts = intervals(d, p)
            assert [k for a, b in cuts for k in range(a, b)] == list(range(d))
            lengths = [b - a for a, b in cuts]
            assert max(lengths) - min(lengths) <= 1


def test_crossover_and_strict_comparison(tmp_path):
    table = Profile(
        {},
        {
            "single:4": Record(8),
            "single:6": Record(5),
            "partial:1": Record(1),
            "partial:2": Record(2),
            "partial:3": Record(3),
            "reduce:2": Record(2),
            "reduce:4": Record(3),
        },
        origin="unit-test",
    )
    cfg = Config(splits=(2, 4))
    assert best_split(4, table, cfg) == (4, 2)
    assert crossover([4, 6], table, cfg) == 4
    layout = BlockCSR.from_rows([range(4), range(6)], nq=2, nk=6, bq=1, bk=1)
    plan = schedule(layout, table, cfg)
    assert [(g.row, g.count) for g in plan.reductions] == [(0, 2)]
    table.save(tmp_path / "profile.json")
    assert Profile.load(tmp_path / "profile.json") == table
    assert schedule(layout, table, replace(cfg, splits=())).state_count == 0


def test_feasibility_filters():
    r = Record(0.2, shared_bytes=4096, registers_per_thread=80, warps=4)
    assert not Limits(shared_bytes=1024).permits(r)
    assert not Limits(min_occupancy=0.5).permits(r)
    assert not Limits().permits(replace(r, feasible=False))
    assert Limits(max_warps=4).permits(r)


def test_hyperedge_penalty_and_capacity():
    graph = Hypergraph((2, 3, 4, 5), [Net("row", 0, (0, 1), 7), Net("kv", 1, (1, 2, 3), 4)])
    assert graph.objective([(0, 1), (2, 3)]) == 3 + 5 + 4
    assert graph.objective([(0,), (1,), (2,), (3,)]) == 2 + 3 + 4 + 5 + 7 + 8
    initial = graph.partition(2, passes=0)
    result = graph.partition(2)
    assert graph.objective(result) <= graph.objective(initial)
    assert sorted(i for wave in result for i in wave) == [0, 1, 2, 3]
    assert max(map(len, result)) <= 2


@pytest.mark.parametrize("mode", ["hypergraph", "pairwise", "rowwise"])
def test_every_block_once(mode):
    rows = [[1], [1, 2], list(range(12)), [], [3], [1]]
    layout = BlockCSR.from_rows(rows, nq=6, nk=12, bq=1, bk=1)
    plan = schedule(layout, DemoCosts(), Config(mode=mode, slots=4))
    covered = [[] for _ in rows]
    slots = []
    for wave in plan.waves:
        assert sum(len(t.chunks) for t in wave) <= 4
        for task in wave:
            for c in task.chunks:
                covered[c.row].extend(range(c.start, c.end))
                if c.slot >= 0:
                    assert task.op == "partial"
                    slots.append(c.slot)
                if task.op == "fused":
                    assert c.start == 0 and c.end == len(rows[c.row])
    assert sorted(slots) == list(range(plan.state_count))
    assert [sorted(row) for row in covered] == [list(range(len(row))) for row in rows]
    if mode == "rowwise":
        assert all(t.op == "single" for w in plan.waves for t in w)


def test_fusion_requires_positive_savings():
    layout = BlockCSR.from_mask([[1], [1]], bq=1, bk=1)
    table = Profile({}, {"single:1": Record(2), "fused:1,1": Record(4)}, origin="unit-test")
    assert schedule(layout, table).summary()["fused"] == 0
    table.records["fused:1,1"] = Record(3)
    assert schedule(layout, table).summary()["fused"] == 1
