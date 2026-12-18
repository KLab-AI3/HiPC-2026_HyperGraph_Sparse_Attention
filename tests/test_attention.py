import pytest
import torch

from hipc_attention import (
    BlockCSR,
    Config,
    DemoCosts,
    dense_reference,
    execute,
    prepare,
    profile,
    schedule,
)
from hipc_attention.patterns import workload


def data(device="cpu", dtype=torch.float32):
    torch.manual_seed(10)
    layout = BlockCSR.from_rows(
        [[0], [0, 2], range(11), [], [9, 10], [1]], nq=87, nk=169, bq=16, bk=16
    )
    tensors = [
        torch.randn(2, 2, n, d, device=device, dtype=dtype)
        for n, d in ((87, 32), (169, 32), (169, 16))
    ]
    return layout, tensors


@pytest.mark.parametrize(
    "cfg",
    [
        Config(slots=8),
        Config(mode="rowwise"),
        Config(max_fused=1),
        Config(mode="pairwise"),
        Config(slots=1),
        Config(splits=(3,)),
    ],
)
def test_semantics(cfg):
    layout, qkv = data()
    plan = schedule(layout, DemoCosts(), cfg)
    expected = dense_reference(layout, *qkv)
    for separate in (False, True):
        out = execute(plan, *qkv, separate=separate)
        torch.testing.assert_close(out, expected, atol=2e-5, rtol=2e-5)
        assert torch.all(out[:, :, 48:64] == 0)


def test_large_logits():
    layout, (q, k, v) = data(dtype=torch.float64)
    plan = schedule(layout, DemoCosts())
    out = execute(plan, q * 300, k, v)
    ref = dense_reference(layout, q * 300, k, v)
    assert plan.state_count > 1 and torch.isfinite(out).all()
    torch.testing.assert_close(out, ref, atol=1e-9, rtol=1e-9)


def test_all_empty():
    layout = BlockCSR.from_mask([[0], [0]], bq=2, bk=4)
    q = torch.ones(1, 1, 4, 8)
    plan = schedule(layout, DemoCosts())
    assert plan.waves == ()
    assert torch.equal(execute(plan, q, q, q), torch.zeros_like(q))


@pytest.mark.parametrize("name", ["longformer", "bigbird", "vision_longformer", "regionvit"])
def test_generated_masks(name):
    layout = workload(name, 128, block=16)
    assert layout == workload(name, 128, block=16)
    assert all(layout.keys(i) for i in range(layout.nrows))


def test_profile_cache(tmp_path):
    layout, qkv = data()
    path = tmp_path / "cpu.json"
    cfg = Config(slots=4)
    table = profile(layout, *qkv, config=cfg, cache=path, warmup=0, repeats=1)
    assert profile(layout, *qkv, config=cfg, cache=path, warmup=0, repeats=1) == table
    plan = schedule(layout, table, cfg)
    out = prepare(plan, *qkv)(*qkv)
    torch.testing.assert_close(out, dense_reference(layout, *qkv), atol=2e-5, rtol=2e-5)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("separate", [False, True])
def test_triton_forward(separate):
    pytest.importorskip("triton")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("SM80 or newer required")
    layout, qkv = data("cuda", torch.float16)
    plan = schedule(layout, DemoCosts(), Config(slots=8))
    with torch.inference_mode():
        out = prepare(plan, *qkv, backend="triton", separate=separate)(*qkv)
        torch.testing.assert_close(out, dense_reference(layout, *qkv), atol=3e-3, rtol=3e-3)
