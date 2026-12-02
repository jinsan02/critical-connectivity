"""Router 0 분배 강제 (P3b, prereg-v2 H8) — src/models/cross_model.py ``force_k``."""

from pathlib import Path

import pytest
import torch

from src.models import build_model, load_config

ROOT = Path(__file__).resolve().parents[1]
P = 97


def small(**kw):
    c = load_config(ROOT / "configs" / "model" / "cross_model.yaml")
    c.update({"d_model": 32, "n_heads": 2, "d_ff": 64, "density": 0.0, "impl": "batched"})
    c.update(kw)
    return c


def tokens(n=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    ab = torch.randint(0, P, (n, 2), generator=g)
    return torch.cat([ab, torch.full((n, 1), P)], dim=1)


def route0(model, x):
    return model.forward_with_info(x)[1].path[:, 0]


@pytest.mark.parametrize("k", [1, 2, 8])
def test_forced_choice_spreads_over_k_chains(k):
    m = build_model(small(force_k=k, force_steps=3), P)
    m.train()
    x = tokens()
    with torch.enable_grad():
        first = route0(m, x)
    assert set(first.tolist()) == set(range(k))
    want = (x[:, 0] * 31 + x[:, 1]) % k
    assert torch.equal(first, want)


def test_force_counts_only_grad_forwards_and_releases():
    m = build_model(small(force_k=1, force_steps=2), P)
    x = tokens()
    m.train()
    with torch.no_grad():
        route0(m, x)  # 평가 forward 는 세지 않는다
    assert int(m.force_count) == 0
    with torch.enable_grad():
        assert route0(m, x).eq(0).all()
        assert route0(m, x).eq(0).all()
        released = route0(m, x)  # 세 번째: 강제 끝
    assert int(m.force_count) == 3
    free = build_model(small(), P)
    free.train()
    with torch.enable_grad():
        assert torch.equal(released, route0(free, x))


def test_gate_keeps_router_gradient():
    m = build_model(small(force_k=2, force_steps=10), P)
    m.train()
    logits, info = m.forward_with_info(tokens(64))
    (logits.sum() + info.gates.sum()).backward()
    assert m.routers[0].proj.weight.grad.abs().sum() > 0


def test_without_force_state_dict_unchanged():
    a = build_model(small(), P, seed=3)
    b = build_model(small(force_k=8), P, seed=3)
    sa, sb = a.state_dict(), b.state_dict()
    assert set(sb) - set(sa) == {"force_count"}
    for key, v in sa.items():
        assert torch.equal(v, sb[key]), key


def test_force_rejects_hash_router_and_bad_k():
    with pytest.raises(ValueError):
        build_model(small(router="hash", force_k=2), P)
    with pytest.raises(ValueError):
        build_model(small(force_k=9), P)
