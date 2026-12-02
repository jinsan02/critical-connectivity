"""prereg-v2 분석 (src/analysis/v2.py · neff.py) — 합성 자료로 방향 · 판정 확인."""

import math

import numpy as np

from src.analysis import neff, v2


def test_exp_entropy_bounds():
    assert math.isclose(neff.exp_entropy([1, 0, 0, 0, 0, 0, 0, 0]), 1.0, rel_tol=1e-6)
    assert math.isclose(neff.exp_entropy([1 / 8] * 8), 8.0, rel_tol=1e-9)


def test_n_eff_window():
    rows = [(0, [[1] + [0] * 7]), (1000, [[0.5, 0.5] + [0] * 6]), (1100, [[1 / 8] * 8]), (5, None)]
    assert math.isclose(neff.n_eff_from_rows(rows), 1.5, rel_tol=1e-6)
    assert neff.n_eff_from_rows([(0, None)]) is None


def _p3b(slope, n_eff_order=True, seed=0):
    rng = np.random.default_rng(seed)
    runs = []
    for k in (1, 2, 8):
        for i in range(5):
            t = math.exp(9 + slope * math.log2(k) + 0.2 * rng.standard_normal())
            ne = k * 0.9 if n_eff_order else 2.0 + 0.01 * i
            runs.append(v2.RunV2(f"k{k}_i{i}", "cross", t, 1, 0, i, force_k=k, n_eff=ne))
    return runs


def test_h8_supported_when_more_chains_are_slower():
    res, ok, med = v2.h8(_p3b(0.5))
    assert ok and med[1] < med[2] < med[8]
    assert res.coef > 0.3 and res.ci[0] > 0 and res.p_pos < 0.05


def test_h8_not_supported_without_effect():
    res, ok, _ = v2.h8(_p3b(0.0))
    assert ok and res.ci[0] <= 0 < res.ci[1]


def test_h8_manipulation_failure_detected():
    _, ok, _ = v2.h8(_p3b(0.5, n_eff_order=False))
    assert not ok


def test_h9_negative_rank_effect():
    rng = np.random.default_rng(1)
    runs = []
    for rank in (16, 32, 64, 128, 256, 288):
        for m in range(5):
            t = math.exp(10 - 0.3 * math.log2(rank) + 0.2 * rng.standard_normal())
            runs.append(v2.RunV2(f"r{rank}_m{m}", "cross", t, 1, m, 0, rank=rank))
    res = v2.h9(runs)
    assert res.ci[1] < 0 and res.p_neg < 0.05
