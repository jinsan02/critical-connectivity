"""prereg-v2.2 H7 분석 (src/analysis/p7.py) — 합성 자료로 TOST 방향 · 판정 확인."""

import math

import numpy as np

from src.analysis import p7

RHOS = (0.0, 0.02, 0.0612245, 0.25, 1.0)
N_BOOT = 200


def _task(task, slope, icept, n_clusters, sd, seed, s_max=1e5):
    rng = np.random.default_rng(seed)
    out = []
    for c in range(n_clusters):
        u = 0.1 * rng.standard_normal()
        for rho in RHOS:
            t = math.exp(icept + slope * p7.x_of(rho) + u + sd * rng.standard_normal())
            ev = int(t < s_max)
            out.append(p7.RunP7(f"{task}_{c}_{rho}", task, rho, c, min(t, s_max), ev))
    return out


def _runs(new_slope, sd_new=0.2, icept_new=8.5, n_new=5, seed=0):
    ref = _task(p7.REF, -2.0, 8.0, 8, 0.2, seed)
    return ref + _task(p7.NEW, new_slope, icept_new, n_new, sd_new, seed + 1)


def test_margin_from_reference_slope():
    ref = _task(p7.REF, -2.0, 8.0, 8, 0.05, 0)
    assert abs(p7.slope(ref) + 2.0) < 0.1
    assert abs(p7.margin_from(ref) - 1.0) < 0.05


def test_same_slope_supported_with_shift():
    res = p7.h7(_runs(-2.0), margin=1.0, n_boot=N_BOOT)
    assert res.supported and res.verdict == "지지"
    assert abs(res.shift - 0.5) < 0.3  # 절편 이동은 판정과 무관하게 따로 잰다


def test_different_slope_not_supported():
    res = p7.h7(_runs(0.0), margin=1.0, n_boot=N_BOOT)
    assert res.delta > 1.0
    assert res.supported is False and "기울기가 다르다" in res.verdict


def test_noisy_is_imprecise():
    res = p7.h7(_runs(-2.0, sd_new=1.5, icept_new=6.0, n_new=4, seed=3), margin=1.0, n_boot=N_BOOT)
    assert res.supported is False and "정밀하지 않음" in res.verdict


def test_few_events_undecidable():
    res = p7.h7(_runs(-2.0, icept_new=12.5), margin=1.0, n_boot=N_BOOT)  # 대부분 S_max 초과
    assert res.events_new < p7.MIN_EVENTS
    assert res.supported is None and "판정 불가" in res.verdict


def test_bootstrap_keeps_strata():
    runs = _runs(-2.0)
    seen = []

    def stat(idx):
        seen.append({runs[i].task for i in idx})
        return np.array([0.0])

    p7.strat_cluster_bootstrap([r.task for r in runs], [r.cluster for r in runs], stat, n_boot=20)
    assert all(s == {p7.REF, p7.NEW} for s in seen)
