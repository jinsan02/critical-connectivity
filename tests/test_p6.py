"""prereg-v2.1 H5 분석 (src/analysis/p6.py) — 합성 자료로 방향 · 판정 확인."""

import math

import numpy as np

from src.analysis import p6

P_H8 = 0.649  # reports/v2/confirm.md


def _runs(ratio: float, seed: int = 0, n: int = 10) -> list[p6.RunP6]:
    rng = np.random.default_rng(seed)
    out = []
    for s in range(n):
        base = 10 + 0.3 * rng.standard_normal()  # 같은 s 짝이 공유하는 초기값 효과
        for cond, shift in (("l03", math.log(ratio)), ("l05", 0.0)):
            t = math.exp(base + shift + 0.1 * rng.standard_normal())
            out.append(p6.RunP6(f"{cond}_{s}", cond, s, t, 1))
    return out


def test_h5_supported_when_important_mask_faster():
    res = p6.h5(_runs(0.4), P_H8, manipulation_ok=True)
    assert res.coef.coef < -0.5 and res.coef.ci[1] < 0
    assert res.holm["H5"] and not res.holm["H8"]
    assert res.supported and res.verdict == "지지"


def test_h5_not_supported_without_effect():
    res = p6.h5(_runs(1.0), P_H8, manipulation_ok=True)
    assert res.supported is False and res.verdict == "지지 안 됨"


def test_h5_undecidable_when_manipulation_fails():
    res = p6.h5(_runs(0.4), P_H8, manipulation_ok=False)
    assert res.supported is None and "판정 불가" in res.verdict


def test_contrast_direction_and_rates():
    runs = _runs(0.4) + [p6.RunP6(f"l04_{s}", "l04", s, 1e5, 0) for s in range(5)]
    c = p6.contrast(runs, "l03", "l04")
    assert c.coef < 0  # L03 이 빠르다
    rates = p6.grok_rates(runs)
    assert rates["l03"][:2] == (10, 10) and rates["l04"][:2] == (0, 5)
