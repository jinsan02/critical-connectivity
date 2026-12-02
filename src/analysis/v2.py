"""prereg-v2 5절 확증 분석: H8 (P3b), H9 · H1b (P5), H2b (P5).

모두 Weibull AFT (``stats.weibull_aft``) 의 계수를 군집 Bootstrap 2,000회로 본다.
계수는 log T 척도다: 양수면 늦어지고, exp(계수) 가 시간 비다.

- H8: log2 k (강제 체인 수) 계수. 군집 = run (P3b 는 mask_seed 하나, init_seed 5개).
  지지 = 95% CI 하한 > 0, 단측 p = 계수 ≤ 0 비율 (Holm 가족 {H8, H5}).
  조작 확인: 실제 $n_{eff}$ 의 조건별 중앙값이 k 순서를 따르지 않으면 '조작 실패' (판정 불가).
- H9: Cross-Model 에서 log2 rank 계수. 지지 = 95% CI 상한 < 0 (rank 가 작을수록 늦다).
  군집 = mask_seed.
- H1b (탐색): B-5 의 같은 계수와 차이.
- H2b: P5 Cross-Model 에서 LOCO C-index, 기준 = log 총 파라미터 + ln $n_{eff}$,
  비교 = 기준 + log(1 + $C_{eff}$). 지지 = 차이의 95% CI 하한 > 0 (조건 = rank).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.analysis import prediction, stats

N_BOOT = 2000


@dataclass(frozen=True)
class RunV2:
    run_id: str
    arch: str
    time: float
    event: int
    mask_seed: int
    init_seed: int
    force_k: int | None = None
    rank: int | None = None
    n_eff: float | None = None
    log_total_params: float | None = None
    c_eff: float | None = None


@dataclass
class CoefResult:
    coef: float
    ci: tuple[float, float]
    p_pos: float  # 계수 ≤ 0 인 Bootstrap 비율 (단측, 양의 효과 검정)
    p_neg: float  # 계수 ≥ 0 인 비율 (단측, 음의 효과 검정)
    undefined: float  # 정의되지 않은 Bootstrap 비율
    n: int
    events: int


def _coef(runs: list[RunV2], covariate, clusters, seed: int = 0) -> CoefResult:
    t = np.array([r.time for r in runs], float)
    e = np.array([r.event for r in runs], int)
    x = np.array([covariate(r) for r in runs], float)

    def stat(idx):
        if e[idx].sum() == 0 or np.ptp(x[idx]) == 0:
            return math.nan
        return float(stats.weibull_aft(t[idx], e[idx], x[idx, None]).coef[1])

    full = stat(np.arange(len(runs)))
    samples = stats.cluster_bootstrap(clusters, stat, N_BOOT, seed)
    fin = samples[np.isfinite(samples)]
    ci = stats.percentile_ci(samples) if len(fin) else (math.nan, math.nan)
    p_pos = float((np.sum(fin <= 0) + 1) / (len(fin) + 1))
    p_neg = float((np.sum(fin >= 0) + 1) / (len(fin) + 1))
    return CoefResult(full, ci, p_pos, p_neg, 1 - len(fin) / N_BOOT, len(runs), int(e.sum()))


def manipulation_ok(runs: list[RunV2]) -> tuple[bool, dict]:
    """조건별 실제 $n_{eff}$ 중앙값이 강제 k 의 순서를 엄격히 따르는가."""
    med = {}
    for k in sorted({r.force_k for r in runs}):
        vals = [r.n_eff for r in runs if r.force_k == k and r.n_eff is not None]
        med[k] = float(np.median(vals)) if vals else math.nan
    ks = sorted(med)
    ok = all(np.isfinite(med[k]) for k in ks) and all(
        med[a] < med[b] for a, b in zip(ks, ks[1:], strict=False)
    )
    return ok, med


def h8(runs: list[RunV2], seed: int = 0) -> tuple[CoefResult, bool, dict]:
    ok, med = manipulation_ok(runs)
    res = _coef(runs, lambda r: math.log2(r.force_k), [r.run_id for r in runs], seed)
    return res, ok, med


def h9(runs: list[RunV2], arch: str = "cross", seed: int = 0) -> CoefResult:
    sub = [r for r in runs if r.arch == arch]
    return _coef(sub, lambda r: math.log2(r.rank), [r.mask_seed for r in sub], seed)


def h2b(runs: list[RunV2], seed: int = 0) -> prediction.H2Result | None:
    """Cross-Model P5 run 만. 기준 · 비교 모형을 prediction 의 LOCO 로 계산한다."""
    sub = [r for r in runs if r.arch == "cross" and r.n_eff and r.c_eff is not None]
    if not sub:
        return None
    rows = [
        prediction.Row(
            f"rank{r.rank}",
            r.time,
            r.event,
            {
                "log_total_params": r.log_total_params,
                "log_n_eff": math.log(r.n_eff),
                "log1p_c_eff": math.log1p(r.c_eff),
            },
        )
        for r in sub
    ]
    base = ["log_total_params", "log_n_eff"]
    t = np.array([r.time for r in rows], float)
    e = np.array([r.event for r in rows], int)
    p0 = prediction.loco_predict(rows, base)
    p1 = prediction.loco_predict(rows, base + ["log1p_c_eff"])
    c0 = prediction.harrell_c(t, e, np.exp(p0))
    c1 = prediction.harrell_c(t, e, np.exp(p1))

    def stat(idx):
        return prediction.harrell_c(t[idx], e[idx], np.exp(p1[idx])) - prediction.harrell_c(
            t[idx], e[idx], np.exp(p0[idx])
        )

    samples = stats.cluster_bootstrap([r.cond for r in rows], stat, N_BOOT, seed)
    fin = samples[np.isfinite(samples)]
    p = float((np.sum(fin <= 0) + 1) / (len(fin) + 1))
    mae = {
        "base": float(np.nanmean(np.abs(np.log(t[e == 1]) - p0[e == 1]))),
        "base+C_eff": float(np.nanmean(np.abs(np.log(t[e == 1]) - p1[e == 1]))),
    }
    return prediction.H2Result(
        {"base": c0, "base+C_eff": c1}, "base", c1 - c0, stats.percentile_ci(samples), p, mae
    )
