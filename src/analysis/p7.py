"""prereg-v2.2 5절 확증 분석: H7 (P7 외부 검증, ρ 기울기 동등성).

- 모형: Weibull AFT, log T ~ x + 1[p113] + x · 1[p113] (중도절단 포함),
  x = log10(ρ + 0.005) (v1 · P1 ~ P4 와 같은 좌표). Δβ = 교호작용 계수.
- 기준 자료: add97 학습 Router Cross-Model (P2 ∪ P4). P7: add113 같은 아키텍처.
- CI: 과제별 층화 군집 Bootstrap (군집: add97 = mask_seed, P7 = s). 90% CI = 5 · 95 백분위.
- 허용 폭 δ = 0.5 × |β̂(97)| (add97 만으로 적합한 x 계수). 동결 값은 ``MARGIN``.
- 판정: 90% CI ⊂ (−δ, +δ) → 지지. CI 전체가 구간 밖 → 지지 안 됨 (기울기가 다르다),
  걸쳐 있음 → 지지 안 됨 (정밀하지 않음). P7 Grokking < 10 → 판정 불가.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from src.analysis import stats

N_BOOT = 2000
X_SHIFT = 0.005
REL_MARGIN = 0.5
MIN_EVENTS = 10
REF, NEW = "add97", "add113"
# δ = 0.5 × |β̂(97)|, P2 ∪ P4 학습 Router 110회 (scripts/analyze_p7.py --margin, 태그 전 계산).
MARGIN = 0.9989  # β̂(97) = −1.9978


@dataclass(frozen=True)
class RunP7:
    run_id: str
    task: str  # REF 또는 NEW
    rho: float
    cluster: int  # add97 = mask_seed, P7 = s
    time: float
    event: int


def x_of(rho: float) -> float:
    return math.log10(rho + X_SHIFT)


def _arrays(runs: Sequence[RunP7]):
    t = np.array([r.time for r in runs], float)
    e = np.array([r.event for r in runs], int)
    x = np.array([x_of(r.rho) for r in runs], float)
    g = np.array([r.task == NEW for r in runs], float)
    return t, e, x, g


def slope(runs: Sequence[RunP7]) -> float:
    """한 과제 안에서 log T ~ x 의 x 계수."""
    t, e, x, _ = _arrays(runs)
    if e.sum() == 0 or np.ptp(x) == 0:
        return math.nan
    return float(stats.weibull_aft(t, e, x[:, None]).coef[1])


def margin_from(ref: Sequence[RunP7]) -> float:
    return REL_MARGIN * abs(slope(ref))


def _interaction(t, e, x, g) -> tuple[float, float]:
    """(Δβ = x · 1[p113] 계수, 절편 이동 = 1[p113] 계수)."""
    if e[g == 0].sum() == 0 or e[g == 1].sum() == 0:
        return math.nan, math.nan
    if np.ptp(x[g == 0]) == 0 or np.ptp(x[g == 1]) == 0:
        return math.nan, math.nan
    c = stats.weibull_aft(t, e, np.column_stack([x, g, x * g])).coef
    return float(c[3]), float(c[2])


def strat_cluster_bootstrap(
    strata: Sequence,
    clusters: Sequence,
    statistic: Callable[[np.ndarray], np.ndarray],
    n_boot: int = N_BOOT,
    seed: int = 0,
) -> np.ndarray:
    """층마다 군집을 복원 추출한다. ``statistic(행 번호)`` 는 값 배열을 돌려준다."""
    rng = np.random.default_rng(seed)
    keys = list(zip(strata, clusters, strict=True))
    groups: dict = {}
    for i, k in enumerate(keys):
        groups.setdefault(k[0], {}).setdefault(k, []).append(i)
    out = []
    for _ in range(n_boot):
        idx = []
        for cl in groups.values():
            names = list(cl)
            for j in rng.integers(0, len(names), len(names)):
                idx += cl[names[j]]
        out.append(statistic(np.array(idx)))
    return np.array(out, float)


@dataclass
class H7Result:
    delta: float  # Δβ 점추정
    ci90: tuple[float, float]
    shift: float  # 절편 이동 (log T), exp = 같은 ρ 에서 시간 비
    shift_ci95: tuple[float, float]
    beta_ref: float
    beta_new: float
    margin: float
    n_new: int
    events_new: int
    undefined: float

    @property
    def decidable(self) -> bool:
        return self.events_new >= MIN_EVENTS

    @property
    def supported(self) -> bool | None:
        if not self.decidable:
            return None
        lo, hi = self.ci90
        return bool(-self.margin < lo and hi < self.margin)

    @property
    def verdict(self) -> str:
        if self.supported is None:
            return f"판정 불가 (P7 Grokking {self.events_new} < {MIN_EVENTS})"
        if self.supported:
            return "지지"
        lo, hi = self.ci90
        if hi <= -self.margin or lo >= self.margin:
            return "지지 안 됨 (기울기가 다르다)"
        return "지지 안 됨 (정밀하지 않음)"


def h7(runs: Sequence[RunP7], margin: float, n_boot: int = N_BOOT, seed: int = 0) -> H7Result:
    t, e, x, g = _arrays(runs)
    delta, shift = _interaction(t, e, x, g)

    def stat(idx):
        return np.array(_interaction(t[idx], e[idx], x[idx], g[idx]))

    samples = strat_cluster_bootstrap(
        [r.task for r in runs], [r.cluster for r in runs], stat, n_boot, seed
    )
    d, s = samples[:, 0], samples[:, 1]
    new = [r for r in runs if r.task == NEW]
    return H7Result(
        delta,
        stats.percentile_ci(d, 0.90) if np.isfinite(d).any() else (math.nan, math.nan),
        shift,
        stats.percentile_ci(s, 0.95) if np.isfinite(s).any() else (math.nan, math.nan),
        slope([r for r in runs if r.task == REF]),
        slope(new),
        margin,
        len(new),
        sum(r.event for r in new),
        float(1 - np.isfinite(d).mean()),
    )


def grok_rates(runs: Sequence[RunP7]) -> dict[tuple[str, float], tuple[int, int, tuple]]:
    out = {}
    for key in sorted({(r.task, r.rho) for r in runs}):
        sub = [r for r in runs if (r.task, r.rho) == key]
        k = sum(r.event for r in sub)
        out[key] = (k, len(sub), stats.wilson(k, len(sub)))
    return out
