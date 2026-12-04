"""prereg-v2.1 5절 확증 분석: H5 (P6 중요 경로).

- H5: L03 (중요 마스크) 대 L05 (무작위 마스크) 의 Weibull AFT 계수 (log T, 공변량 1[L03]).
  시간 비 = exp(계수). 군집 Bootstrap 2,000회, 군집 = 기반 Seed s (같은 s 의 L03 · L05 짝).
  단측 p = 계수 ≥ 0 (시간 비 ≥ 1) 비율. Holm 가족 {H8, H5}, α = 0.05.
  지지 = Holm 유의 + 시간 비 95% CI 상한 < 1.
  조작 확인(기반 run 10개 중 6개 미만)이 실패하면 판정 불가.
- 탐색: L03 대 L04 (초기값), L06 대 L05 (반대 마스크), L02 대 L03 (가지치기). 효과 크기 · CI 만.

Bootstrap · AFT 는 v2 와 같은 코드(``v2._coef``)를 쓴다.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.analysis import stats, v2

CONDS = ("l01", "l02", "l03", "l04", "l05", "l06")


@dataclass(frozen=True)
class RunP6:
    run_id: str
    cond: str
    base_seed: int
    time: float
    event: int


@dataclass
class H5Result:
    coef: v2.CoefResult
    holm: dict[str, bool]
    manipulation_ok: bool
    supported: bool | None  # None = 판정 불가

    @property
    def verdict(self) -> str:
        if self.supported is None:
            return "판정 불가 (조작 실패)"
        return "지지" if self.supported else "지지 안 됨"


def _as_v2(r: RunP6) -> v2.RunV2:
    return v2.RunV2(r.run_id, r.cond, r.time, r.event, r.base_seed, r.base_seed)


def contrast(runs: list[RunP6], a: str, b: str, seed: int = 0) -> v2.CoefResult:
    """조건 a 대 b: log T ~ 1[a], 군집 = 기반 Seed. 계수 < 0 이면 a 가 빠르다."""
    sub = [r for r in runs if r.cond in (a, b)]
    return v2._coef(
        [_as_v2(r) for r in sub],
        lambda r: float(r.arch == a),
        [r.base_seed for r in sub],
        seed,
    )


def h5(runs: list[RunP6], p_h8: float, manipulation_ok: bool, seed: int = 0) -> H5Result:
    res = contrast(runs, "l03", "l05", seed)
    holm = stats.holm({"H8": p_h8, "H5": res.p_neg})
    if not manipulation_ok:
        return H5Result(res, holm, False, None)
    return H5Result(res, holm, True, bool(holm["H5"] and res.ci[1] < 0))


def grok_rates(runs: list[RunP6]) -> dict[str, tuple[int, int, tuple[float, float]]]:
    out = {}
    for c in CONDS:
        sub = [r for r in runs if r.cond == c]
        if sub:
            k = sum(r.event for r in sub)
            out[c] = (k, len(sub), stats.wilson(k, len(sub)))
    return out
