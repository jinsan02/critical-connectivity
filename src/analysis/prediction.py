"""H2 (주 가설): $T_{grok}$ 예측에서 $C_{eff}$ 의 추가 설명력.

기획서 §12A-3, `docs/preregistration.md` 5.3.

행 = run 하나: 조건 이름(아키텍처 × ρ), 시간 · 사건($T_{grok}$ 또는 중도절단 스텝), 설명 변수.
설명 변수는 모두 $t_0$ 체크포인트와 Calibration 분할에서만 계산한 값이다 (§12B-3).

- 모형: Weibull AFT (``stats.weibull_aft``). 분산이 0 인 설명 변수는 뺀다 (예: 한 단계 안에서
  같은 lr).
- 평가: Leave-one-condition-out. 조건 하나를 빼고 적합해 그 조건의 run 을 예측한다. 모든 접힘의
  예측을 모아 Harrell C-index (중도절단 포함), 사건 run 의 log $T_{grok}$ MAE.
- 판정: M1~M3 중 C-index 최고를 $M^*$ 로 하고, $M^*$ + log(1 + $C_{eff}$) 와의 C-index 차이를
  조건 단위 Bootstrap (2,000) 으로. 95% CI 하한 > 0 이면 H2 지지. p = 차이 ≤ 0 인 비율 (단측),
  Holm 가족은 {H2, H3}.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.analysis import density, stats

# 경쟁 예측 모형의 설명 변수 (사전등록 5.3 표와 같은 이름)
MODELS = {
    "M1": ["log_total_params", "log_train_frac", "log_lr", "log_wd"],
    "M2": ["log_wnorm_t0"],
    "M3": ["log_active_params"],
    "M4": ["E"],
    "M5": ["log_paths"],
    "M6": ["sum_u"],
    "M7": ["sum_ub"],
    "M8": ["log1p_c_eff"],
}


@dataclass
class Row:
    cond: str
    time: float
    event: int
    cov: dict


def harrell_c(time, event, pred_time) -> float:
    """예측 시간이 짧을수록 사건이 먼저라고 보는 C-index. 비교 가능한 쌍이 없으면 nan."""
    t = np.asarray(time, float)
    e = np.asarray(event, int)
    p = np.asarray(pred_time, float)
    num = den = 0.0
    for i in range(len(t)):
        if not e[i]:
            continue
        later = t > t[i]
        den += later.sum()
        num += (p[later] > p[i]).sum() + 0.5 * (p[later] == p[i]).sum()
    return num / den if den else math.nan


def _design(rows: list[Row], names: list[str]) -> np.ndarray:
    return np.array([[r.cov[n] for n in names] for r in rows], float).reshape(len(rows), -1)


def loco_predict(rows: list[Row], names: list[str]) -> np.ndarray:
    """조건 하나씩 빼고 적합해 그 조건 run 의 예측 log 시간(AFT 선형 예측자)."""
    pred = np.full(len(rows), math.nan)
    conds = sorted({r.cond for r in rows})
    for c in conds:
        train = [r for r in rows if r.cond != c]
        test_idx = [k for k, r in enumerate(rows) if r.cond == c]
        X = _design(train, names)
        keep = [j for j in range(X.shape[1]) if np.ptp(X[:, j]) > 0]
        if sum(r.event for r in train) == 0:
            continue
        fit = stats.weibull_aft([r.time for r in train], [r.event for r in train], X[:, keep])
        Xt = _design([rows[k] for k in test_idx], names)[:, keep]
        pred[test_idx] = fit.coef[0] + (Xt @ fit.coef[1:] if keep else 0.0)
    return pred


@dataclass
class H2Result:
    c_index: dict  # 모형 이름 → LOCO C-index
    best: str  # M*
    delta: float  # C(M* + M8) − C(M*)
    ci: tuple[float, float]
    p_value: float
    mae_log: dict  # 모형 → 사건 run 의 |log T − 예측| 평균


def h2(rows: list[Row], n_boot: int = 2000, seed: int = 0) -> H2Result:
    t = np.array([r.time for r in rows], float)
    e = np.array([r.event for r in rows], int)
    preds = {m: loco_predict(rows, MODELS[m]) for m in MODELS}
    base = ["M1", "M2", "M3"]
    cidx = {m: harrell_c(t, e, np.exp(preds[m])) for m in MODELS}
    best = max(base, key=lambda m: -1 if math.isnan(cidx[m]) else cidx[m])
    plus = loco_predict(rows, MODELS[best] + MODELS["M8"])
    cidx[f"{best}+M8"] = harrell_c(t, e, np.exp(plus))
    delta = cidx[f"{best}+M8"] - cidx[best]

    conds = np.array([r.cond for r in rows])

    def stat(idx):
        return harrell_c(t[idx], e[idx], np.exp(plus[idx])) - harrell_c(
            t[idx], e[idx], np.exp(preds[best][idx])
        )

    samples = stats.cluster_bootstrap(conds, stat, n_boot, seed)
    ci = stats.percentile_ci(samples)
    fin = samples[np.isfinite(samples)]
    p = float((np.sum(fin <= 0) + 1) / (len(fin) + 1))
    mae = {
        m: float(np.nanmean(np.abs(np.log(t[e == 1]) - pr[e == 1])))
        for m, pr in {**preds, f"{best}+M8": plus}.items()
    }
    return H2Result(cidx, best, delta, ci, p, mae)


def param_counts(model_cfg: dict, p: int = 97) -> tuple[int, int]:
    """(총 파라미터, 활성 파라미터) — D-002.

    총: 모델이 가진 파라미터 전부 (Adapter 는 후보 간선 전부를 할당하므로 밀도와 무관).
    활성: 총에서 마스크가 막은 간선의 Adapter 를 뺀 것 (`EdgeAdapters.n_active_params`,
    `scripts/count_params.py` 의 'Adapter (활성)' 과 같은 정의). Top-1 Router 의 표본별 희소성은
    세지 않는다. meta 디바이스로 만들어 메모리를 쓰지 않는다.
    """
    from src.models import build_model, param_breakdown  # noqa: PLC0415

    model = build_model(model_cfg, p, device="meta")
    b = param_breakdown(model)
    adapters = getattr(model, "adapters", None)
    if adapters is None:
        return b["total"], b["total"]
    return b["total"], b["total"] - b["adapter"] + adapters.n_active_params


def _wnorm_at(run_dir: Path, t0: int) -> float:
    import polars as pl  # noqa: PLC0415

    m = pl.read_parquet(run_dir / "metrics.parquet", columns=["step", "weight_norm"])
    m = m.filter((pl.col("step") <= t0) & pl.col("weight_norm").is_not_null())
    if m.is_empty():
        raise ValueError(f"{run_dir.name}: t0 = {t0} 이전 weight_norm 이 없다")
    return float(m.sort("step")["weight_norm"][-1])


def load_rows(
    root: Path,
    prefixes: list[str],
    counts: Callable[[dict, int], tuple[int, int]] = param_counts,
) -> list[Row]:
    """끝난 run 을 H2 의 행으로 묶는다 — D-002 (사전등록 4절의 설명 변수를 읽는 입구).

    시간 · 사건은 H3 와 같은 ``density.load`` 에서, 조건은 아키텍처 × ρ.
    ``ceff.json`` (``scripts/measure_ceff.py``) 이 없는 run 은 뺀다.
    """
    rows, cache = [], {}
    for rec in density.load(root, prefixes):
        d = root / "experiments" / "runs" / rec.run_id
        if not (d / "ceff.json").exists():
            continue
        ce = json.loads((d / "ceff.json").read_text(encoding="utf-8"))
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        summ = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        p = int(cfg["data"]["p"])
        key = json.dumps([cfg["model"], p], sort_keys=True)
        if key not in cache:
            cache[key] = counts(cfg["model"], p)
        total, active = cache[key]
        cov = {
            "log_total_params": math.log(total),
            "log_train_frac": math.log(cfg["data"]["split"]["fractions"]["train"]),
            "log_lr": math.log(cfg["train"]["lr"]),
            "log_wd": math.log(cfg["train"]["weight_decay"]),
            "log_wnorm_t0": math.log(_wnorm_at(d, int(summ["t0"]))),
            "log_active_params": math.log(active),
            "E": float(ce["E"]),
            "log_paths": float(ce["log_paths"]),
            "sum_u": float(ce["sum_u"]),
            "sum_ub": float(ce["sum_ub"]),
            "log1p_c_eff": math.log1p(float(ce["c_eff"])),
        }
        rows.append(Row(f"{rec.arch}:{rec.rho:g}", float(rec.time), rec.g, cov))
    return rows
