"""P3 열린 질문: ρ 0 에서도 Router 종류에 따라 T_grok 이 다른 이유 (탐색, 판정에 쓰지 않는다).

    python reports/p3/routing.py   (MKL_THREADING_LAYER=SEQUENTIAL, T-012)
    → routing.md · routing.csv

ρ 0 이면 교차 간선이 없다. 첫 층 Router(Router 0, 마스크 없음)가 고른 체인을 끝까지 따라가므로,
Cross 계열은 "입력마다 8개 체인 중 하나에 보내는" 하드 분할 모델이 된다. 그래서 Router 0 이
입력을 몇 개 체인에 나눠 보내는지(유효 체인 수)가 체인 하나가 보는 학습 데이터 양을 정한다.

유효 체인 수 n_eff = exp(H(첫 층 블록 사용 비율)) — 8 이면 균등, 1 이면 체인 하나로 몰림.
학습 기록의 `block_usage` (평가 시점마다)로 계산한다. 시점이 결과에 섞이지 않도록 주 지표는
처음 W 스텝의 평균이다 (가장 빠른 T_grok 이 1,300 이라 W ≤ 1,000 은 모두 Grokking 전이다).

CI 는 Router 마다 mask_seed 를 따로 뽑는 층화 군집 Bootstrap 2,000회 (reports/p123 과 같음).
B-5 (Parallel-Mixing) 는 Router 가 없어 빠진다.
"""

import csv
import math
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import stats as ss

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.analysis import density, stats  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = ROOT / "experiments" / "runs"
N_BOOT = 2000
ARCHS = ["cross", "crosshash", "crossrand"]
NAME = {"cross": "학습", "crosshash": "해시", "crossrand": "고정 무작위"}
WINDOWS = [0, 500, 1000, 2000]
MAIN_W = 1000


def n_eff(usage) -> float:
    p = np.clip(np.asarray(usage, float), 1e-12, 1.0)
    p = p / p.sum()
    return math.exp(-float((p * np.log(p)).sum()))


def load():
    src = ROOT / "reports" / "p123" / "runs.csv"
    rows = []
    for r in csv.DictReader(src.open(encoding="utf-8")):
        if r["phase"] not in ("p2", "p3") or r["arch"] not in ARCHS:
            continue
        grok = r["grok"] == "1"
        rec = {
            "run_id": r["run_id"],
            "arch": r["arch"],
            "rho": float(r["rho"]),
            "seed": int(r["seed"]),
            "grok": int(grok),
            "t_grok": float(r["t_grok"]) if grok else None,
            "steps": float(r["steps"]),
        }
        m = pq.read_table(RUNS / r["run_id"] / "metrics.parquet", columns=["step", "block_usage"])
        series = [
            (x["step"], n_eff(x["block_usage"][0])) for x in m.to_pylist() if x["block_usage"]
        ]
        end = rec["t_grok"] if grok else rec["steps"]
        for w in WINDOWS:
            rec[f"neff_{w}"] = float(np.mean([v for s, v in series if s <= w]))
        rec["neff_pre"] = float(np.mean([v for s, v in series if s <= end]))
        rec["neff_final"] = series[-1][1]
        rows.append(rec)
    return rows


def strat_boot(rows, stat, seed=0):
    rng = np.random.default_rng(seed)
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(r["arch"], {}).setdefault(r["seed"], []).append(i)
    out = np.empty(N_BOOT)
    for b in range(N_BOOT):
        idx = []
        for seeds in by.values():
            keys = list(seeds)
            for k in rng.choice(keys, size=len(keys), replace=True):
                idx += seeds[k]
        out[b] = stat(np.array(idx))
    return out


def design(rows, extra=None):
    cols = [density.to_x(r["rho"]) for r in rows]
    X = [
        [c, float(r["arch"] == "crosshash"), float(r["arch"] == "crossrand")]
        for c, r in zip(cols, rows, strict=True)
    ]
    if extra:
        X = [xr + [math.log(r[extra])] for xr, r in zip(X, rows, strict=True)]
    return np.array(X, float)


def f0(v):
    return "—" if v is None else f"{v:,.0f}"


def main():
    rows = load()
    t = np.array([r["t_grok"] if r["grok"] else r["steps"] for r in rows], float)
    e = np.array([r["grok"] for r in rows])
    md = [
        "# P3 열린 질문: ρ 0 에서 Router 가 바꾸는 것 (탐색)",
        "",
        "`python reports/p3/routing.py` 로 만든다. 사전등록 판정에 쓰지 않는다. "
        "학습 Router 는 P2 Cross-Model 30회, 해시 · 고정 무작위는 P3 각 30회다.",
        "",
        "## 1. 구조: ρ 0 은 하드 분할 모델이다",
        "",
        "ρ 0 이면 허용되는 이동이 같은 체인 안(i → i)뿐이다. 첫 층 Router(Router 0, 마스크 없음)가 "
        "입력을 체인 하나에 보내면 그 입력은 끝까지 그 체인만 지난다. 그래서 모델은 "
        '"입력을 8개 독립 체인 중 하나에 배정하는" 하드 분할이 되고, Router 0 이 '
        "입력을 몇 개 체인에 "
        "나누는지가 체인 하나가 보는 학습 데이터의 양을 정한다.",
        "",
        "- 유효 체인 수 $n_{eff} = \\exp H$ (첫 층 블록 사용 비율의 엔트로피). 8 이면 균등 분배, "
        "1 이면 체인 하나로 몰림.",
        f"- 주 지표 $n_{{eff}}^{{({MAIN_W})}}$ 는 처음 {MAIN_W:,} 스텝(평가 시점 11개) 평균이다. "
        "가장 빠른 $T_{grok}$ 이 1,300 이라 모든 run 에서 Grokking 전 구간이다.",
        "",
        "## 2. ρ 0 의 9회",
        "",
        "| Router | Seed | Grokking | $T_{grok}$ | $n_{eff}$ (스텝 0) "
        f"| $n_{{eff}}^{{({MAIN_W})}}$ | Grokking 전 평균 | 마지막 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in sorted(
        (r for r in rows if r["rho"] == 0.0), key=lambda r: (ARCHS.index(r["arch"]), r["seed"])
    ):
        md.append(
            f"| {NAME[r['arch']]} | {r['seed']} | {'예' if r['grok'] else '아니오'} "
            f"| {f0(r['t_grok'])} "
            f"| {r['neff_0']:.2f} | {r[f'neff_{MAIN_W}']:.2f} | {r['neff_pre']:.2f} "
            f"| {r['neff_final']:.2f} "
            f"|"
        )
    md += [
        "",
        "- **해시**: $(31a+b) \\bmod 8$ 로 늘 8개 체인에 고르게 나눈다 ($n_{eff}$ 7.98). "
        "ρ 0 에서는 학습 데이터의 1/8 씩 받는 독립 모델 8개와 같다. 데이터가 적을수록 Grokking 이 "
        "늦다는 "
        "기존 관찰과 맞게 가장 늦다 (49,100 ~ 81,700).",
        "- **고정 무작위**: Router 가중치는 동결이지만 입력(임베딩 평균)이 학습되므로 "
        "분배가 바뀐다. "
        "Grokking 전 평균 $n_{eff}$ 가 2.17 · 4.58 · 6.17 순이고 $T_{grok}$ 도 4,500 · 22,000 · "
        "49,500 순이다. "
        "다만 처음 1,000 스텝만 보면 이 순서가 맞지 않는다 (3.07 · 4.33 · 3.74). "
        "스텝 0 의 $n_{eff}$ "
        "는 같은 "
        "Seed 의 학습 Router 와 같다 (초기값이 같다).",
        "- **학습**: 결국 체인 하나로 몰린다 (마지막 $n_{eff}$ 1.0). Load Balancing 계수 0.01 로는 "
        "막지 못한다. "
        "그런데 체인 하나로 몰린 고정 무작위 Seed 0 (4,500) 보다 훨씬 늦다 (28,400 "
        "· 42,100 · 미도달). "
        "분배만으로는 설명되지 않는 학습 Router 고유의 비용이 있다 (P3 에서 Train 붕괴 14/30).",
        "",
        "## 3. Router 별 분배",
        "",
        f"| Router | $n_{{eff}}^{{({MAIN_W})}}$ 중앙값 (범위) | 마지막 $n_{{eff}}$ 중앙값 (범위) |",
        "| --- | --- | --- |",
    ]
    for a in ARCHS:
        s = [r for r in rows if r["arch"] == a]
        w = [r[f"neff_{MAIN_W}"] for r in s]
        fn = [r["neff_final"] for r in s]
        md.append(
            f"| {NAME[a]} | {np.median(w):.2f} ({min(w):.2f} ~ {max(w):.2f}) "
            f"| {np.median(fn):.2f} ({min(fn):.2f} ~ {max(fn):.2f}) |"
        )

    md += [
        "",
        "## 4. 분배가 ρ · Router 종류 너머로 $T_{grok}$ 을 설명하는가 (모든 ρ, 90회)",
        "",
        "Weibull AFT log T ~ x + Router 더미 (+ ln $n_{eff}$). 계수 > 0 이면 고르게 나눌수록 늦다. "
        "ΔAIC 는 Router 더미만 둔 모형 대비다 (음수면 나아짐).",
        "",
        "| 분배 지표 | ln $n_{eff}$ 계수 (95% CI) | $n_{eff}$ 2배당 시간 배수 | ΔAIC |",
        "| --- | --- | --- | --- |",
    ]
    base = stats.weibull_aft(t, e, design(rows))
    for key, label in [
        (f"neff_{w}", f"처음 {w:,} 스텝" if w else "스텝 0 (초기값)") for w in WINDOWS
    ] + [("neff_pre", "Grokking 전 전체 (끝 시점이 결과에 섞임)")]:
        X = design(rows, key)
        fit = stats.weibull_aft(t, e, X)
        k = X.shape[1]

        def stat(ix, X=X, k=k):
            return stats.weibull_aft(t[ix], e[ix], X[ix]).coef[k]

        lo, hi = stats.percentile_ci(strat_boot(rows, stat, seed=k + len(key)))
        daic = (
            2 * (len(fit.coef) + 1) - 2 * fit.loglik - (2 * (len(base.coef) + 1) - 2 * base.loglik)
        )
        c = fit.coef[k]
        md.append(
            f"| {label} | {c:+.2f} ({lo:+.2f} ~ {hi:+.2f}) | ×{math.exp(c * math.log(2)):.2f} | "
            f"{daic:+.1f} |"
        )

    fit = stats.weibull_aft(t, e, design(rows, f"neff_{MAIN_W}"))
    md += [
        "",
        f"$n_{{eff}}^{{({MAIN_W})}}$ 를 넣었을 때 Router 더미 (학습 대비 시간 배수): "
        f"해시 ×{math.exp(base.coef[2]):.2f} → ×{math.exp(fit.coef[2]):.2f}, "
        f"고정 무작위 ×{math.exp(base.coef[3]):.2f} → ×{math.exp(fit.coef[3]):.2f}. "
        f"x 계수 {base.coef[1]:+.2f} → {fit.coef[1]:+.2f}.",
        "",
        "## 5. 고정 무작위 Router 의 두 무리",
        "",
        "P3 에서 고정 무작위의 $T_{grok}$ 은 1,300 ~ 8,000 (13회) 과 11,900 ~ 49,500 "
        "(17회) 로 갈렸다.",
        "",
        "| 분배 지표 | 빠른 무리 중앙값 | 느린 무리 중앙값 | Mann-Whitney p |",
        "| --- | --- | --- | --- |",
    ]
    rr = [r for r in rows if r["arch"] == "crossrand"]
    fast = [r for r in rr if r["t_grok"] < 10000]
    slow = [r for r in rr if r["t_grok"] >= 10000]
    for key, label in [(f"neff_{w}", f"처음 {w:,} 스텝" if w else "스텝 0") for w in WINDOWS] + [
        ("neff_pre", "Grokking 전 전체")
    ]:
        a, b = [r[key] for r in fast], [r[key] for r in slow]
        p = ss.mannwhitneyu(a, b).pvalue
        md.append(f"| {label} | {np.median(a):.2f} | {np.median(b):.2f} | {p:.4f} |")
    sp = ss.spearmanr([r[f"neff_{MAIN_W}"] for r in rr], [math.log(r["t_grok"]) for r in rr])
    md += [
        "",
        f"고정 무작위 30회 안에서 $n_{{eff}}^{{({MAIN_W})}}$ 와 log $T_{{grok}}$ 의 Spearman ρ = "
        f"{sp.statistic:+.2f} (p = {sp.pvalue:.4f}).",
        "",
        "## 6. 정리",
        "",
        "1. 가설: ρ 0 에서 Router 의 차이는 **입력을 몇 개 체인에 나누느냐** (체인당 데이터 양) "
        "에서 온다. "
        "해시는 늘 8등분이라 가장 늦고, 고정 무작위는 Grokking 전에 덜 퍼진 run 이 빠르다. ρ 0 은 "
        "Router 마다 "
        "3회뿐이라 이 절만으로는 약하다.",
        "2. 모든 ρ (90회) 로 넓히면 처음 500 ~ 2,000 스텝의 분배가 ρ · Router 종류를 통제한 뒤에도 "
        "$T_{grok}$ 을 설명한다 ($n_{eff}$ 2배당 약 ×2.4, ΔAIC −10 ~ −13, 4절). 해시는 $n_{eff}$ "
        "가 늘 7.98 이라 "
        "해시 더미는 분배와 거의 겹친다. 해시 더미의 변화(×0.77 → ×0.16)는 외삽이라 "
        "해석하지 않는다.",
        "3. 고정 무작위의 두 무리는 처음 500 스텝에서는 갈리지 않고 (p = 0.83), 창이 길수록 차이가 "
        "커진다. "
        "빠른 무리는 1,300 ~ 2,000 에 이미 Grokking 한 run 이 있어 W = 2,000 부터는 결과가 섞인다. "
        "분배 차이가 원인인지, 학습이 진행되며 생긴 결과인지 이 자료로는 가를 수 없다.",
        "4. 학습 Router 는 체인 하나로 몰리는데도 늦다. 분배로 설명되지 않는 몫이 "
        "남으며, 학습 Router "
        "의 "
        "불안정(Train 붕괴)이 후보다.",
        "5. **H2 · H6 해석에 주는 함의**: Cross 계열에서 시점 차이의 일부는 연결 "
        "구조(ρ · $C_{eff}$)가 "
        "아니라 "
        "체인당 데이터 양에서 온다. P4 확증 분석 뒤 탐색 지표에 $n_{eff}$ 를 함께 적고, prereg-v2 "
        "에서 공변량으로 "
        "둘지 검토한다.",
        "",
        "**한계.** 사후 탐색이다. 창 W 를 여러 개 보고 표에 모두 적었다 (W 는 결과를 "
        "본 뒤 정했다). "
        "Router 마다 군집이 3개뿐이라 CI 가 거칠다. 분배와 시점이 같이 움직이는 "
        "것이지, 분배를 직접 "
        "바꾼 실험은 아니다 "
        "(인과 확인은 Router 0 분배를 고정한 대조 실험이 필요하다).",
    ]
    (HERE / "routing.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    keys = (
        ["run_id", "arch", "rho", "seed", "grok", "t_grok", "steps"]
        + [f"neff_{w}" for w in WINDOWS]
        + [
            "neff_pre",
            "neff_final",
        ]
    )
    with (HERE / "routing.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(keys)
        for r in rows:
            w.writerow(
                [
                    (
                        ""
                        if r[k] is None
                        else (
                            f"{r[k]:.4f}"
                            if isinstance(r[k], float) and k.startswith("neff")
                            else r[k]
                        )
                    )
                    for k in keys
                ]
            )
    print("\n".join(md))


if __name__ == "__main__":
    main()
