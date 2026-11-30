"""P3 Router 대조 (탐색 가설 H6, 사전등록 1절 · 8절-1) → analysis.md · explore.csv.

H6 은 판정에 쓰지 않는다. 효과 크기와 95% CI 만 보고한다.
비교하는 세 Router (같은 ρ 격자 · Seed 0~2):
- 학습 Router: P2 Cross-Model (`p2_exp02_cross_`)
- 해시 Router: P3 `crosshash` (B-6 선택 h12: init 1/√d · lr 1e-3 — 학습 설정도 다르다)
- 고정 무작위 Router: P3 `crossrand` (Cross-Model h05 그대로, Router 만 다르다)

    python reports/p3/analyze.py   (MKL_THREADING_LAYER=SEQUENTIAL, T-012)

CI 는 아키텍처마다 따로 mask_seed 를 복원 추출하는 층화 군집 Bootstrap 2,000회다
(5.5 · 5.6 과 같은 군집).
아키텍처마다 군집이 3개뿐이라 CI 는 거칠다.
"""

import csv
import json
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
ROUTERS = {"cross": "학습", "crosshash": "해시", "crossrand": "고정 무작위"}
LOW = 0.06  # P2 에서 학습 Router 가 자주 실패한 구간 (ρ ≤ 6%)
N_BOOT = density.N_BOOT


def train_collapses(train_acc) -> int:
    """Train ≥ 0.95 에 닿은 뒤 0.5 아래로 떨어진 횟수 (P2 explore.py 와 같은 정의)."""
    n, hi = 0, False
    for a in train_acc:
        if a is None:
            continue
        if a >= 0.95:
            hi = True
        elif hi and a < 0.5:
            n, hi = n + 1, False
    return n


def per_run(r):
    run = ROOT / "experiments" / "runs" / r.run_id
    s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    cf = run / "ceff.json"
    ceff = json.loads(cf.read_text(encoding="utf-8")).get("c_eff") if cf.exists() else None
    t = pq.read_table(
        run / "metrics.parquet", columns=["step", "train_acc", "eval_acc"]
    ).to_pydict()
    v95 = next(
        (st for st, v in zip(t["step"], t["eval_acc"], strict=True) if v is not None and v >= 0.95),
        None,
    )
    return {
        "run_id": r.run_id,
        "router": r.arch,
        "rho": r.rho,
        "seed": r.mask_seed,
        "grok": r.g,
        "t_grok": s["t_grok"],
        "t_mem": s["t_mem"],
        "first_val95": v95,
        "final_val": round(float(s["eval_acc"]), 4),
        "train_collapses": train_collapses(t["train_acc"]),
        "anti_grok": s["anti_grok"],
        "router_collapse": r.router_collapse,
        "c_eff": ceff,
        "steps": s["steps_done"],
        "stop": s["stop_reason"],
    }


def strat_boot(rows, stat, n_boot=N_BOOT, seed=0):
    """아키텍처마다 mask_seed 군집을 따로 복원 추출한다 (빈 아키텍처가 생기지 않게)."""
    rng = np.random.default_rng(seed)
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(r["router"], {}).setdefault(r["seed"], []).append(i)
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = []
        for seeds in by.values():
            keys = list(seeds)
            for k in rng.choice(keys, size=len(keys), replace=True):
                idx += seeds[k]
        out[b] = stat(np.array(idx))
    return out


def ci(samples):
    lo, hi = stats.percentile_ci(samples)
    return lo, hi


def rate_diff(rows, a, b, low_only):
    sel = [r for r in rows if r["router"] in (a, b) and (not low_only or r["rho"] <= LOW)]
    g = np.array([r["grok"] for r in sel], float)
    arch = np.array([r["router"] for r in sel])

    def stat(ix):
        return g[ix][arch[ix] == a].mean() - g[ix][arch[ix] == b].mean()

    point = stat(np.arange(len(sel)))
    return point, ci(strat_boot(sel, stat))


def aft_router(rows, time_key, event_key):
    """log T = b0 + b1·x + b2·1[해시] + b3·1[고정 무작위] (기준 = 학습 Router).

    b > 0 이면 학습 Router 가 빠르다."""
    sel = [r for r in rows if r[time_key] is not None or not r[event_key]]
    t = np.array([r[time_key] if r[event_key] else r["steps"] for r in sel], float)
    e = np.array([int(bool(r[event_key])) for r in sel])
    X = np.array(
        [
            [density.to_x(r["rho"]), r["router"] == "crosshash", r["router"] == "crossrand"]
            for r in sel
        ],
        float,
    )
    fit = stats.weibull_aft(t, e, X)

    def stat_k(k):
        def stat(ix):
            if e[ix].sum() == 0:
                return math.nan
            return stats.weibull_aft(t[ix], e[ix], X[ix]).coef[k]

        return stat

    return fit, {k: ci(strat_boot(sel, stat_k(k), seed=k)) for k in (1, 2, 3)}


def main():
    recs = density.load(ROOT, ["p2_exp02_cross_", "p3_exp04_"])
    rows = sorted(
        (per_run(r) for r in recs),
        key=lambda x: (list(ROUTERS).index(x["router"]), x["rho"], x["seed"]),
    )
    for r in rows:
        r["val95"] = int(r["first_val95"] is not None)
    with open(HERE / "explore.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=[k for k in rows[0] if k != "val95"], extrasaction="ignore"
        )
        w.writeheader()
        w.writerows(rows)

    md = ["# P3 Router 대조 분석 (H6 탐색, 판정 없음)", ""]
    md += ["`python reports/p3/analyze.py` 가 만든다. 학습 Router = P2 Cross-Model.", ""]

    # 1. L2 조건별
    conds = {(c.arch, c.rho): c for c in density.conditions(recs)}
    rhos = sorted({r.rho for r in recs})
    md += ["## 1. 조건별 Grokking (L2)", ""]
    md += [
        "| Router | " + " | ".join(f"{x:g}" for x in rhos) + " |",
        "| --- |" + " --- |" * len(rhos),
    ]
    for a, name in ROUTERS.items():
        md.append(
            f"| {name} | " + " | ".join(f"{conds[(a, x)].k}/{conds[(a, x)].n}" for x in rhos) + " |"
        )
    md += ["", "KM 중앙 $T_{grok}$:", ""]
    md += [
        "| Router | " + " | ".join(f"{x:g}" for x in rhos) + " |",
        "| --- |" + " --- |" * len(rhos),
    ]
    for a, name in ROUTERS.items():
        cells = [
            f"{conds[(a, x)].km_median:,.0f}" if conds[(a, x)].km_median else "—" for x in rhos
        ]
        md.append(f"| {name} | " + " | ".join(cells) + " |")

    # 2. Router 별 묶음
    md += ["", "## 2. Router 별 (ρ 전체 · ρ ≤ 6%)", ""]
    md += [
        "| Router | Grokking (Wilson 95%) | ρ ≤ 6% | KM 중앙 $T_{grok}$ (95% CI) "
        "| Val 95% 첫 도달 중앙값 | 반-Grokking | Train 붕괴 run |"
    ]
    md += ["| --- | --- | --- | --- | --- | --- | --- |"]
    for a, name in ROUTERS.items():
        rs = [r for r in rows if r["router"] == a]
        lo_rs = [r for r in rs if r["rho"] <= LOW]
        k = sum(r["grok"] for r in rs)
        wl, wh = stats.wilson(k, len(rs))
        kl = sum(r["grok"] for r in lo_rs)
        km = stats.kaplan_meier([r["t_grok"] or r["steps"] for r in rs], [r["grok"] for r in rs])
        v = [r["first_val95"] for r in rs if r["first_val95"] is not None]
        kmtxt = (
            f"{km.median:,.0f} ({km.median_lo:,.0f} ~ {km.median_hi:,.0f})"
            if km.median_hi
            else f"{km.median:,.0f}"
        )
        md.append(
            f"| {name} | {k}/{len(rs)} ({wl:.2f} ~ {wh:.2f}) | {kl}/{len(lo_rs)} | {kmtxt} "
            f"| {np.median(v):,.0f} ({len(v)}/{len(rs)} 도달) "
            f"| {sum(1 for r in rs if r['anti_grok'])} "
            f"| {sum(1 for r in rs if r['train_collapses'])} |"
        )

    # 3. H6 효과 크기
    md += ["", "## 3. H6 효과 크기 (기준 = 학습 Router)", ""]
    md += ["### 3.1 Grokking 비율 차이 (다른 Router − 학습)", ""]
    md += ["| 비교 | ρ 전체 | ρ ≤ 6% |", "| --- | --- | --- |"]
    for a in ("crosshash", "crossrand"):
        cells = []
        for low in (False, True):
            p, (lo, hi) = rate_diff(rows, a, "cross", low)
            cells.append(f"{p:+.2f} ({lo:+.2f} ~ {hi:+.2f})")
        md.append(f"| {ROUTERS[a]} − 학습 | " + " | ".join(cells) + " |")

    md += ["", "### 3.2 시점 (Weibull AFT, 중도절단 포함, 공변량 x 와 Router 지시변수)", ""]
    md += [
        "계수는 log 시간 척도다. **양수면 학습 Router 가 더 빠르다 (H6 방향)**. "
        "시간 비 = exp(계수).",
        "",
    ]
    md += [
        "| 사건 | x 계수 | 해시 계수 (시간 비) | 고정 무작위 계수 (시간 비) |",
        "| --- | --- | --- | --- |",
    ]
    for label, tk, ek in (
        ("$T_{grok}$", "t_grok", "grok"),
        ("Val 95% 첫 도달 (탐색)", "first_val95", "val95"),
    ):
        fit, cis = aft_router(rows, tk, ek)
        c = fit.coef

        def cell(k, c=c, cis=cis):
            return f"{c[k]:+.2f} ({cis[k][0]:+.2f} ~ {cis[k][1]:+.2f})"

        md.append(
            f"| {label} | {cell(1)} | {cell(2)} (×{math.exp(c[2]):.2f}) "
            f"| {cell(3)} (×{math.exp(c[3]):.2f}) |"
        )

    # 4. C_eff
    md += ["", "## 4. $C_{eff}$ (Spearman, 탐색)", ""]
    md += ["| Router | C_eff ~ log T_grok (Grokking run) | ρ ~ C_eff |", "| --- | --- | --- |"]
    for a, name in ROUTERS.items():
        rs = [r for r in rows if r["router"] == a and r["c_eff"] is not None]
        ev = [r for r in rs if r["grok"]]
        r1, p1 = ss.spearmanr([r["c_eff"] for r in ev], [math.log10(r["t_grok"]) for r in ev])
        r2, p2 = ss.spearmanr([r["rho"] for r in rs], [r["c_eff"] for r in rs])
        md.append(
            f"| {name} | {r1:+.2f} (p = {p1:.2g}, n = {len(ev)}) | {r2:+.2f} (p = {p2:.2g}) |"
        )

    # 5. 눈여겨볼 run
    md += ["", "## 5. 눈여겨볼 P3 run", ""]
    for r in rows:
        if r["router"] == "cross":
            continue
        if not r["grok"] or r["final_val"] < 0.9 or r["stop"] != "early_stop":
            md.append(
                f"- `{r['run_id']}`: Grokking {r['grok']} · T_grok {r['t_grok']} "
                f"· 마지막 Val {r['final_val']} "
                f"· {r['stop']} · steps {r['steps']:,}"
            )
    (HERE / "analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
