"""P1 · P2 · P3 통합 분석 (탐색, 사전등록 판정에 쓰지 않는다) → analysis.md · runs.csv.

    python reports/p123/analyze.py   (MKL_THREADING_LAYER=SEQUENTIAL, T-012)

1. 단계 · 아키텍처별 요약 (Grokking, T_mem, T_grok, 지연 배수, 불안정, 계산 시간)
2. 같은 설정의 재현 (P1 선택 시도 ρ 100% Seed 0 ↔ P2 · P3 ρ 100% Seed 0)
3. ρ 100% 에서 아키텍처 비교 (P1 선택 시도 + P2 · P3 의 ρ 100% Seed)
4. Cross 계열 4종 (학습 · 해시 · 고정 무작위 Router, B-5) 통합 Weibull AFT
5. C_eff 가 ρ · 아키텍처 너머로 시점을 설명하는가 (P2 ∪ P3, H2 의 탐색 예고편)

CI 는 아키텍처마다 mask_seed 를 따로 뽑는 층화 군집 Bootstrap 2,000회다 (군집이 아키텍처마다 3개뿐).
"""

import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.analysis import density, stats  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = ROOT / "experiments" / "runs"
N_BOOT = 2000
NAME = {
    "dense8m": "B-1 Dense-8M",
    "dense64m": "B-2 Dense-64M",
    "dense64m8l": "B-3 Dense-64M-8L",
    "ens8x8m": "B-4 Ensemble 8×8M",
    "pmix": "B-5 Parallel-Mixing",
    "crosshash": "B-6 Cross(해시 Router)",
    "crossrand": "B-6r Cross(고정 무작위 Router)",
    "cross": "Cross-Model (학습 Router)",
}
P1_PICK = {
    "dense8m": 11,
    "dense64m": 12,
    "dense64m8l": 11,
    "ens8x8m": 4,
    "pmix": 11,
    "crosshash": 12,
    "cross": 5,
}
CROSS4 = ["cross", "crosshash", "crossrand", "pmix"]


def train_collapses(train_acc) -> int:
    """Train ≥ 0.95 에 닿은 뒤 0.5 아래로 떨어진 횟수 (P2 · P3 explore 와 같은 정의)."""
    n, hi = 0, False
    for a in train_acc:
        if a is None:
            continue
        if a >= 0.95:
            hi = True
        elif hi and a < 0.5:
            n, hi = n + 1, False
    return n


def load():
    rows = []
    for d in sorted(RUNS.iterdir()):
        phase = d.name.split("_")[0]
        if phase not in ("p1", "p2", "p3") or not (d / "summary.json").exists():
            continue
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        t = pq.read_table(d / "metrics.parquet", columns=["step", "train_acc", "eval_acc"])
        t = t.to_pydict()
        v95 = next(
            (
                st
                for st, v in zip(t["step"], t["eval_acc"], strict=True)
                if v is not None and v >= 0.95
            ),
            None,
        )
        cf = d / "ceff.json"
        ceff = json.loads(cf.read_text(encoding="utf-8"))["c_eff"] if cf.exists() else None
        trial = int(re.search(r"h(\d\d)_i", d.name).group(1)) if phase == "p1" else None
        rows.append(
            {
                "run_id": d.name,
                "phase": phase,
                "arch": s["arch"],
                "rho": 1.0 if s.get("rho") is None else float(s["rho"]),  # Dense = 완전 연결
                "seed": int(s["init_seed"]),
                "trial": trial,
                "picked": int(phase != "p1" or P1_PICK.get(s["arch"]) == trial),
                "lr": cfg["train"]["lr"],
                "wd": cfg["train"]["weight_decay"],
                "init": cfg["model"].get("init_std"),
                "grok": int(s["t_grok"] is not None),
                "t_grok": s["t_grok"],
                "t_mem": s["t_mem"],
                "first_val95": v95,
                "steps": s["steps_done"],
                "final_val": round(float(s["eval_acc"]), 4),
                "anti_grok": int(s.get("anti_grok") or 0),
                "train_collapses": train_collapses(t["train_acc"]),
                "c_eff": ceff,
                "steps_per_s": round(float(s["steps_per_s"]), 1),
                "wall_h": round(float(s["wall_s"]) / 3600, 3),
                "config_sha256": s["config_sha256"],
                "git_commit": s["git_commit"][:7],
            }
        )
    return rows


def med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def f0(v):
    return "—" if v is None else f"{v:,.0f}"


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


def aft_table(rows, cols, names):
    """log T ~ cols (중도절단 포함). 계수 · 층화 군집 Bootstrap 95% CI."""
    t = np.array([r["t_grok"] if r["grok"] else r["steps"] for r in rows], float)
    e = np.array([r["grok"] for r in rows])
    X = np.array([[f(r) for f in cols] for r in rows], float)
    fit = stats.weibull_aft(t, e, X)
    out = []
    for k, name in enumerate(names, start=1):

        def stat(ix, k=k):
            return stats.weibull_aft(t[ix], e[ix], X[ix]).coef[k]

        lo, hi = stats.percentile_ci(strat_boot(rows, stat, seed=k))
        out.append((name, fit.coef[k], lo, hi))
    return fit, out


def main():
    rows = load()
    keys = list(rows[0])
    with open(HERE / "runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    md = ["# P1 · P2 · P3 통합 분석 (탐색, 판정 없음)", ""]
    md += [f"`python reports/p123/analyze.py`. run {len(rows)}개 (P1 84 · P2 60 · P3 60).", ""]

    # 1. 요약
    md += ["## 1. 단계 · 아키텍처별 요약", ""]
    md += [
        "| 단계 | 아키텍처 | run | Grokking | 중앙 T_mem | KM 중앙 T_grok | 중앙 T_grok/T_mem "
        "| Val 95% 첫 도달 → T_grok 중앙 차 | Train 붕괴 run | 반-Grokking run "
        "| steps/s | GPU 시간 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    groups = {}
    for r in rows:
        groups.setdefault((r["phase"], r["arch"]), []).append(r)
    for (ph, a), rs in sorted(
        groups.items(), key=lambda kv: (kv[0][0], list(NAME).index(kv[0][1]))
    ):
        k = sum(r["grok"] for r in rs)
        km = stats.kaplan_meier([r["t_grok"] or r["steps"] for r in rs], [r["grok"] for r in rs])
        ratio = med([r["t_grok"] / r["t_mem"] for r in rs if r["grok"] and r["t_mem"]])
        gap = med([r["t_grok"] - r["first_val95"] for r in rs if r["grok"] and r["first_val95"]])
        md.append(
            f"| {ph.upper()} | {NAME[a]} | {len(rs)} | {k}/{len(rs)} "
            f"| {f0(med([r['t_mem'] for r in rs]))} "
            f"| {f0(km.median)} | {'—' if ratio is None else f'{ratio:.1f}'} | {f0(gap)} "
            f"| {sum(1 for r in rs if r['train_collapses'])} "
            f"| {sum(1 for r in rs if r['anti_grok'])} "
            f"| {med([r['steps_per_s'] for r in rs]):.0f} | {sum(r['wall_h'] for r in rs):.1f} |"
        )
    tot = {ph: sum(r["wall_h"] for r in rows if r["phase"] == ph) for ph in ("p1", "p2", "p3")}
    md += ["", "GPU 시간 합: " + " · ".join(f"{k.upper()} {v:.1f}h" for k, v in tot.items()), ""]

    # 2. 재현
    md += ["## 2. 같은 설정의 재현 (ρ 100%, init · mask Seed 0)", ""]
    md += [
        "| 아키텍처 | P1 run | P1 T_grok | 뒤 단계 run | 뒤 단계 T_grok "
        "| 설정 해시 같음 | 학습 커밋 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    by_id = {r["run_id"]: r for r in rows}
    pairs = [
        ("cross", "p1_exp01_cross_r1-h05_i0m0o0", "p2_exp02_cross_r1_i0m0o0"),
        ("pmix", "p1_exp01_pmix_r1-h11_i0m0o0", "p2_exp02_pmix_r1_i0m0o0"),
        ("crosshash", "p1_exp01_crosshash_r1-h12_i0m0o0", "p3_exp04_crosshash_r1_i0m0o0"),
    ]
    for a, p1, later in pairs:
        x, y = by_id.get(p1), by_id.get(later)
        if not x or not y:
            md.append(f"| {NAME[a]} | {p1} 또는 {later} 없음 | | | | | |")
            continue
        md.append(
            f"| {NAME[a]} | `{p1}` | {f0(x['t_grok'])} | `{later}` | {f0(y['t_grok'])} "
            f"| {'예' if x['config_sha256'] == y['config_sha256'] else '아니오'} "
            f"| {x['git_commit']} → {y['git_commit']} |"
        )

    # 3. ρ 100% 아키텍처 비교
    md += ["", "## 3. ρ 100% (완전 연결) 에서 아키텍처 비교", ""]
    md += ["P1 은 선택 시도(Seed 0) 1회, P2 · P3 는 ρ 100% Seed 0 ~ 2. Dense 계열은 P1 뿐이다.", ""]
    md += [
        "| 아키텍처 | run | Grokking | T_mem | T_grok | T_grok/T_mem |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for a in NAME:
        rs = [r for r in rows if r["arch"] == a and r["rho"] == 1.0 and r["picked"]]
        if not rs:
            continue
        tg = [r["t_grok"] for r in rs if r["grok"]]
        ratios = [f"{r['t_grok'] / r['t_mem']:.1f}" for r in rs if r["grok"] and r["t_mem"]]
        md.append(
            f"| {NAME[a]} | {len(rs)} | {sum(r['grok'] for r in rs)}/{len(rs)} "
            f"| {', '.join(f0(r['t_mem']) for r in rs)} | {', '.join(f0(v) for v in tg) or '—'} "
            f"| {', '.join(ratios)} |"
        )

    # 4. Cross 계열 4종 AFT
    c4 = [r for r in rows if r["phase"] in ("p2", "p3") and r["arch"] in CROSS4]
    md += ["", "## 4. Cross 계열 4종 통합 (P2 ∪ P3, 120회)", ""]
    md += [
        "Weibull AFT, log $T_{grok}$ ~ x + 아키텍처 (기준 = 학습 Router Cross-Model). "
        "음수면 빠르다.",
        "",
    ]
    md += ["| 항 | 계수 | 95% CI | 시간 비 |", "| --- | --- | --- | --- |"]
    cols = [lambda r: density.to_x(r["rho"])] + [
        (lambda r, a=a: float(r["arch"] == a)) for a in CROSS4[1:]
    ]
    _, tab = aft_table(c4, cols, ["x = log10(ρ+0.005)"] + [NAME[a] for a in CROSS4[1:]])
    for name, c, lo, hi in tab:
        md.append(f"| {name} | {c:+.2f} | {lo:+.2f} ~ {hi:+.2f} | ×{math.exp(c):.2f} |")
    md += ["", "Grokking 비율 (ρ ≤ 6% · ρ ≥ 10%):", ""]
    md += ["| 아키텍처 | ρ ≤ 6% | ρ ≥ 10% |", "| --- | --- | --- |"]
    for a in CROSS4:
        lo_ = [r for r in c4 if r["arch"] == a and r["rho"] <= 0.06]
        hi_ = [r for r in c4 if r["arch"] == a and r["rho"] >= 0.1]
        md.append(
            f"| {NAME[a]} | {sum(r['grok'] for r in lo_)}/{len(lo_)} "
            f"| {sum(r['grok'] for r in hi_)}/{len(hi_)} |"
        )

    # 5. C_eff
    ce = [r for r in c4 if r["c_eff"] is not None]
    mu = float(np.mean([r["c_eff"] for r in ce]))
    sd = float(np.std([r["c_eff"] for r in ce]))
    rhos = sorted({r["rho"] for r in ce})
    md += ["", "## 5. $C_{eff}$ 가 ρ · 아키텍처 너머로 시점을 설명하는가 (P2 ∪ P3)", ""]
    md += [
        "Weibull AFT. $C_{eff}$ 는 표준화(1 SD 당). 음수면 $C_{eff}$ 가 클수록 빠르다. "
        "H2 의 확증 판정(P2 ∪ P4, LOCO C-index)과는 다른 탐색 분석이다.",
        "",
        "| 모형 | $C_{eff}$ 계수 | 95% CI | 시간 비 (1 SD) |",
        "| --- | --- | --- | --- |",
    ]
    z = [lambda r: (r["c_eff"] - mu) / sd]
    arch_d = [(lambda r, a=a: float(r["arch"] == a)) for a in CROSS4[1:]]
    rho_d = [(lambda r, v=v: float(r["rho"] == v)) for v in rhos[1:]]
    for label, cols in (
        ("C_eff + 아키텍처", z + arch_d),
        ("C_eff + x + 아키텍처", z + [lambda r: density.to_x(r["rho"])] + arch_d),
        ("C_eff + ρ 범주(10) + 아키텍처", z + rho_d + arch_d),
    ):
        sub = ce
        t = np.array([r["t_grok"] if r["grok"] else r["steps"] for r in sub], float)
        e = np.array([r["grok"] for r in sub])
        X = np.array([[f(r) for f in cols] for r in sub], float)
        fit = stats.weibull_aft(t, e, X)

        def stat(ix, t=t, e=e, X=X):
            return stats.weibull_aft(t[ix], e[ix], X[ix]).coef[1]

        lo, hi = stats.percentile_ci(strat_boot(sub, stat, seed=11))
        md.append(
            f"| {label} | {fit.coef[1]:+.2f} | {lo:+.2f} ~ {hi:+.2f} "
            f"| ×{math.exp(fit.coef[1]):.2f} |"
        )

    (HERE / "analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
