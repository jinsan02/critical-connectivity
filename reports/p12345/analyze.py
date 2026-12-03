"""P1 ~ P5 종합 분석: 파트별 결과와 교호작용 (탐색, 판정에 쓰지 않는다) → analysis.md · runs.csv.

    python reports/p12345/analyze.py   (CPU, MKL_THREADING_LAYER=SEQUENTIAL, T-012)

확증 판정은 ``reports/p4/density.md`` (H3 · H2 · H1) 와 ``reports/v2/confirm.md`` (H8 · H9 · H2b).
여기서는 그 밖의 탐색 비교와 교호작용 검정을 모은다.

교호작용은 Weibull AFT (log T, 중도절단 포함) 에 곱 항을 넣은 모형과 뺀 모형의
우도비 검정(LRT, χ²)으로 본다. 곱 항 계수의 95% CI 는 층화 군집 Bootstrap
(아키텍처마다 군집을 따로 뽑는다, 군집 = mask_seed, P3b 는 init_seed). 검정이 여러 개라
마지막 표에서 Holm 보정 p 를 함께 적는다.
"""

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.analysis import density, stats  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = ROOT / "experiments" / "runs"
N_BOOT = 1000
PARTS = ("p1", "p2", "p3", "p3b", "p4", "p5")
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
ROUTED = ("cross", "crosshash", "crossrand")
CROSS4 = ["cross", "crosshash", "crossrand", "pmix"]
TESTS = []  # (파트, 검정, LRT 통계량, df, p)


# ---------------------------------------------------------------- 읽기


def train_collapses(acc) -> int:
    n, hi = 0, False
    for a in acc:
        if a is None:
            continue
        if a >= 0.95:
            hi = True
        elif hi and a < 0.5:
            n, hi = n + 1, False
    return n


def n_eff_window(t, lo: int, hi: int) -> float | None:
    """첫 층 블록 사용 비율의 exp 엔트로피, lo < step ≤ hi 평균 (reports/p3/routing.py 와 같음)."""
    vals = []
    for st, u in zip(t["step"], t["block_usage"], strict=True):
        if u and lo < st <= hi:
            p = np.clip(np.asarray(u[0], float), 1e-12, 1.0)
            p = p / p.sum()
            vals.append(math.exp(-float((p * np.log(p)).sum())))
    return float(np.mean(vals)) if vals else None


def part_of(name: str) -> str | None:
    ph = name.split("_")[0]
    if ph == "p3" and name.startswith("p3_exp04_cross_k"):
        return "p3b"
    return ph if ph in PARTS else None


def load():
    rows = []
    for d in sorted(RUNS.iterdir()):
        part = part_of(d.name)
        if part is None or not (d / "summary.json").exists():
            continue
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        cols = ["step", "train_acc", "eval_acc"]
        routed = s["arch"] in ROUTED and part != "p1"
        if routed:
            cols.append("block_usage")
        t = pq.read_table(d / "metrics.parquet", columns=cols).to_pydict()
        cf = d / "ceff.json"
        m = cfg["model"]
        rows.append(
            {
                "run_id": d.name,
                "part": part,
                "arch": s["arch"],
                "rho": 1.0 if s.get("rho") is None else float(s["rho"]),
                "seed": int(s["init_seed"]),
                "mask": s.get("mask_seed"),
                "rank": m.get("adapter_rank"),
                "force_k": m.get("force_k"),
                "grok": int(s["t_grok"] is not None),
                "t_grok": s["t_grok"],
                "t_mem": s["t_mem"],
                "steps": s["steps_done"],
                "stop": s.get("stop_reason"),
                "max_val": round(float(s.get("max_eval_acc") or 0), 4),
                "final_val": round(float(s["eval_acc"]), 4),
                "anti_grok": int(s.get("anti_grok") or 0),
                "train_collapses": train_collapses(t["train_acc"]),
                "c_eff": json.loads(cf.read_text(encoding="utf-8"))["c_eff"]
                if cf.exists()
                else None,
                "n_eff": n_eff_window(t, 0, 1000) if routed else None,
                "n_eff_post": n_eff_window(t, 1000, 3000) if routed else None,
                "steps_per_s": round(float(s["steps_per_s"]), 1),
                "wall_h": round(float(s["wall_s"]) / 3600, 3),
                "git_commit": s["git_commit"][:7],
                "git_dirty": s.get("git_dirty"),
            }
        )
    return rows


# ---------------------------------------------------------------- 통계 도구


def med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def f0(v):
    return "—" if v is None else f"{v:,.0f}"


def pct(v):
    return f"{100 * v:.1f}%" if v < 0.1 else f"{100 * v:.0f}%"


def tte(rows):
    t = np.array([r["t_grok"] if r["grok"] else r["steps"] for r in rows], float)
    e = np.array([r["grok"] for r in rows])
    return t, e


def design(rows, cols):
    return np.array([[f(r) for f in cols] for r in rows], float).reshape(len(rows), len(cols))


def fit(rows, cols):
    t, e = tte(rows)
    return stats.weibull_aft(t, e, design(rows, cols))


def by_mask(r):
    return r["mask"] if r["mask"] is not None else r["seed"]


def by_seed(r):
    return r["seed"]


def boot_ci(rows, cols, k, cluster=by_mask, seed=0):
    """cols 의 k 번째 계수(0부터) 의 층화 군집 Bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    t, e = tte(rows)
    X = design(rows, cols)
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(r["arch"], {}).setdefault(cluster(r), []).append(i)
    out = []
    for _ in range(N_BOOT):
        idx = []
        for groups in by.values():
            keys = list(groups)
            for c in rng.choice(len(keys), size=len(keys), replace=True):
                idx += groups[keys[c]]
        ix = np.array(idx)
        if e[ix].sum() < 2:
            continue
        out.append(stats.weibull_aft(t[ix], e[ix], X[ix]).coef[k + 1])
    return stats.percentile_ci(np.array(out))


def lrt(rows, base, extra):
    b, f = fit(rows, base), fit(rows, base + extra)
    lr = max(0.0, 2 * (f.loglik - b.loglik))
    return lr, len(extra), float(chi2.sf(lr, len(extra))), f


def pfmt(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def inter_block(md, part, label, rows, base, extra, names, cluster=by_mask, seed=0):
    """교호작용 한 건: LRT + 곱 항 계수 · CI 표 행."""
    lr, df, p, f = lrt(rows, base, extra)
    TESTS.append((part, label, lr, df, p))
    md.append(f"- **{label}** ({len(rows)}회): LRT χ² = {lr:.2f}, df {df}, p {pfmt(p)}")
    for j, name in enumerate(names):
        k = len(base) + j
        lo, hi = boot_ci(rows, base + extra, k, cluster=cluster, seed=seed + j)
        c = f.coef[k + 1]
        md.append(f"  - {name}: {c:+.2f} (CI {lo:+.2f} ~ {hi:+.2f}, 시간 비 ×{math.exp(c):.2f})")
    return p


def coef_line(rows, cols, k, name, cluster=by_mask, seed=0, per=1.0):
    f = fit(rows, cols)
    lo, hi = boot_ci(rows, cols, k, cluster=cluster, seed=seed)
    c = f.coef[k + 1]
    return f"{name}: {c:+.2f} (CI {lo:+.2f} ~ {hi:+.2f}, 시간 비 ×{math.exp(c * per):.2f})"


def is_(a):
    return lambda r, a=a: float(r["arch"] == a)


def X_RHO(r):
    return density.to_x(r["rho"])


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for j, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - j) * ps[i]))
        adj[i] = run
    return adj


def summary_rows(md, rs_groups):
    md += [
        "| 조건 | run | Grokking | KM 중앙 T_grok | 중앙 T_mem | Val 최고 ≥ 0.95 | Train 붕괴 "
        "| 반-Grokking | GPU 시간 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for label, rs in rs_groups:
        km = stats.kaplan_meier(*tte(rs))
        md.append(
            f"| {label} | {len(rs)} | {sum(r['grok'] for r in rs)}/{len(rs)} | {f0(km.median)} "
            f"| {f0(med([r['t_mem'] for r in rs]))} "
            f"| {sum(r['max_val'] >= 0.95 for r in rs)}/{len(rs)} "
            f"| {sum(1 for r in rs if r['train_collapses'])} | {sum(r['anti_grok'] for r in rs)} "
            f"| {sum(r['wall_h'] for r in rs):.1f} |"
        )
    md.append("")


# ---------------------------------------------------------------- 본문


def main():
    rows = load()
    with open(HERE / "runs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    P = {p: [r for r in rows if r["part"] == p] for p in PARTS}
    md = ["# P1 ~ P5 종합 분석: 파트별 결과와 교호작용 (탐색, 판정 없음)", ""]
    md += [
        f"`python reports/p12345/analyze.py`. run {len(rows)}개 ("
        + " · ".join(f"{k.upper()} {len(v)}" for k, v in P.items())
        + f"). Bootstrap {N_BOOT}회. 확증 판정은 `reports/p4/density.md` · "
        "`reports/v2/confirm.md`.",
        "",
    ]

    # 0. 전체 계산
    md += [
        "## 0. 파트별 계산",
        "",
        "| 파트 | run | Grokking | GPU 시간 | 학습 커밋 | git_dirty 1 |",
    ]
    md += ["| --- | --- | --- | --- | --- | --- |"]
    for p, rs in P.items():
        md.append(
            f"| {p.upper()} | {len(rs)} | {sum(r['grok'] for r in rs)}/{len(rs)} "
            f"| {sum(r['wall_h'] for r in rs):.1f} "
            f"| {', '.join(sorted({r['git_commit'] for r in rs}))} "
            f"| {sum(r['git_dirty'] == 1 for r in rs)} |"
        )
    md += [
        f"| 합 | {len(rows)} | {sum(r['grok'] for r in rows)}/{len(rows)} "
        f"| {sum(r['wall_h'] for r in rows):.1f} | | |",
        "",
    ]

    # 1. P1
    md += ["## 1. P1 — 아키텍처 7종 HP 탐색 (Gate 2.5 이전, 탐색 데이터)", ""]
    summary_rows(
        md,
        [
            (NAME[a], [r for r in P["p1"] if r["arch"] == a])
            for a in NAME
            if any(r["arch"] == a for r in P["p1"])
        ],
    )
    md += ["HP 시도(lr · wd)가 아키텍처마다 달라 교호작용 검정 대상이 아니다.", ""]

    # 2. P2
    p2 = P["p2"]
    md += ["## 2. P2 — 학습 Router Cross-Model vs B-5, ρ 10단계 × Seed 3", ""]
    summary_rows(md, [(NAME[a], [r for r in p2 if r["arch"] == a]) for a in ("cross", "pmix")])
    md.append("- 주효과 " + coef_line(p2, [X_RHO, is_("pmix")], 0, "x = log10(ρ+0.005)", seed=10))
    inter_block(
        md,
        "P2",
        "아키텍처 × ρ",
        p2,
        [X_RHO, is_("pmix")],
        [lambda r: X_RHO(r) * is_("pmix")(r)],
        ["x × B-5"],
        seed=20,
    )
    md.append("")

    # 3. P3 (+ P2 학습 Router)
    p3 = P["p3"]
    md += ["## 3. P3 — Router 종류 (해시 · 고정 무작위), ρ 10단계 × Seed 3", ""]
    summary_rows(
        md, [(NAME[a], [r for r in p3 if r["arch"] == a]) for a in ("crosshash", "crossrand")]
    )
    inter_block(
        md,
        "P3",
        "Router(해시 vs 무작위) × ρ",
        p3,
        [X_RHO, is_("crossrand")],
        [lambda r: X_RHO(r) * is_("crossrand")(r)],
        ["x × 무작위"],
        seed=30,
    )
    r3 = [r for r in p2 + p3 if r["arch"] in ROUTED]
    inter_block(
        md,
        "P2+P3",
        "Router 3종 × ρ (P2 학습 Router 포함)",
        r3,
        [X_RHO, is_("crosshash"), is_("crossrand")],
        [lambda r: X_RHO(r) * is_("crosshash")(r), lambda r: X_RHO(r) * is_("crossrand")(r)],
        ["x × 해시", "x × 무작위"],
        seed=40,
    )
    md.append("")

    # 4. P4
    p4 = P["p4"]
    md += ["## 4. P4 — 학습 Router Cross-Model vs B-5, ρ 4단계 × init 5 × mask 4", ""]
    summary_rows(
        md,
        [
            (f"{NAME[a]} ρ {pct(v)}", [r for r in p4 if r["arch"] == a and r["rho"] == v])
            for a in ("cross", "pmix")
            for v in sorted({r["rho"] for r in p4})
        ],
    )
    base = [X_RHO, is_("pmix")]
    inter_block(
        md,
        "P4",
        "아키텍처 × ρ",
        p4,
        base,
        [lambda r: X_RHO(r) * is_("pmix")(r)],
        ["x × B-5"],
        seed=50,
    )
    masks = sorted({r["mask"] for r in p4})[1:]
    inits = sorted({r["seed"] for r in p4})[1:]
    md.append("- Seed 효과 (아키텍처 안, LRT):")
    for a in ("cross", "pmix"):
        sub = [r for r in p4 if r["arch"] == a]
        for lab, extra in (
            ("mask_seed (그래프)", [(lambda r, m=m: float(r["mask"] == m)) for m in masks]),
            ("init_seed (초기값)", [(lambda r, s=s: float(r["seed"] == s)) for s in inits]),
        ):
            lr, df, p, _ = lrt(sub, [X_RHO], extra)
            TESTS.append(("P4", f"{NAME[a]}: {lab} 주효과", lr, df, p))
            md.append(f"  - {NAME[a]}: {lab} χ² = {lr:.2f}, df {df}, p {pfmt(p)}")
    lr, df, p, _ = lrt(
        p4,
        base + [(lambda r, m=m: float(r["mask"] == m)) for m in masks],
        [(lambda r, m=m: float(r["mask"] == m) * is_("pmix")(r)) for m in masks],
    )
    TESTS.append(("P4", "아키텍처 × mask_seed", lr, df, p))
    md.append(f"- **아키텍처 × mask_seed** (160회): LRT χ² = {lr:.2f}, df {df}, p {pfmt(p)}")
    cr = [r for r in p4 if r["arch"] == "cross"]
    lr, df, p, _ = lrt(
        cr,
        [X_RHO] + [(lambda r, m=m: float(r["mask"] == m)) for m in masks],
        [(lambda r, m=m: float(r["mask"] == m) * X_RHO(r)) for m in masks],
    )
    TESTS.append(("P4", "학습 Router: mask_seed × ρ", lr, df, p))
    md.append(f"- **학습 Router: mask_seed × ρ** (80회): LRT χ² = {lr:.2f}, df {df}, p {pfmt(p)}")
    md += ["", "mask_seed × init_seed 별 Grokking (학습 Router, ρ 4단계 합, 칸마다 4회):", ""]
    md += [
        "| mask \\ init | " + " | ".join(str(s) for s in sorted({r["seed"] for r in cr})) + " |",
        "| --- |" + " --- |" * len({r["seed"] for r in cr}),
    ]
    for m in sorted({r["mask"] for r in cr}):
        cells = []
        for s in sorted({r["seed"] for r in cr}):
            rs = [r for r in cr if r["mask"] == m and r["seed"] == s]
            cells.append(f"{sum(r['grok'] for r in rs)}/{len(rs)}")
        md.append(f"| {m} | " + " | ".join(cells) + " |")
    md.append("")

    # 5. P3b
    pb = P["p3b"]
    md += ["## 5. P3b — Router 0 분배 강제 k ∈ {1, 2, 8} (처음 1,000 스텝)", ""]
    md += [
        "| k | run | Grokking | KM 중앙 T_grok | 강제 중 $n_{eff}$ 중앙 "
        "| 풀린 뒤(1,000 ~ 3,000) $n_{eff}$ 중앙 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for k in sorted({r["force_k"] for r in pb}):
        rs = [r for r in pb if r["force_k"] == k]
        md.append(
            f"| {k} | {len(rs)} | {sum(r['grok'] for r in rs)}/{len(rs)} "
            f"| {f0(stats.kaplan_meier(*tte(rs)).median)} | {med([r['n_eff'] for r in rs]):.2f} "
            f"| {med([r['n_eff_post'] for r in rs]):.2f} |"
        )
    md += [
        "",
        "- "
        + coef_line(
            pb,
            [lambda r: math.log2(r["force_k"])],
            0,
            "log2 k (H8 과 같은 모형, 군집 = init_seed)",
            cluster=by_seed,
            seed=60,
        ),
    ]
    md.append(
        "- "
        + coef_line(
            pb,
            [lambda r: math.log(r["n_eff_post"])],
            0,
            "ln 풀린 뒤 $n_{eff}$ (탐색)",
            cluster=by_seed,
            seed=61,
        )
    )
    md += ["- init_seed 가 같은 run 끼리 k 를 바꿨을 때 T_grok (중도절단은 —):", ""]
    md += ["| init_seed | k=1 | k=2 | k=8 |", "| --- | --- | --- | --- |"]
    for s in sorted({r["seed"] for r in pb}):
        cells = []
        for k in (1, 2, 8):
            rs = [r for r in pb if r["seed"] == s and r["force_k"] == k]
            cells.append(f0(rs[0]["t_grok"]) if rs else "")
        md.append(f"| {s} | " + " | ".join(cells) + " |")
    md.append("")

    # 6. P5
    p5 = P["p5"]
    md += ["## 6. P5 — Adapter rank 6단계 × {학습 Router Cross-Model, B-5} × s 0 ~ 4 (ρ 6.1%)", ""]
    summary_rows(
        md,
        [
            (f"{NAME[a]} rank {k}", [r for r in p5 if r["arch"] == a and r["rank"] == k])
            for a in ("cross", "pmix")
            for k in sorted({r["rank"] for r in p5})
        ],
    )
    lrk = [lambda r: math.log2(r["rank"]), is_("pmix")]
    md.append("- 주효과 " + coef_line(p5, lrk, 0, "log2 rank", seed=70))
    inter_block(
        md,
        "P5",
        "아키텍처 × rank",
        p5,
        lrk,
        [lambda r: math.log2(r["rank"]) * is_("pmix")(r)],
        ["log2 rank × B-5"],
        seed=80,
    )
    ss = sorted({r["seed"] for r in p5})[1:]
    for a in ("cross", "pmix"):
        sub = [r for r in p5 if r["arch"] == a]
        lr, df, p, _ = lrt(
            sub,
            [lambda r: math.log2(r["rank"])],
            [(lambda r, s=s: float(r["seed"] == s)) for s in ss],
        )
        TESTS.append(("P5", f"{NAME[a]}: Seed s 주효과", lr, df, p))
        md.append(f"- {NAME[a]}: Seed s 주효과 χ² = {lr:.2f}, df {df}, p {pfmt(p)}")
    lr, df, p, _ = lrt(
        p5,
        lrk + [(lambda r, s=s: float(r["seed"] == s)) for s in ss],
        [(lambda r, s=s: float(r["seed"] == s) * is_("pmix")(r)) for s in ss],
    )
    TESTS.append(("P5", "아키텍처 × Seed s", lr, df, p))
    md.append(f"- **아키텍처 × Seed s** (60회): LRT χ² = {lr:.2f}, df {df}, p {pfmt(p)}")
    c5 = [r for r in p5 if r["arch"] == "cross"]
    md += ["", "학습 Router Cross-Model: Seed s × rank 별 T_grok (— 는 중도절단):", ""]
    ranks = sorted({r["rank"] for r in c5})
    md += [
        "| s \\ rank | " + " | ".join(str(k) for k in ranks) + " |",
        "| --- |" + " --- |" * len(ranks),
    ]
    for s in sorted({r["seed"] for r in c5}):
        cells = []
        for k in ranks:
            rs = [r for r in c5 if r["seed"] == s and r["rank"] == k]
            cells.append(f0(rs[0]["t_grok"]) if rs else "")
        md.append(f"| {s} | " + " | ".join(cells) + " |")
    md.append("")

    # 7. 파트 통합
    md += ["## 7. 파트를 묶은 교호작용", ""]
    c4 = [r for r in rows if r["part"] in ("p2", "p3", "p4") and r["arch"] in CROSS4]
    base = [X_RHO] + [is_(a) for a in CROSS4[1:]]
    inter_block(
        md,
        "P2+P3+P4",
        "아키텍처 4종 × ρ",
        c4,
        base,
        [(lambda r, a=a: X_RHO(r) * is_(a)(r)) for a in CROSS4[1:]],
        [f"x × {NAME[a]}" for a in CROSS4[1:]],
        seed=90,
    )
    md.append("  - 아키텍처별 ρ 기울기 (x 계수, 단독 적합):")
    for i, a in enumerate(CROSS4):
        sub = [r for r in c4 if r["arch"] == a]
        md.append("    - " + coef_line(sub, [X_RHO], 0, NAME[a], seed=95 + i))

    ce = [
        r
        for r in rows
        if r["part"] in ("p2", "p3", "p4", "p5") and r["arch"] in CROSS4 and r["c_eff"] is not None
    ]
    mu = float(np.mean([r["c_eff"] for r in ce]))
    sd = float(np.std([r["c_eff"] for r in ce]))
    archs = [a for a in CROSS4[1:] if any(r["arch"] == a for r in ce)]

    def z(r):
        return (r["c_eff"] - mu) / sd

    inter_block(
        md,
        "P2~P5",
        "$C_{eff}$ × 아키텍처 (x 보정)",
        ce,
        [z, X_RHO] + [is_(a) for a in archs],
        [(lambda r, a=a: z(r) * is_(a)(r)) for a in archs],
        [f"$C_{{eff}}$ × {NAME[a]}" for a in archs],
        seed=110,
    )
    rt = [r for r in rows if r["n_eff"] is not None and r["part"] in ("p2", "p3", "p4")]
    rarch = [a for a in ROUTED[1:] if any(r["arch"] == a for r in rt)]
    inter_block(
        md,
        "P2+P3+P4",
        "ln $n_{eff}$ × Router 종류 (x 보정)",
        rt,
        [lambda r: math.log(r["n_eff"]), X_RHO] + [is_(a) for a in rarch],
        [(lambda r, a=a: math.log(r["n_eff"]) * is_(a)(r)) for a in rarch],
        [f"ln $n_{{eff}}$ × {NAME[a]}" for a in rarch],
        seed=120,
    )
    # 단계(배치) 효과: 학습 Router · B-5, ρ 6 ~ 10% 구간의 P2 vs P4
    band = [
        r
        for r in rows
        if r["part"] in ("p2", "p4")
        and r["arch"] in ("cross", "pmix")
        and 0.055 <= r["rho"] <= 0.105
    ]
    md.append("- 단계 효과 (ρ 6 ~ 10%, P2 vs P4, 같은 아키텍처 · ρ 보정):")
    for a in ("cross", "pmix"):
        sub = [r for r in band if r["arch"] == a]
        lr, df, p, f = lrt(sub, [X_RHO], [lambda r: float(r["part"] == "p4")])
        TESTS.append(("P2+P4", f"{NAME[a]}: 단계(P4) 효과", lr, df, p))
        md.append(
            f"  - {NAME[a]} ({len(sub)}회): P4 계수 {f.coef[2]:+.2f} (×{math.exp(f.coef[2]):.2f}), "
            f"χ² = {lr:.2f}, p {pfmt(p)}"
        )
    md.append("")

    # 8. 검정 모음
    adj = holm([t[4] for t in TESTS])
    md += ["## 8. 검정 모음 (Holm 보정은 이 표 전체를 한 묶음으로)", ""]
    md += ["| 파트 | 검정 | χ² | df | p | Holm p |", "| --- | --- | --- | --- | --- | --- |"]
    for (part, lab, lr, df, p), a in zip(TESTS, adj, strict=True):
        md.append(f"| {part} | {lab} | {lr:.2f} | {df} | {pfmt(p)} | {pfmt(a)} |")

    (HERE / "analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
