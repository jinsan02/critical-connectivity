"""README · 위키용 결과 그림 (01 ~ 06). 수치는 원장(experiments/LEDGER.tsv)에서 뽑고,
확증 판정 값(02)과 기울기 주석(04 · 06)은 각 단계 보고서
(reports/*/confirm.md · density.md, reports/p12345/)의 동결 코드 출력을 옮긴다.
    python reports/figures/plots.py
그림 톤은 strata-local-llm 과 같다 (종이색 바탕 · Open Color · 나눔손글씨 펜 · Lucide 아이콘)."""

import math
import os
from collections import defaultdict
from datetime import datetime, timedelta

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as md
import matplotlib.pyplot as plt
from matplotlib import font_manager

here = os.path.dirname(os.path.abspath(__file__))
LEDGER = os.path.join(here, "..", "..", "experiments", "LEDGER.tsv")
font_manager.fontManager.addfont(
    os.path.join(here, "fonts", "NanumPenScript-Regular.ttf")
)  # 나눔손글씨 펜 (OFL)
plt.rcParams.update(
    {
        "font.family": ["Nanum Pen", "Malgun Gothic"],
        "axes.unicode_minus": False,
        "font.size": 16,
        "figure.facecolor": "#fffdf7",
        "axes.facecolor": "#fffdf7",
        "savefig.facecolor": "#fffdf7",
        "axes.edgecolor": "#ced4da",
        "axes.labelcolor": "#495057",
        "xtick.color": "#495057",
        "ytick.color": "#495057",
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#eceff1",
        "grid.linewidth": 1.0,
    }
)
SURF, INK, INK2, MUTED = "#fffdf7", "#343a40", "#495057", "#868e96"
BLUE, ORANGE, VIOLET, GREEN, GRAY, RED = (
    "#228be6",
    "#f76707",
    "#7950f2",
    "#2f9e44",
    "#adb5bd",
    "#e03131",
)
ICONS = os.path.join(here, "icons")
CENS_Y = 140_000  # 중도절단 표시 높이 (S_max 100K 위)


def title(fig, t, s, icon=None):
    x = 0.02
    if icon:
        W, H = fig.get_size_inches()
        hh, ww = 0.34 / H, 0.34 / W
        iax = fig.add_axes([0.02, 0.975 - hh + 0.005, ww, hh])
        iax.imshow(plt.imread(os.path.join(ICONS, f"icon-{icon}.png")))
        iax.axis("off")
        x = 0.02 + ww + 0.1 / W
    fig.text(x, 0.975, t, fontsize=21.8, color=INK, va="top")
    fig.text(0.02, 0.975 - 0.62 / fig.get_size_inches()[1], s, fontsize=14.5, color=INK2, va="top")


def save(fig, name):
    fig.savefig(os.path.join(here, name), dpi=200)
    plt.close(fig)
    print("wrote", name)


# 원장 ---------------------------------------------------------------------------
H = None
R = []
for ln in open(LEDGER, encoding="utf-8"):
    f = ln.rstrip("\n").split("\t")
    if H is None:
        H = f
        continue
    r = dict(zip(H, f, strict=False))
    if r["status"] == "ok":
        R.append(r)
assert len(R) == 525, len(R)


def num(v):
    return None if v in ("NA", "") else float(v)


for r in R:
    r["rho_f"] = num(r["rho"])
    r["tg"] = num(r["t_grok"]) if r["censored"] == "0" else None  # None = Grokking 안 함 (중도절단)
    r["kst"] = datetime.strptime(r["ts_utc"], "%Y-%m-%dT%H:%M:%SZ") + timedelta(hours=9)


def sel(**kw):
    return [r for r in R if all(r[k] == v for k, v in kw.items())]


def xr(rho):  # 분석과 같은 x = log10(ρ + 0.005)
    return math.log10(rho + 0.005)


RHO_TICKS = [0, 0.01, 0.02, 0.04, 0.1, 0.25, 1.0]


def rho_axis(ax):
    ax.set_xticks([xr(v) for v in RHO_TICKS])
    ax.set_xticklabels([f"{v * 100:g}%" for v in RHO_TICKS], fontsize=13.5)
    ax.set_xlabel("연결 밀도 ρ", fontsize=14.5)


def median(v):
    v = sorted(v)
    n = len(v)
    return None if n == 0 else (v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# 01 실험 운영: run 누적 ------------------------------------------------------------
PH = [
    ("p0", "P0 Gate 2", GRAY),
    ("p1", "P1 파일럿", "#74c0fc"),
    ("p2", "P2 밀도", BLUE),
    ("p3", "P3 · P3b Router", VIOLET),
    ("p4", "P4 정밀 밀도", "#1864ab"),
    ("p5", "P5 rank", GREEN),
    ("p6", "P6 중요 경로", ORANGE),
    ("p7", "P7 add113", RED),
]
fig, ax = plt.subplots(figsize=(11, 5.6))
fig.subplots_adjust(left=0.07, right=0.97, top=0.8, bottom=0.14)
rs = sorted(R, key=lambda r: r["kst"])
for ph, lab, col in PH:
    pts = [(r["kst"], i + 1) for i, r in enumerate(rs) if r["phase"] == ph]
    ax.scatter(
        [p[0] for p in pts],
        [p[1] for p in pts],
        s=9,
        color=col,
        label=f"{lab} ({len(pts)})",
        zorder=3,
    )
for d, lab in [
    ("2026-11-28 17:53", "prereg-v1"),
    ("2026-12-02 12:05", "v2"),
    ("2026-12-04 09:42", "v2.1"),
    ("2026-12-06 17:16", "v2.2"),
]:
    t = datetime.strptime(d, "%Y-%m-%d %H:%M")
    ax.axvline(t, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(t, 535, lab, fontsize=13, color=INK2, ha="center", va="bottom")
ax.set_ylim(0, 580)
ax.set_ylabel("끝난 run 누적", fontsize=14.5)
ax.xaxis.set_major_formatter(md.DateFormatter("%m-%d"))
ax.legend(loc="lower right", fontsize=12.5, frameon=False, ncol=2, markerscale=2.2)
gpu = sum(float(r["wall_s"]) for r in R if r["wall_s"] != "NA") / 3600
title(
    fig,
    "11일 동안 run 525회, 실패 0회 (P2 이후)",
    f"본체 RTX 5070 Ti 한 장 · 원장 wall 합 {gpu:.0f}시간 · "
    "점선은 사전등록 동결 시점 (그 뒤 판정 기준 고정)",
    "timer",
)
save(fig, "01_runs_timeline.png")

# 02 확증 가설 8개 ---------------------------------------------------------------
HYP = [  # (이름, 설명, 추정, 하한, 상한, 기준선, 기준 띠, 판정, 축 라벨, log축)
    (
        "H3",
        "임계 밀도가 있다",
        -3.50,
        None,
        None,
        4.0,
        None,
        "지지 안 됨",
        "ΔAIC (기준 ≥ 4)",
        False,
    ),
    (
        "H2",
        "C_eff 가 예측을 더한다",
        -0.022,
        -0.060,
        0.038,
        0.0,
        None,
        "지지 안 됨",
        "Δ C-index 95% CI (하한 > 0)",
        False,
    ),
    (
        "H1",
        "두 아키텍처 임계점이 같다",
        None,
        -0.796,
        0.287,
        None,
        (-0.15, 0.15),
        "판정 불가",
        "차이 90% 구간 (±0.15 안) · 정의 안 된 반복 33%",
        False,
    ),
    (
        "H8",
        "첫 Router 분배를 넓히면 늦다",
        -0.068,
        -0.475,
        0.565,
        0.0,
        None,
        "지지 안 됨",
        "log2 k 계수 95% CI · 단측 p 0.649",
        False,
    ),
    (
        "H9",
        "Adapter rank 가 작으면 늦다",
        -0.179,
        -0.356,
        0.113,
        0.0,
        None,
        "지지 안 됨",
        "계수 95% CI · 단측 p 0.098",
        False,
    ),
    (
        "H2b",
        "C_eff 가 다른 지표를 넘는다",
        0.155,
        -0.104,
        0.369,
        0.0,
        None,
        "지지 안 됨",
        "Δ C-index 95% CI (하한 > 0)",
        False,
    ),
    (
        "H5",
        "중요 경로 마스크가 빠르다",
        1.07,
        0.72,
        1.69,
        1.0,
        None,
        "지지 안 됨",
        "시간 비 95% CI (< 1 이면 빠름) · 단측 p 0.612",
        True,
    ),
    (
        "H7",
        "p = 113 에서도 기울기가 같다",
        0.765,
        0.123,
        1.475,
        None,
        (-0.999, 0.999),
        "지지 안 됨\n(정밀하지 않음)",
        "Δβ 90% CI (±0.999 안)",
        False,
    ),
]
fig = plt.figure(figsize=(11, 10.6))
gs = fig.add_gridspec(len(HYP), 1, left=0.33, right=0.8, top=0.86, bottom=0.07, hspace=1.1)
for i, (h, d, est, lo, hi, ref, band, verdict, xl, lg) in enumerate(HYP):
    ax = fig.add_subplot(gs[i])
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
    vals = [v for v in (est, lo, hi, ref) if v is not None] + (list(band) if band else [])
    a, b = min(vals), max(vals)
    if lg:
        ax.set_xscale("log")
        ax.set_xlim(a / 1.25, b * 1.25)
        ax.set_xticks([0.75, 1, 1.5])
        ax.set_xticklabels(["×0.75", "×1", "×1.5"])
        ax.minorticks_off()
    else:
        pad = (b - a) * 0.18
        ax.set_xlim(a - pad, b + pad)
    if band:
        ax.axvspan(*band, color="#d3f9d8", zorder=0)
    if ref is not None:
        ax.axvline(ref, color=MUTED, lw=1.2, ls=(0, (4, 3)))
    if lo is not None:
        ax.plot([lo, hi], [0, 0], color=ORANGE, lw=3, solid_capstyle="round")
    if est is not None:
        ax.plot([est], [0], "o", color=ORANGE, ms=10, mec=SURF, mew=2, zorder=3)
    ax.set_ylim(-1, 1)
    ax.tick_params(axis="x", labelsize=12.5)
    ax.set_xlabel(xl, fontsize=12.5, color=MUTED, labelpad=1)
    ax.text(
        -0.03,
        0.15,
        f"{h}  {d}",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=15.5,
        color=INK,
    )
    ax.text(
        1.04,
        0.15,
        verdict,
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=15,
        color=RED if "불가" not in verdict else MUTED,
    )
title(
    fig,
    "확증 가설 8개: 지지 0 (지지 안 됨 7 · 판정 불가 1)",
    "주황 = 추정치와 신뢰구간, 점선 = 판정 기준선, 초록 띠 = 동등성 범위. "
    "기준은 모두 결과를 보기 전 사전등록으로 동결",
    "scale",
)
save(fig, "02_hypotheses.png")

# 03 P(Grokking) 과 ρ ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 5.8))
fig.subplots_adjust(left=0.08, right=0.97, top=0.79, bottom=0.14)
for arch, col, lab, dx in [
    ("cross", BLUE, "Cross-Model 학습 Router", -0.012),
    ("pmix", ORANGE, "B-5 Parallel-Mixing", 0.012),
]:
    for ph, mk, ms in [("p2", "o", 8), ("p4", "s", 9)]:
        g = defaultdict(list)
        for r in sel(phase=ph, arch=arch):
            g[r["rho_f"]].append(r["tg"] is not None)
        xs, ys, los, his = [], [], [], []
        for rho in sorted(g):
            k, n = sum(g[rho]), len(g[rho])
            lo, hi = wilson(k, n)
            xs.append(xr(rho) + dx)
            ys.append(k / n)
            los.append(k / n - lo)
            his.append(hi - k / n)
        ax.errorbar(
            xs,
            ys,
            yerr=[los, his],
            fmt=mk,
            color=col,
            ms=ms,
            mec=col if ph == "p2" else SURF,
            mew=2 if ph == "p2" else 1.5,
            elinewidth=1.0 if ph == "p2" else 1.6,
            ecolor=col + ("55" if ph == "p2" else ""),
            capsize=0,
            label=f"{lab} · {'P2 (조건당 3회)' if ph == 'p2' else 'P4 (조건당 20회)'}",
            zorder=3,
            mfc=col if ph == "p4" else SURF,
        )
ax.axvspan(xr(0.06), xr(0.10), color="#fff3bf", zorder=0)
ax.text(
    xr(0.078),
    0.08,
    "P2 에서 '문턱' 으로\n보였던 구간 → P4 로 다시 잼",
    ha="center",
    fontsize=13,
    color="#e67700",
)
rho_axis(ax)
ax.set_ylim(-0.03, 1.08)
ax.set_ylabel("Grokking 한 비율 (Wilson 95%)", fontsize=14.5)
ax.legend(loc="lower right", fontsize=12.5, frameon=False)
title(
    fig,
    "임계 밀도는 없었다: 계단이 아니라 완만한 비탈",
    "H3 (P2 ∪ P4 220회): 변화점 모형 ΔAIC -3.50, 선형이 더 나음. "
    "B-5 는 밀도와 무관하게 거의 늘 Grokking",
    "trending-up",
)
save(fig, "03_density_pgrok.png")

# 04 Router 종류별 시점 -----------------------------------------------------------
GROUPS = [
    ("학습 Router", [("p2", "cross"), ("p4", "cross")], BLUE, "-2.00"),
    ("고정 무작위 Router", [("p3", "crossrand")], VIOLET, "-0.85"),
    ("해시 Router", [("p3", "crosshash")], GREEN, "-0.04"),
    ("B-5 Parallel-Mixing", [("p2", "pmix"), ("p4", "pmix")], ORANGE, "+0.02"),
]
fig, axs = plt.subplots(1, 4, figsize=(13, 6.4), sharey=True)
fig.subplots_adjust(left=0.07, right=0.98, top=0.71, bottom=0.13, wspace=0.08)
for ax, (lab, keys, col, slope) in zip(axs, GROUPS, strict=True):
    rr = [r for ph, a in keys for r in sel(phase=ph, arch=a)]
    g = defaultdict(list)
    for r in rr:
        x = xr(r["rho_f"])
        if r["tg"] is None:
            ax.plot([x], [CENS_Y], "x", color=MUTED, ms=6, mew=1.5)
        else:
            ax.plot([x], [r["tg"]], "o", color=col, ms=5, alpha=0.55, mec="none")
        g[r["rho_f"]].append(r["tg"] if r["tg"] is not None else math.inf)
    mx, my = [], []
    for rho in sorted(g):
        m = median(g[rho])
        if m != math.inf:
            mx.append(xr(rho))
            my.append(m)
    ax.plot(mx, my, color=col, lw=2.2, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(800, 200_000)
    rho_axis(ax)
    ax.set_xlabel("ρ", fontsize=14)
    ax.set_title(f"{lab}\n기울기 {slope}", fontsize=15.5, color=INK, loc="left")
    ax.tick_params(axis="x", labelsize=11.5, rotation=0)
    ax.set_xticks([xr(v) for v in (0, 0.02, 0.1, 1.0)])
    ax.set_xticklabels(["0", "2%", "10%", "100%"])
axs[0].set_ylabel("Grokking 시점 T_grok (스텝, log)", fontsize=14.5)
axs[0].set_yticks([1e3, 1e4, 1e5, CENS_Y])
axs[0].set_yticklabels(["1K", "10K", "100K", "못 함"])
title(
    fig,
    "ρ 가 시점을 크게 바꾸는 것은 학습 Router 였다 (탐색)",
    "점 = run, 선 = ρ 별 중앙값, × = 100K 안에 Grokking 못 함. "
    "기울기 = log T_grok 의 x = log10(ρ + 0.005) 계수 (reports/p12345/)",
    "flask-conical",
)
save(fig, "04_router_slopes.png")

# 05 관찰 상관을 개입으로 확인 -------------------------------------------------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 6.6), gridspec_kw={"width_ratios": [1, 1.15]})
fig.subplots_adjust(left=0.08, right=0.97, top=0.70, bottom=0.12, wspace=0.28)
ks = {"k1": 1, "k2": 2, "k8": 8}
pk = defaultdict(list)
for r in sel(phase="p3", arch="cross"):
    pk[ks[r["run_id"].split("_")[3]]].append(r["tg"])
for i, k in enumerate((1, 2, 8)):
    for j, t in enumerate(pk[k]):
        a1.plot(
            [i + (j - 2) * 0.06],
            [t if t else CENS_Y],
            "o" if t else "x",
            color=BLUE if t else MUTED,
            ms=8 if t else 7,
            mew=1.5,
        )
    m = median([t for t in pk[k] if t])
    a1.plot([i - 0.22, i + 0.22], [m, m], color=INK, lw=2)
    a1.text(i + 0.26, m, f"{m / 1000:.1f}K", va="center", fontsize=13, color=INK2)
a1.set_xticks([0, 1, 2])
a1.set_xticklabels(["k = 1\n한 체인에 몰기", "k = 2", "k = 8\n고르게"], fontsize=13)
a1.set_yscale("log")
a1.set_ylim(800, 200_000)
a1.set_yticks([1e3, 1e4, 1e5, CENS_Y])
a1.set_yticklabels(["1K", "10K", "100K", "못 함"])
a1.set_ylabel("T_grok (스텝, log)", fontsize=14)
a1.set_title(
    "H8 · P3b: 첫 1,000 스텝 Router 분배 강제\n예측 'k 클수록 늦다' → 순서 없음 (p 0.649)",
    fontsize=15,
    loc="left",
    color=INK,
)
pair = defaultdict(dict)
for r in sel(phase="p6"):
    lv = r["run_id"].split("_")[3]
    if lv in ("l03", "l05"):
        pair[r["init_seed"]][lv] = r["tg"]
seeds = sorted(pair, key=int)
for s in seeds:
    y3, y5 = pair[s].get("l03"), pair[s].get("l05")
    ys = [y3 if y3 else CENS_Y, y5 if y5 else CENS_Y]
    faster = (y3 or math.inf) < (y5 or math.inf)
    a2.plot(
        [0, 1], ys, color=BLUE if faster else ORANGE, lw=1.6, alpha=0.8, marker="o", ms=6, mec=SURF
    )
nf = sum(1 for s in seeds if (pair[s].get("l03") or math.inf) < (pair[s].get("l05") or math.inf))
a2.set_xticks([0, 1])
a2.set_xticklabels(["L03 중요 간선 24개", "L05 무작위 간선 24개"], fontsize=13)
a2.set_xlim(-0.35, 1.35)
a2.set_yscale("log")
a2.set_ylim(800, 200_000)
a2.set_yticks([1e3, 1e4, 1e5, CENS_Y])
a2.set_yticklabels(["1K", "10K", "100K", "못 함"])
a2.set_title(
    f"H5 · P6: 같은 Seed 짝 {len(seeds)}개 (파랑 = 중요 쪽이 빠름 {nf})\n"
    "시간 비 ×1.07 (95% CI ×0.72 ~ ×1.69)",
    fontsize=15,
    loc="left",
    color=INK,
)
title(
    fig,
    "관찰에서 강했던 구조 지표, 직접 바꾸자 효과가 사라졌다",
    "Router 분배 (관찰 ×2.38, 새 자료에서도 재현) 와 다 배운 모델의 중요 간선 "
    "(Seed 간 겹침이 무작위 수준) 을 개입 실험으로 검정",
    "zap",
)
save(fig, "05_interventions.png")

# 06 P7 외부 검증 -----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 5.8))
fig.subplots_adjust(left=0.09, right=0.97, top=0.79, bottom=0.14)
for rr, col, lab, b in [
    (
        [r for ph in ("p2", "p4") for r in sel(phase=ph, arch="cross")],
        GRAY,
        "add97 학습 Router (P2 ∪ P4)",
        "-2.00",
    ),
    (sel(phase="p7"), RED, "add113 학습 Router (P7, lockbox)", "-1.25"),
]:
    g = defaultdict(list)
    for r in rr:
        x = xr(r["rho_f"])
        if r["tg"] is None:
            ax.plot([x], [CENS_Y], "x", color=col, ms=6, mew=1.5, alpha=0.8)
        else:
            ax.plot([x], [r["tg"]], "o", color=col, ms=6, alpha=0.6, mec="none")
        g[r["rho_f"]].append(r["tg"] if r["tg"] is not None else math.inf)
    pts = [(xr(rho), median(v)) for rho, v in sorted(g.items()) if median(v) != math.inf]
    ax.plot(
        [p[0] for p in pts],
        [p[1] for p in pts],
        color=col if col != GRAY else MUTED,
        lw=2.4,
        label=f"{lab} · 기울기 {b}",
    )
ax.set_yscale("log")
ax.set_ylim(800, 200_000)
ax.set_yticks([1e3, 1e4, 1e5, CENS_Y])
ax.set_yticklabels(["1K", "10K", "100K", "못 함"])
ax.set_ylabel("T_grok (스텝, log)", fontsize=14.5)
rho_axis(ax)
ax.legend(loc="lower left", fontsize=13, frameon=False)
title(
    fig,
    "과제를 바꿔도 방향은 남았지만, 크기가 같다고는 말할 수 없다",
    "H7 (P7 25회): Δβ +0.765, 90% CI +0.123 ~ +1.475 가 동등성 범위 ±0.999 를 벗어남 "
    "→ 지지 안 됨 (정밀하지 않음)",
    "book-open",
)
save(fig, "06_p7_external.png")

# 확인용 출력 (보고서 수치와 대조) -------------------------------------------------------
print("gpu_h", round(gpu, 1))
print(
    "p3b medians",
    {k: median([t for t in v if t]) for k, v in pk.items()},
    {k: sum(1 for t in v if t) for k, v in pk.items()},
)
print(
    "p4 cross",
    {
        rho: f"{sum(1 for r in sel(phase='p4', arch='cross') if r['rho_f'] == rho and r['tg'])}/20"
        for rho in sorted({r["rho_f"] for r in sel(phase="p4")})
    },
)
print(
    "p3 grok",
    {a: sum(1 for r in sel(phase="p3", arch=a) if r["tg"]) for a in ("crossrand", "crosshash")},
)
print("p7 grok", sum(1 for r in sel(phase="p7") if r["tg"]))
