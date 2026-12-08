"""EXP-11 그림 (기획서 v0.6 §28.8) — 측정 CSV 만 읽고 그린다 (GPU · 모델 불필요).

    python scripts/exp11_figures.py --dir results/exp11/pythia160m-deduped

- ``fig_r1_params.png``: 그림 R1. 행 = 텐서(입력 임베딩 → 층 0~11 의 LN · QKV · 출력 투영 · LN ·
  MLP 두 개 → 최종 LN → 출력층), 열 = 비교 구간. (a) 구간 끝 가중치 RMS (b) RMS 증감 (0 중심)
  (c) 이동량 RMS(W_t − W_{t−1}). 가중치만 그린다 (편향은 ``params.csv`` 에 있다).
- ``fig_r2_function.png``: 그림 R2. 가로축 학습 토큰 (로그, step 0 은 맨 왼쪽 따로). (1) head 별
  반복 패턴 탐지 점수 (2) 로짓 차이 중앙값 · 사분위 (3) 반복 구간 손실 (4) top-1 정확도.
  변화 구간(512~1000)은 두 체크포인트 사이 음영 띠로 둔다.
  학습률 스케줄은 로그가 없어 그리지 않는다.
- ``fig_r3_ablation.png`` (``ablation.csv`` 가 있으면): 체크포인트별 고른 head 개입 효과와
  무작위 · 층 맞춤 대조 분포 (§28.5).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis import ablation  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm, SymLogNorm  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

plt.rcParams.update(
    {
        "font.family": ["Malgun Gothic", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "mathtext.fontset": "dejavusans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    }
)
INK, MUTED, ACCENT, BAND = "#212529", "#868e96", "#e8590c", "#fff3bf"
LAYER_MODS = (
    ("input_layernorm", "LN1"),
    ("attention.query_key_value", "QKV"),
    ("attention.dense", "Attn-out"),
    ("post_attention_layernorm", "LN2"),
    ("mlp.dense_h_to_4h", "MLP-in"),
    ("mlp.dense_4h_to_h", "MLP-out"),
)


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def tensor_rows() -> list[tuple[str, str, str]]:
    rows = [("emb", "embed_in", "임베딩")]
    for li in range(12):
        rows += [(str(li), m, f"{li}·{lab}") for m, lab in LAYER_MODS]
    rows += [("final", "final_layer_norm", "최종 LN"), ("out", "embed_out", "출력층")]
    return rows


def fig_r1(d: Path) -> Path:
    p = [r for r in read(d / "params.csv") if r["kind"] == "weight" and r["head"] == ""]
    by = {(r["layer"], r["module"], int(r["step"])): r for r in p}
    steps = sorted({int(r["step"]) for r in p})
    iv = list(zip(steps[:-1], steps[1:], strict=True))
    rows = tensor_rows()

    def grid(col):
        g = np.full((len(rows), len(iv)), np.nan)
        for i, (li, m, _) in enumerate(rows):
            for j, (_, s) in enumerate(iv):
                v = by.get((li, m, s), {}).get(col, "")
                if v not in ("", None):
                    g[i, j] = float(v)
        return g

    rms, delta, move = grid("rms"), grid("rms_delta"), grid("move")
    fig, axs = plt.subplots(1, 3, figsize=(12, 13), sharey=True)
    lim = np.nanmax(np.abs(delta))
    # LayerNorm(≈1) 과 선형층(≈0.02) 의 크기 차이가 커서 로그 · 대칭 로그 색 척도를 쓴다
    panels = (
        (axs[0], rms, "viridis", LogNorm(), "(a) 구간 끝 가중치 RMS (로그 색)"),
        (
            axs[1],
            delta,
            "RdBu_r",
            SymLogNorm(linthresh=1e-4, vmin=-lim, vmax=lim),
            "(b) RMS 증감 (대칭 로그, 파랑 = 감소)",
        ),
        (axs[2], move, "magma", LogNorm(), "(c) 이동량 RMS(W_t − W_t−1) (로그 색)"),
    )
    for ax, g, cmap, norm, t in panels:
        im = ax.imshow(g, aspect="auto", cmap=cmap, interpolation="nearest", norm=norm)
        ax.set_title(t, fontsize=10, loc="left")
        ax.set_xticks(range(len(iv)))
        ax.set_xticklabels(
            [f"{a}→{b}\n{(b - a) * 2.097152 / 1000:.2g}B" for a, b in iv], fontsize=6, rotation=45
        )
        for k in range(13):  # 층 경계 (행 0 은 임베딩, 층마다 6행)
            ax.axhline(0.5 + 6 * k, lw=0.3, c="w")
        fig.colorbar(
            im, ax=ax, fraction=0.04, pad=0.02, format=FuncFormatter(lambda v, _: f"{v:g}")
        )
    axs[0].set_yticks(range(len(rows)))
    axs[0].set_yticklabels([r[2] for r in rows], fontsize=6)
    fig.suptitle(
        "그림 R1. Pythia-160M-deduped 파라미터 나이테 (열 = 비교 구간, 아래는 구간 학습 토큰)",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    fig.text(
        0.01,
        0.005,
        "가중치 텐서만. 구간 폭이 고르지 않다 (128 ~ 12,000 스텝).",
        fontsize=8,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.01, 1, 0.98))
    out = d / "fig_r1_params.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def xpos(step: int) -> float:
    return math.log10(step * 2_097_152) if step else 8.0  # step 0 은 1e8 자리에 따로


def fig_r2(d: Path, chosen: list[tuple[int, int]]) -> Path:
    h = read(d / "heads.csv")
    b = read(d / "behavior.csv")
    steps = sorted({int(r["step"]) for r in h})
    xs = [xpos(s) for s in steps]
    series = defaultdict(dict)
    for r in h:
        series[(int(r["layer"]), int(r["head"]))][int(r["step"])] = float(r["score_repeat"])
    fig, axs = plt.subplots(4, 1, figsize=(8, 10), sharex=True)
    for ax in axs:
        ax.axvspan(xpos(512), xpos(1000), color=BAND, zorder=0)
    ax = axs[0]
    for key, v in series.items():
        if key not in chosen:
            ax.plot(xs, [v[s] for s in steps], c=MUTED, lw=0.4, alpha=0.5)
    label_y = {}  # 끝 라벨이 겹치지 않게 위에서부터 0.06 씩 띄운다
    for key in sorted(chosen, key=lambda k: -series[k][steps[-1]]):
        y = series[key][steps[-1]]
        label_y[key] = min(y, min(label_y.values(), default=9) - 0.06)
    for key in chosen:
        v = series[key]
        ax.plot(xs, [v[s] for s in steps], c=ACCENT, lw=1.6, marker="o", ms=3)
        ax.annotate(
            f"{key[0]}층 h{key[1]}",
            (xs[-1], label_y[key]),
            fontsize=7,
            color=ACCENT,
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
        )
    ax.set_ylabel("탐지 점수 (A)")
    ax.set_title(
        "(1) head 별 반복 패턴 탐지 점수 — 주황: 512→1000 증가 상위 4개", loc="left", fontsize=9
    )
    for name, c in (("A", INK), ("control", MUTED)):
        rr = sorted((r for r in b if r["set"] == name), key=lambda r: int(r["step"]))
        x = [xpos(int(r["step"])) for r in rr]
        lab = "반복 입력 A" if name == "A" else "반복 없는 대조"
        med = [float(r["logit_diff_median"]) for r in rr]
        axs[1].plot(x, med, c=c, marker="o", ms=3, label=lab)
        axs[1].fill_between(
            x,
            [float(r["logit_diff_q25"]) for r in rr],
            [float(r["logit_diff_q75"]) for r in rr],
            color=c,
            alpha=0.15,
            lw=0,
        )
        axs[2].plot(x, [float(r["loss"]) for r in rr], c=c, marker="o", ms=3, label=lab)
        axs[3].plot(x, [float(r["acc"]) for r in rr], c=c, marker="o", ms=3, label=lab)
    axs[1].axhline(0, c=MUTED, lw=0.5)
    axs[1].set_ylabel("로짓 차이")
    axs[1].set_title("(2) 로짓 차이 중앙값과 사분위 (정답 − 최고 오답)", loc="left", fontsize=9)
    axs[2].set_ylabel("손실")
    axs[2].set_title(
        "(3) 반복 구간 교차 엔트로피 (검증 손실은 데이터 준비 전이라 없음)", loc="left", fontsize=9
    )
    axs[3].set_ylabel("top-1 정확도")
    axs[3].set_title("(4) 두 번째 복사본 top-1 정확도", loc="left", fontsize=9)
    axs[1].legend(fontsize=7, frameon=False)
    axs[3].set_xticks(xs)
    axs[3].set_xticklabels(
        [f"{s}\n0" if s == 0 else f"{s}\n{s * 2.097152 / 1000:.2g}B" for s in steps], fontsize=7
    )
    axs[3].set_xlabel("체크포인트 step / 학습 토큰 (로그 축, step 0 은 왼쪽 끝에 따로)")
    fig.suptitle(
        "그림 R2. 기능 · 행동 나이테 (음영 = 변화가 관찰된 512~1000 구간)",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    out = d / "fig_r2_function.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_r3(d: Path) -> Path | None:
    if not (d / "ablation.csv").exists():
        return None
    rows = read(d / "ablation.csv")
    summ = json.loads((d / "ablation_summary.json").read_text(encoding="utf-8"))
    steps = sorted({int(r["step"]) for r in rows})
    base = {int(r["step"]): float(r["logit_diff_mean"]) for r in rows if r["kind"] == "baseline"}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, s in enumerate(steps):
        for kind, off, c in (("random", -0.18, MUTED), ("layer_matched", 0.18, "#4dabf7")):
            e = [
                base[s] - float(r["logit_diff_mean"])
                for r in rows
                if int(r["step"]) == s and r["kind"] == kind
            ]
            jit = np.random.default_rng(i).uniform(-0.07, 0.07, len(e))
            ax.scatter(
                i + off + jit,
                e,
                s=5,
                c=c,
                alpha=0.5,
                lw=0,
                label=None
                if i
                else ("무작위 4 head (200회)" if kind == "random" else "층 맞춤 무작위 (200회)"),
            )
        st = summ["steps"][str(s)]
        ax.scatter(
            [i],
            [st["effect_chosen"]],
            marker="D",
            s=40,
            c=ACCENT,
            zorder=3,
            label=None if i else "고른 4 head (평균 대체)",
        )
        ax.scatter(
            [i],
            [st["effect_zero"]],
            marker="x",
            s=30,
            c=INK,
            zorder=3,
            label=None if i else "고른 4 head (0 대체, 민감도)",
        )
    ax.axhline(0, c=MUTED, lw=0.5)
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels([f"step {s}" for s in steps])
    ax.set_ylabel("로짓 차이 감소량 (검증 집합 B)")
    heads = ", ".join(f"{a}층 h{b}" for a, b in summ["chosen"])
    ax.set_title(
        f"그림 R3. head mean ablation — 고른 head: {heads} (A 에서 선택, B 로 측정)",
        loc="left",
        fontsize=10,
    )
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    out = d / "fig_r3_ablation.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    args = ap.parse_args(argv)
    chosen = ablation.select_heads(read(args.dir / "heads.csv"), 512, 1000, 4)  # 개입과 같은 규칙
    for p in (fig_r1(args.dir), fig_r2(args.dir, chosen), fig_r3(args.dir)):
        if p:
            print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
