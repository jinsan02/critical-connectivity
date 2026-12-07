"""P6 탐색 분석 (판정에 쓰지 않는다) → explore.md.

    python reports/p6/explore.py   (CPU, 몇 초)

확증 판정은 ``reports/p6/confirm.md`` (H5, 동결 코드). 여기서는 그 결과를 읽는 데 도움이 되는
서술 통계만 모은다. 표본이 작아 (기반 run 10개) 상관 · 겹침은 모두 '후보' 로만 읽는다.

1. 간선 중요도 분포: 기반 run (L01) 마다 Δ$L_e$ 392개의 모양
2. Seed 간 일관성: 상위 24개 마스크의 겹침, Δ 순위 상관
3. 층 분포: 상위 · 하위 간선이 어느 층 사이에 있나
4. 조작 강도와 효과: s 마다 함께 막기 강도와 ln T(L03) − ln T(L05)
5. 재현성: L05 s 0 ~ 2 대 P3 고정 무작위 Router ρ 6% (같은 마스크 · 초기값)
6. L01 시점과 2단계 시점
7. L02 가지치기
"""

import itertools
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.connectivity.masks import candidate_edges  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = ROOT / "experiments" / "runs"
RUN_RE = re.compile(r"^p6_exp05_crossrand_(l0[1-6])_i(\d+)m(\d+)o0$")
SEEDS = range(10)
N = 24
CAND = [tuple(e) for e in candidate_edges()]


def load_runs() -> dict[tuple[str, int], dict]:
    out = {}
    for d in sorted(RUNS.iterdir()):
        m = RUN_RE.match(d.name)
        if m and (d / "summary.json").exists():
            s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
            out[(m[1], int(m[3]))] = s
    return out


def load_masks() -> dict[int, dict]:
    out = {}
    for s in SEEDS:
        f = RUNS / f"p6_exp05_crossrand_l01_i{s}m{s}o0" / "masks.json"
        out[s] = json.loads(f.read_text(encoding="utf-8"))
    return out


def edges(lst) -> set:
    return {tuple(e) for e in lst}


def fmt(x, nd=3):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def main() -> None:
    runs, masks = load_runs(), load_masks()
    md = ["# P6 탐색 분석 (판정에 쓰지 않는다)", ""]
    md.append(
        "확증 판정은 [`confirm.md`](confirm.md). 아래는 모두 서술 · 탐색이다. 기반 run 10개라 "
        "상관 · 겹침은 '후보' 로만 읽는다. 재현: `python reports/p6/explore.py`."
    )

    # 1. 중요도 분포
    md += ["", "## 1. 간선 중요도 분포 (L01 마지막 체크포인트, Calibration)", ""]
    md += [
        "| s | 기준 손실 | Δ 최대 | Δ ≤ 0 간선 | 양의 Δ 합 중 상위 24개 몫 | "
        "함께 막기 / 기준 손실 | 함께 막기 / 상위 24개 Δ 합 | 조작 확인 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    dvec, rel, synergy = {}, {}, {}
    for s, m in masks.items():
        d = {(int(a), int(b), int(c)): float(v) for a, b, c, v in m["deltas"]}
        dvec[s] = np.array([d[e] for e in CAND])
        pos = np.clip(dvec[s], 0, None)
        top = edges(m["top"])
        top_sum = sum(d[e] for e in top)
        man = m["manipulation"]
        rel[s] = man["top_joint"] / m["base_loss"]
        synergy[s] = man["top_joint"] / top_sum if top_sum > 0 else math.nan
        md.append(
            f"| {s} | {m['base_loss']:.4f} | {dvec[s].max():.5f} | {int((dvec[s] <= 0).sum())}/392 "
            f"| {sum(max(d[e], 0) for e in top) / pos.sum():.0%} | {rel[s]:.1%} "
            f"| ×{synergy[s]:.1f} | {'통과' if man['ok'] else '미달'} |"
        )
    md += [
        "",
        "- '함께 막기 / 상위 24개 Δ 합' 이 1 에 가까우면 간선 효과가 거의 더하기로 합쳐진다. "
        "1 보다 크면 함께 막을 때 더 커지고 (간선끼리 서로 대신함), 작으면 효과가 겹친다.",
    ]

    # 2. Seed 간 일관성
    tops = {s: edges(m["top"]) for s, m in masks.items()}
    jac = [len(tops[a] & tops[b]) for a, b in itertools.combinations(SEEDS, 2)]
    exp_overlap = N * N / len(CAND)
    freq = Counter(e for s in SEEDS for e in tops[s])
    rho = [spearmanr(dvec[a], dvec[b])[0] for a, b in itertools.combinations(SEEDS, 2)]
    md += ["", "## 2. Seed 간 일관성", ""]
    md += [
        "| 지표 | 값 | 무작위 기대 |",
        "| --- | --- | --- |",
        f"| 상위 24개 쌍별 겹침 (45쌍) | 평균 {np.mean(jac):.2f}개, 범위 {min(jac)} ~ {max(jac)} "
        f"| {exp_overlap:.2f}개 |",
        f"| 10개 중 3개 이상 Seed 의 상위에 든 간선 | {sum(v >= 3 for v in freq.values())}개 "
        f"(가장 많이 든 간선 {freq.most_common(1)[0][1]}회) | — |",
        f"| 상위에 한 번이라도 든 간선 | {len(freq)}개 / 392 "
        f"| 약 {392 * (1 - (1 - N / 392) ** 10):.0f}개 |",
        f"| Δ 벡터 순위 상관 (Spearman, 45쌍) | 평균 {np.mean(rho):+.3f}, "
        f"범위 {min(rho):+.3f} ~ {max(rho):+.3f} | 0 |",
    ]
    # 각 기반 run 의 상위 마스크와 L05 무작위 마스크의 겹침
    rand = {s: edges(m["random"]) for s, m in masks.items()}
    ov = [len(tops[s] & rand[s]) for s in SEEDS]
    md += [
        "",
        f"- 같은 s 의 상위 마스크(L03)와 무작위 마스크(L05)의 겹침: "
        f"{', '.join(str(x) for x in ov)} (평균 {np.mean(ov):.1f}개, 기대 {exp_overlap:.2f}개).",
    ]

    # 3. 층 분포
    layer_top = Counter(e[0] for s in SEEDS for e in tops[s])
    layer_bot = Counter(e[0] for s in SEEDS for e in edges(masks[s]["bottom"]))
    layer_mean = {
        layer: np.mean(
            [dvec[s][[k for k, e in enumerate(CAND) if e[0] == layer]].mean() for s in SEEDS]
        )
        for layer in range(7)
    }
    md += ["", "## 3. 층 분포 (간선 (l, i, j) 의 l = 블록 층 사이 위치, 층마다 후보 56개)", ""]
    md += [
        "| l | 상위 24개에 든 수 (10 Seed 합, 기대 34.3) | 하위 24개에 든 수 | 층 평균 Δ |",
        "| --- | --- | --- | --- |",
    ]
    for layer in range(7):
        md.append(
            f"| {layer} | {layer_top[layer]} | {layer_bot[layer]} | {layer_mean[layer]:+.6f} |"
        )

    # 4. 조작 강도와 효과
    md += ["", "## 4. 조작 강도와 s 별 효과", ""]
    md += [
        "| s | 함께 막기 / 기준 손실 | T(L01) | T(L03) | T(L05) | ln T(L03) − ln T(L05) "
        "| T(L04) | T(L06) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    diff = {}

    def t(c, s):
        r = runs.get((c, s))
        return r["t_grok"] if r else None

    for s in SEEDS:
        diff[s] = math.log(t("l03", s)) - math.log(t("l05", s))
        md.append(
            f"| {s} | {rel[s]:.1%} | {t('l01', s)} | {t('l03', s)} | {t('l05', s)} "
            f"| {diff[s]:+.2f} | {t('l04', s) or '—'} | {t('l06', s) or '—'} |"
        )
    r_rel = spearmanr([rel[s] for s in SEEDS], [diff[s] for s in SEEDS])[0]
    r_ov = spearmanr(ov, [diff[s] for s in SEEDS])[0]
    neg = sum(diff[s] < 0 for s in SEEDS)
    md += [
        "",
        f"- L03 이 L05 보다 빠른 s: {neg}/10. 차이의 중앙값 {np.median(list(diff.values())):+.2f} "
        f"(시간 비 ×{math.exp(np.median(list(diff.values()))):.2f}).",
        f"- 함께 막기 강도와 차이의 순위 상관 {r_rel:+.2f}, 상위 · 무작위 겹침과 차이의 순위 상관 "
        f"{r_ov:+.2f} (n = 10).",
    ]

    # 5. 재현성
    md += ["", "## 5. 재현성: L05 대 P3 고정 무작위 Router ρ 6%", ""]
    md += [
        "| s | L05 $T_{grok}$ · 스텝 | P3 `crossrand_r0.06` $T_{grok}$ · 스텝 | 같음 |",
        "| --- | --- | --- | --- |",
    ]
    for s in range(3):
        f = RUNS / f"p3_exp04_crossrand_r0.06_i{s}m{s}o0" / "summary.json"
        p3 = json.loads(f.read_text(encoding="utf-8"))
        a = runs[("l05", s)]
        same = a["t_grok"] == p3["t_grok"] and a["steps_done"] == p3["steps_done"]
        md.append(
            f"| {s} | {a['t_grok']} · {a['steps_done']} | {p3['t_grok']} · {p3['steps_done']} "
            f"| {'예' if same else '아니오'} |"
        )
    md += [
        "",
        "- L05 는 간선 목록을 설정에 직접 주고 (`model.edges`), P3 는 밀도와 `mask_seed` 로 "
        "만든다. 간선 24개가 같으면 학습이 비트 단위로 같아야 한다 (T-015, Cross-Model 은 결정적).",
    ]

    # 6. L01 시점과 2단계
    t01 = [t("l01", s) for s in SEEDS]
    md += ["", "## 6. 기반 run 시점과 2단계 시점 (순위 상관, n = 10)", ""]
    md += [
        f"- T(L01) 대 T(L03): {spearmanr(t01, [t('l03', s) for s in SEEDS])[0]:+.2f}",
        f"- T(L01) 대 T(L05): {spearmanr(t01, [t('l05', s) for s in SEEDS])[0]:+.2f}",
        f"- T(L03) 대 T(L05) (같은 초기값 짝): "
        f"{spearmanr([t('l03', s) for s in SEEDS], [t('l05', s) for s in SEEDS])[0]:+.2f}",
    ]

    # 7. L02
    md += ["", "## 7. L02 가지치기 (상위 24개만 남기고 L01 마지막 가중치에서 시작)", ""]
    md += [
        "| s | $T_{grok}$ | 스텝 | 끝 eval 정확도 | 끝 train 정확도 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for s in range(5):
        r = runs[("l02", s)]
        md.append(
            f"| {s} | {r['t_grok']} | {r['steps_done']} | {fmt(r['eval_acc'])} "
            f"| {fmt(r['train_acc'])} |"
        )
    md += [
        "",
        "- $T_{grok}$ 100 은 첫 평가 시점 (학습 100 스텝 뒤) 이다. 막힌 368개 간선을 버리고 "
        "100 스텝만에 Validation 정확도가 Grokking 기준 (0.95) 을 넘었다는 뜻이다. "
        "학습 시점 비교가 아니다.",
    ]

    (HERE / "explore.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
