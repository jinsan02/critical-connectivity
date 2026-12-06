"""prereg-v2.2 확증 분석 보고서 — H7 (P7 외부 검증, `src/analysis/p7.py`).

    python scripts/analyze_p7.py --out reports/p7/confirm.md
    python scripts/analyze_p7.py --margin          # 기준 기울기 · δ 만 (P7 을 읽지 않음)

**결과 가림:** 태그 ``prereg-v2.2`` 가 없으면 P7 (``p7_exp06_``) run 을 읽지 않고 멈춘다.
기준 자료 (add97 학습 Router Cross-Model, P2 ∪ P4) 는 이미 열린 자료다. 보고서는 그 자료로
δ 를 다시 계산해 동결 값 ``p7.MARGIN`` 과 같은지 확인한다. 합성 자료는 ``--root`` 로 준다.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyze_v2 import tagged  # noqa: E402
from src.analysis import p7  # noqa: E402

REF_RE = re.compile(r"^p[24]_exp02_cross_r[0-9.]+_i\d+m\d+o0$")
NEW_RE = re.compile(r"^p7_exp06_cross_r[0-9.]+_i\d+m\d+o0$")


def load(root: Path, pattern: re.Pattern, task: str, cluster_key: str) -> list[p7.RunP7]:
    out = []
    for d in sorted((root / "experiments" / "runs").iterdir()):
        if not pattern.match(d.name) or not (d / "summary.json").exists():
            continue
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        if s["task"] != task or s.get("router") != "learned":
            raise ValueError(f"{d.name}: 과제 {s['task']} · Router {s.get('router')} 가 다르다")
        g = s["t_grok"] is not None
        out.append(
            p7.RunP7(
                d.name,
                task,
                float(s["rho"]),
                int(s[cluster_key]),
                float(s["t_grok"] if g else s["steps_done"]),
                int(g),
            )
        )
    return out


def load_ref(root: Path) -> list[p7.RunP7]:
    return load(root, REF_RE, p7.REF, "mask_seed")


def load_new(root: Path) -> list[p7.RunP7]:
    return load(root, NEW_RE, p7.NEW, "init_seed")


def check_margin(ref: list[p7.RunP7], frozen: float | None) -> float:
    m = p7.margin_from(ref)
    if frozen is not None and abs(m - frozen) > 5e-4:
        raise SystemExit(f"δ 를 다시 계산하니 {m:.4f}, 동결 값 {frozen:.4f} 와 다르다")
    return m


def report(res: p7.H7Result, rates: dict) -> str:
    lo, hi = res.ci90
    slo, shi = res.shift_ci95
    out = [
        "# prereg-v2.2 확증 분석 (H7 ρ 기울기 동등성, P7)",
        "",
        "| 항목 | 값 |",
        "| --- | --- |",
        f"| add97 기울기 β(97) | {res.beta_ref:+.3f} |",
        f"| add113 기울기 β(113) | {res.beta_new:+.3f} |",
        f"| **Δβ = β(113) − β(97)** | **{res.delta:+.3f}** (90% CI {lo:+.3f} ~ {hi:+.3f}) |",
        f"| 허용 폭 δ | ±{res.margin:.3f} |",
        f"| 절편 이동 (같은 ρ 시간 비) | ×{math.exp(res.shift):.2f} "
        f"(95% CI ×{math.exp(slo):.2f} ~ ×{math.exp(shi):.2f}) |",
        f"| P7 Grokking | {res.events_new}/{res.n_new} |",
        f"| Bootstrap 정의 안 됨 | {res.undefined:.1%} |",
        f"| **H7 판정** | **{res.verdict}** |",
        "",
        "| 과제 | ρ | Grokking | Wilson 95% CI |",
        "| --- | --- | --- | --- |",
    ]
    for (task, rho), (k, n, (a, b)) in rates.items():
        out.append(f"| {task} | {rho:g} | {k}/{n} | {a:.2f} ~ {b:.2f} |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--margin", action="store_true", help="기준 기울기 · δ 만 계산한다")
    args = ap.parse_args(argv)
    ref = load_ref(args.root)
    if args.margin:
        b = p7.slope(ref)
        print(
            f"add97 기준 {len(ref)}회: β(97) = {b:+.4f}, δ = {p7.REL_MARGIN} × |β| = "
            f"{p7.margin_from(ref):.4f}"
        )
        return 0
    if args.root.resolve() == ROOT.resolve() and not tagged(ROOT, "prereg-v2.2"):
        print("태그 prereg-v2.2 가 없어 P7 run 을 읽지 않는다", file=sys.stderr)
        return 2
    margin = check_margin(ref, p7.MARGIN if args.root.resolve() == ROOT.resolve() else None)
    runs = ref + load_new(args.root)
    text = report(p7.h7(runs, margin), p7.grok_rates(runs))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
