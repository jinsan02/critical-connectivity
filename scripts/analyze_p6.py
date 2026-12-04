"""prereg-v2.1 확증 분석 보고서 — H5 (P6 중요 경로, `src/analysis/p6.py`).

    python scripts/analyze_p6.py --out reports/p6/confirm.md

**결과 가림:** 태그 ``prereg-v2.1`` 이 없으면 P6 (``p6_exp05_``) run 을 읽지 않고 멈춘다.
합성 자료로 시험할 때는 ``--root`` 로 다른 폴더를 준다. H8 의 단측 p 는 동결 코드
(``scripts/analyze_v2.py`` · ``v2.h8``) 로 다시 계산해 Holm 가족 {H8, H5} 에 넣는다.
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

from scripts.analyze_v2 import load as load_v2  # noqa: E402
from scripts.analyze_v2 import tagged  # noqa: E402
from src.analysis import lottery, p6, v2  # noqa: E402
from src.analysis.lottery import Manipulation  # noqa: E402

PREFIX = "p6_exp05_"
RUN_RE = re.compile(r"^p6_exp05_crossrand_(l0[1-6])_i(\d+)m(\d+)o0$")


def load(root: Path) -> tuple[list[p6.RunP6], list[Manipulation]]:
    runs, manip = [], []
    for d in sorted((root / "experiments" / "runs").iterdir()):
        m = RUN_RE.match(d.name)
        if not m or not (d / "summary.json").exists():
            continue
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        g = s["t_grok"] is not None
        runs.append(
            p6.RunP6(d.name, m[1], int(m[3]), float(s["t_grok"] if g else s["steps_done"]), int(g))
        )
        mf = d / "masks.json"
        if m[1] == "l01" and mf.exists():
            manip.append(Manipulation(**json.loads(mf.read_text(encoding="utf-8"))["manipulation"]))
    return runs, manip


def _line(name: str, r: v2.CoefResult, verdict: str) -> str:
    lo, hi = (math.exp(v) for v in r.ci)
    return (
        f"| {name} | {r.coef:+.3f} | ×{math.exp(r.coef):.2f} (×{lo:.2f} ~ ×{hi:.2f}) "
        f"| {r.p_neg:.3f} | {r.events}/{r.n} | {r.undefined:.1%} | {verdict} |"
    )


def report(runs: list[p6.RunP6], manip: list[Manipulation], p_h8: float, seed: int = 0) -> str:
    ok = lottery.h5_manipulation_ok(manip)
    res = p6.h5(runs, p_h8, ok, seed)
    out = ["# prereg-v2.1 확증 분석 (H5 중요 경로, P6)", ""]
    out += [
        "| 비교 | 계수 (log T) | 시간 비 (95% CI) | 단측 p (빠름) | 사건/run | 정의 안 됨 | 판정 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        _line("**H5** L03 중요 대 L05 무작위", res.coef, res.verdict),
    ]
    for a, b, name in (
        ("l03", "l04", "L03 같은 초기값 대 L04 새 초기화 (탐색)"),
        ("l06", "l05", "L06 반대 마스크 대 L05 무작위 (탐색)"),
        ("l02", "l03", "L02 가지치기 대 L03 (탐색)"),
    ):
        if any(r.cond == a for r in runs) and any(r.cond == b for r in runs):
            out.append(_line(name, p6.contrast(runs, a, b, seed), "—"))
    out += [
        "",
        f"- Holm {{H8, H5}} (α 0.05): H8 단측 p {p_h8:.3f} → "
        f"{'유의' if res.holm['H8'] else '유의 아님'}, "
        f"H5 단측 p {res.coef.p_neg:.3f} → {'유의' if res.holm['H5'] else '유의 아님'}",
        f"- 조작 확인 (4.1절): {sum(m.ok for m in manip)}/{len(manip)} 기반 run 통과 "
        f"(6개 이상 필요) → {'통과' if ok else '실패'}",
        "",
        "| 조건 | Grokking | Wilson 95% CI |",
        "| --- | --- | --- |",
    ]
    for c, (k, n, (lo, hi)) in p6.grok_rates(runs).items():
        out.append(f"| {c.upper()} | {k}/{n} | {lo:.2f} ~ {hi:.2f} |")
    return "\n".join(out) + "\n"


def h8_p(root: Path, seed: int = 0) -> float:
    r8, _, _ = v2.h8(load_v2(root, "p3_exp04_cross_k"), seed)
    return r8.p_pos


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--p-h8", type=float, help="H8 단측 p (주지 않으면 P3b run 으로 다시 계산)")
    args = ap.parse_args(argv)
    if args.root.resolve() == ROOT.resolve() and not tagged(ROOT, "prereg-v2.1"):
        print("태그 prereg-v2.1 이 없어 P6 run 을 읽지 않는다", file=sys.stderr)
        return 2
    runs, manip = load(args.root)
    p_h8 = args.p_h8 if args.p_h8 is not None else h8_p(args.root)
    text = report(runs, manip, p_h8)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
