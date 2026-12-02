"""prereg-v2 확증 분석 보고서 — H8 (P3b) · H9 · H1b · H2b (P5) (`src/analysis/v2.py`).

    python scripts/analyze_v2.py --out reports/v2/confirm.md

**결과 가림:** 태그 ``prereg-v2`` 가 없으면 P3b (``p3_exp04_cross_k*``) · P5
(``p5_exp03_*``) run 을 읽지 않고 멈춘다.
합성 자료로 시험할 때는 ``--root`` 로 다른 폴더를 준다. H5 (P6) 는 P6 전에 ``prereg-v2.1`` 로,
H7 (P7) 은 lockbox 를 열기 전에 따로 동결한다 (prereg-v2 7절). H8 · H5 의 Holm 보정은 H5 가
나온 뒤 그 보고서에서 한다. 여기서는 H8 의 단측 p 를 그대로 적는다.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis import neff, prediction, v2  # noqa: E402

BLIND_PREFIXES = ("p3_exp04_cross_k", "p5_exp03_")


def tagged(root: Path, tag: str = "prereg-v2") -> bool:
    out = subprocess.run(["git", "-C", str(root), "tag", "-l", tag], capture_output=True, text=True)
    return out.returncode == 0 and out.stdout.strip() == tag


def load(root: Path, prefix: str) -> list[v2.RunV2]:
    out = []
    for d in sorted((root / "experiments" / "runs").iterdir()):
        if not d.name.startswith(prefix) or not (d / "summary.json").exists():
            continue
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))["model"]
        g = s["t_grok"] is not None
        cf = d / "ceff.json"
        ceff = json.loads(cf.read_text(encoding="utf-8")).get("c_eff") if cf.exists() else None
        total, _ = prediction.param_counts(cfg, int(s.get("p", 97)))
        out.append(
            v2.RunV2(
                d.name,
                s["arch"],
                float(s["t_grok"] if g else s["steps_done"]),
                int(g),
                int(s["mask_seed"]),
                int(s["init_seed"]),
                cfg.get("force_k"),
                cfg.get("adapter_rank"),
                neff.n_eff_run(d) if cfg.get("router") else None,
                math.log(total),
                ceff,
            )
        )
    return out


def _coef_line(name: str, r: v2.CoefResult, verdict: str) -> str:
    return (
        f"| {name} | {r.coef:+.3f} (시간 비 ×{math.exp(r.coef):.2f}) | "
        f"{r.ci[0]:+.3f} ~ {r.ci[1]:+.3f} | {r.p_pos:.3f} / {r.p_neg:.3f} | "
        f"{r.events}/{r.n} | {r.undefined:.1%} | {verdict} |"
    )


def report(p3b: list[v2.RunV2], p5: list[v2.RunV2], seed: int = 0) -> str:
    out = ["# prereg-v2 확증 분석 (H8 · H9 · H2b, 탐색 H1b)", ""]
    out += [
        "| 가설 | 계수 (log T) | 95% CI | 단측 p (>0 / <0) | 사건/run | 정의 안 됨 | 판정 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    notes = []
    if p3b:
        r8, ok, med = v2.h8(p3b, seed)
        if not ok:
            verdict = "판정 불가 (조작 실패)"
        else:
            verdict = "지지" if r8.ci[0] > 0 else "지지 안 됨"
        out.append(_coef_line("H8 log2 k (P3b)", r8, verdict + " · Holm 은 H5 뒤"))
        notes.append(
            "조작 확인 (k → 실제 $n_{eff}$ 중앙값): "
            + ", ".join(f"k={k}: {v:.2f}" for k, v in med.items())
        )
    if p5:
        r9 = v2.h9(p5, "cross", seed)
        out.append(
            _coef_line("H9 log2 rank (P5 Cross)", r9, "지지" if r9.ci[1] < 0 else "지지 안 됨")
        )
        if any(r.arch == "pmix" for r in p5):
            r1 = v2.h9(p5, "pmix", seed)
            out.append(_coef_line("H1b log2 rank (P5 B-5, 탐색)", r1, "—"))
        r2 = v2.h2b(p5, seed)
        if r2 is not None:
            notes.append(
                f"H2b: C-index 기준 {r2.c_index['base']:.3f} → +$C_{{eff}}$ "
                f"{r2.c_index['base+C_eff']:.3f}, Δ {r2.delta:+.3f} "
                f"(95% CI {r2.ci[0]:+.3f} ~ {r2.ci[1]:+.3f}, 단측 p {r2.p_value:.3f}) → "
                + ("지지" if r2.ci[0] > 0 else "지지 안 됨")
            )
    out += [""] + [f"- {n}" for n in notes]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    if args.root.resolve() == ROOT.resolve() and not tagged(ROOT):
        print("태그 prereg-v2 가 없어 P3b · P5 run 을 읽지 않는다", file=sys.stderr)
        return 2
    text = report(load(args.root, "p3_exp04_cross_k"), load(args.root, "p5_exp03_"))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
