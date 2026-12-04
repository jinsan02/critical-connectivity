"""P6 1단계 뒤: 기반 run (L01) 의 간선 중요도로 마스크를 만들고 2단계 대기열을 쓴다.

    python scripts/make_masks.py                  # 확인 → masks.json → configs/queue/p6b.yaml
    python scripts/make_masks.py --check-only     # 결정성 · Grokking 확인만

`docs/preregistration-v2.1.md` 3 · 4 · 6절. 순서:

1. **결정성 확인 (3.2절):** L01 s = 0 ~ 2 의 $T_{grok}$ · 스텝 수가 P3
   ``p3_exp04_crossrand_r1_i<s>m<s>o0`` 와 같아야 한다. 다르면 멈춘다 (2단계 시작 안 함).
2. **Grokking 확인 (6절):** Grokking 하지 못한 L01 이 3개 이상이면 멈춘다. 1 ~ 2개면 그 Seed 의
   2단계 run 만 빼고 기록에 남긴다.
3. **마스크:** Grokking 한 L01 마다 ``checkpoints/<run_id>/final.pt`` 에서 Calibration Δ$L_e$ 를
   하나씩 재서 순위를 매기고, 상위 24개를 함께 막아 조작 확인을 한다 (4.1절). 결과는
   ``experiments/runs/<run_id>/masks.json`` (있으면 다시 읽는다). 결과 지표는 읽지 않는다.
4. **대기열:** ``configs/queue/p6b.yaml`` (L02 ~ L06).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.analysis import lottery  # noqa: E402
from src.connectivity.masks import n_edges_for_density  # noqa: E402

RHO = 0.0612245
SEEDS = range(10)
EXPLORE_SEEDS = range(5)  # L02 · L04 · L06
BASE = "p6_exp05_crossrand_l01_i{s}m{s}o0"
P3_TWIN = "p3_exp04_crossrand_r1_i{s}m{s}o0"
TWIN_SEEDS = range(3)
REINIT = 100  # L04 init_seed = s + 100
COMMON = {
    "train.lr": 3.0e-4,
    "train.weight_decay": 1.0,
    "model.init_std": 0.02,
    "train.snapshots": {"steps": [], "rise_acc": None, "after_candidate": None},
}
HEADER = """\
# P6 2단계 (prereg-v2.1 3절, H5): scripts/make_masks.py 가 만든다 — 손으로 고치지 않는다.
# 고정 무작위 Router Cross-Model, ρ 6.1% (교차 간선 24개).
# L03 · L05 는 Seed 10, L02 · L04 · L06 은 5.
# L02 = 상위 마스크 + L01 마지막 가중치, L03 = 상위 + 같은 초기값, L04 = 상위 + init_seed s+100,
# L05 = 무작위 (mask_seed s), L06 = 하위. 마스크는 experiments/runs/<L01>/masks.json.
defaults:
  phase: p6
  exp: exp05
  data: configs/data/add97.yaml
  train: configs/train/base.yaml
jobs:
"""


def _summary(root: Path, run_id: str) -> dict | None:
    f = root / "experiments" / "runs" / run_id / "summary.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def determinism(root: Path) -> list[str]:
    """3.2절. 어긋난 것을 문장으로 돌려준다 (빈 목록 = 통과)."""
    bad = []
    for s in TWIN_SEEDS:
        a, b = _summary(root, BASE.format(s=s)), _summary(root, P3_TWIN.format(s=s))
        if a is None or b is None:
            bad.append(f"s={s}: run 없음 ({'L01' if a is None else 'P3'})")
            continue
        for k in ("t_grok", "steps_done", "t_mem"):
            if a[k] != b[k]:
                bad.append(f"s={s}: {k} L01 {a[k]} ≠ P3 {b[k]}")
    return bad


def base_status(root: Path) -> tuple[list[int], list[int], list[int]]:
    """(Grokking 한 Seed, 못 한 Seed, 아직 없는 Seed)."""
    ok, fail, missing = [], [], []
    for s in SEEDS:
        sm = _summary(root, BASE.format(s=s))
        if sm is None:
            missing.append(s)
        elif sm["t_grok"] is None:
            fail.append(s)
        else:
            ok.append(s)
    return ok, fail, missing


def masks_for(root: Path, s: int, n: int, device: str) -> dict:
    rid = BASE.format(s=s)
    out = root / "experiments" / "runs" / rid / "masks.json"
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8"))
    cfg = json.loads((out.parent / "config.json").read_text(encoding="utf-8"))
    st = torch.load(root / "checkpoints" / rid / "final.pt", map_location="cpu", weights_only=False)
    ab = lottery.Ablator(cfg["model"], cfg["data"], st["state_dict"], device=device)
    rec = lottery.measure_base(ab, rid, int(st["step"]), s, n)
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return rec


def job(cond: str, s: int, edges: list, init_seed: int, init_from: str | None = None) -> dict:
    sets = {
        "model.density": RHO,
        "model.edges": edges,
        "model.mask_seed": s,
        "train.init_seed": init_seed,
        **COMMON,
    }
    j = {"model": "configs/model/cross_model_random.yaml", "variant": cond, "set": sets}
    if init_from:
        j["init_from"] = init_from
    return j


def stage_b_jobs(recs: dict[int, dict]) -> list[dict]:
    jobs = []
    for s, r in sorted(recs.items()):
        if s in EXPLORE_SEEDS:
            jobs.append(job("l02", s, r["top"], s, f"checkpoints/{BASE.format(s=s)}/final.pt"))
        jobs.append(job("l03", s, r["top"], s))
        if s in EXPLORE_SEEDS:
            jobs.append(job("l04", s, r["top"], s + REINIT))
        jobs.append(job("l05", s, r["random"], s))
        if s in EXPLORE_SEEDS:
            jobs.append(job("l06", s, r["bottom"], s))
    return jobs


def write_queue(path: Path, jobs: list[dict]) -> None:
    lines = [HEADER] + [f"  - {json.dumps(j, ensure_ascii=False)}\n" for j in jobs]
    path.write_text("".join(lines), encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--queue", type=Path, default=ROOT / "configs" / "queue" / "p6b.yaml")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args(argv)

    ok, fail, missing = base_status(args.root)
    if missing:
        print(f"L01 이 아직 끝나지 않았다: s = {missing}", file=sys.stderr)
        return 2
    bad = determinism(args.root)
    if bad:
        print(
            "결정성 확인 실패 — 2단계를 시작하지 않는다 (6절):", *bad, sep="\n  ", file=sys.stderr
        )
        return 3
    print("결정성 확인 통과 (L01 s = 0 ~ 2 = P3)")
    if len(fail) >= 3:
        print(f"Grokking 못 한 L01 {len(fail)}개 (s = {fail}) — 멈춘다 (6절)", file=sys.stderr)
        return 4
    if fail:
        print(f"Grokking 못 한 L01: s = {fail} — 그 Seed 의 2단계 run 은 만들지 않는다")
    if args.check_only:
        return 0

    n = n_edges_for_density(RHO)
    recs = {s: masks_for(args.root, s, n, args.device) for s in ok}
    n_ok = sum(r["manipulation"]["ok"] for r in recs.values())
    for s, r in recs.items():
        m = r["manipulation"]
        print(
            f"s={s}: 상위 함께 막기 ΔL {m['top_joint']:.4g} · 무작위 95% {m['random_p95']:.4g} "
            f"· 기준 손실 × {m['min_rel']:.0%} = {m['min_rel'] * m['base_loss']:.4g} "
            f"→ {'통과' if m['ok'] else '미달'}"
        )
    verdict = "판정 가능" if n_ok >= 6 else "H5 판정 불가 (조작 실패, 4.1절) — 2단계는 그대로 돈다"
    print(f"조작 확인: {n_ok}/{len(SEEDS)} → {verdict}")
    jobs = stage_b_jobs(recs)
    write_queue(args.queue, jobs)
    print(f"{args.queue}: {len(jobs)}개")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
