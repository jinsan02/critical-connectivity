"""P2 탐색 지표 (사전등록 판정에 쓰지 않는다) → explore.csv.

run 마다: Grokking 여부 · T_grok · T_mem, Val 95% 처음 도달, Train 붕괴 횟수(Train ≥ 0.95 뒤 < 0.5),
반-Grokking, Router 붕괴(D-001), C_eff. 끝에 몇 가지 Spearman 을 찍는다.

    python reports/p2/explore.py   (본체 · 노트북 모두 MKL_THREADING_LAYER=SEQUENTIAL, T-012)
"""

import csv
import json
import math
import sys
from pathlib import Path

import pyarrow.parquet as pq
from scipy import stats as ss

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.analysis import density  # noqa: E402

HERE = Path(__file__).resolve().parent


def train_collapses(train_acc) -> int:
    n, hi = 0, False
    for a in train_acc:
        if a is None:
            continue
        if a >= 0.95:
            hi = True
        elif hi and a < 0.5:
            n, hi = n + 1, False
    return n


rows = []
for r in density.load(ROOT, ["p2_exp02_"]):
    run = ROOT / "experiments" / "runs" / r.run_id
    s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    ceff = json.loads((run / "ceff.json").read_text(encoding="utf-8")).get("c_eff")
    cols = ["step", "train_acc", "eval_acc"]
    t = pq.read_table(run / "metrics.parquet", columns=cols).to_pydict()
    pairs = zip(t["step"], t["eval_acc"], strict=True)
    v95 = next((st for st, v in pairs if v is not None and v >= 0.95), None)
    rows.append(
        {
            "arch": r.arch,
            "rho": r.rho,
            "seed": r.mask_seed,
            "grok": 0 if s["censored"] else 1,
            "t_grok": s["t_grok"],
            "t_mem": s["t_mem"],
            "first_val95": v95,
            "train_collapses": train_collapses(t["train_acc"]),
            "anti_grok": s["anti_grok"],
            "router_collapse": r.router_collapse,
            "c_eff": ceff,
            "steps": s["steps_done"],
        }
    )
rows.sort(key=lambda x: (x["arch"], x["rho"], x["seed"]))
with open(HERE / "explore.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

for a in ("cross", "pmix"):
    al = [x for x in rows if x["arch"] == a]
    ev = [x for x in al if x["grok"]]
    print(a, "Val 95% 도달", sum(x["first_val95"] is not None for x in al), "/", len(al))
    for name, xs, ys in (
        (
            "C_eff ~ log T_grok (Grokking 한 run)",
            [x["c_eff"] for x in ev],
            [math.log10(x["t_grok"]) for x in ev],
        ),
        ("C_eff ~ G", [x["c_eff"] for x in al], [x["grok"] for x in al]),
        ("ρ ~ C_eff", [x["rho"] for x in al], [x["c_eff"] for x in al]),
    ):
        rho, p = ss.spearmanr(xs, ys)
        print(f"  {name}: ρ = {rho:.2f}, p = {p:.3g}")
low = [x for x in rows if x["arch"] == "cross" and x["rho"] <= 0.06]
for k in (1, 0):
    sub = [x for x in low if x["router_collapse"] == k]
    print(f"cross ρ ≤ 6% Router 붕괴 {k}: {sum(x['grok'] for x in sub)}/{len(sub)} Grokking")
