"""EXP-11 head mean ablation (기획서 v0.6 §28.5, 탐색) — 고른 head 대 무작위 head 200회.

    python scripts/exp11_ablate.py --hf-root C:\\exp11\\hf --out results/exp11/pythia160m-deduped

선택 규칙 (검증 집합 B 를 보기 전에 고정, 2026-12-08):
- head 선택: ``heads.csv`` 의 탐색 집합 A 점수로 step ``--sel-from`` → ``--sel-to`` (512 → 1000)
  증가량 상위 ``--k`` (4) 개. 4 는 step 1000 에서 점수가 0.5 를 넘는 head 수다.
- 평균: 각 체크포인트에서 집합 A 를 돌려 head 별 출력 평균 (위치 · 표본 전체).
- 효과: 검증 집합 B 의 로짓 차이 평균 감소량 (기준 − 개입). 정확도 · 손실도 같이 적는다.
- 대조: 같은 수 무작위 head 200 회 (고른 head 제외), 층 분포를 맞춘 무작위 200 회.
  보고는 고른 head 효과가 대조 분포의 몇 번째 백분위인지 (§28.9 RQ-R2: 95 백분위 기준).
- 민감도: 고른 head 를 0 으로 바꾼 경우.

출력 (``--out``): ``ablation.csv`` (체크포인트 × 개입 한 줄씩), ``ablation_summary.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scripts.exp11_measure import snapshot_dirs  # noqa: E402
from src.analysis import ablation, rings  # noqa: E402


def evaluate(model, tokens, length, batch, device, n_vocab) -> dict:
    parts = []
    with torch.inference_mode():
        for b in range(0, len(tokens), batch):
            x = tokens[b : b + batch].to(device)
            parts.append(rings.repeat_behavior(model(input_ids=x).logits, x, length, n_vocab))
    s = rings.summarize_behavior(parts)
    return {k: s[k] for k in ("logit_diff_mean", "acc", "loss")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--hf-root", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=ROOT / "env/exp11/manifest-20261130.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--heads", type=Path, help="기본: <out>/heads.csv")
    ap.add_argument("--inputs", type=Path, help="기본: <out>/inputs.json (Seed · 길이 · 범위)")
    ap.add_argument("--steps", type=int, nargs="*", default=[512, 1000, 2000, 4000, 16000])
    ap.add_argument("--sel-from", type=int, default=512)
    ap.add_argument("--sel-to", type=int, default=1000)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0, help="무작위 대조 Seed")
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    from transformers import GPTNeoXForCausalLM

    heads_csv = args.heads or args.out / "heads.csv"
    inp = json.loads((args.inputs or args.out / "inputs.json").read_text(encoding="utf-8"))
    with heads_csv.open(encoding="utf-8") as f:
        chosen = ablation.select_heads(list(csv.DictReader(f)), args.sel_from, args.sel_to, args.k)
    n, length = inp["n"], inp["length"]
    low, high = inp["token_range"]
    sets = {
        "A": rings.repeat_tokens(n, length, low, high, inp["seeds"]["A"]),
        "B": rings.repeat_tokens(n, length, low, high, inp["seeds"]["B"]),
    }
    for name, t in sets.items():
        if rings.tokens_sha256(t) != inp["sha256"][name]:
            raise SystemExit(f"집합 {name} 의 토큰 해시가 inputs.json 과 다르다")
    print(f"고른 head (A, {args.sel_from}→{args.sel_to} 증가 상위 {args.k}): {chosen}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    dirs = snapshot_dirs(args.manifest, args.hf_root)
    rows, summary = [], {"chosen": chosen, "rule": vars(args) | {"hf_root": str(args.hf_root)}}
    summary["rule"] = {k: str(v) if isinstance(v, Path) else v for k, v in summary["rule"].items()}
    summary["steps"] = {}
    for s in args.steps:
        t0 = time.time()
        d, commit = dirs[s]
        model = GPTNeoXForCausalLM.from_pretrained(
            str(d), torch_dtype=torch.float32, attn_implementation="eager"
        ).to(args.device)
        model.eval()
        cfg = model.config
        nl, nh = cfg.num_hidden_layers, cfg.num_attention_heads
        n_vocab = min(cfg.vocab_size, 50277)
        mods = [layer.attention.dense for layer in model.gpt_neox.layers]
        a = sets["A"]
        batches = [a[b : b + args.batch].to(args.device) for b in range(0, len(a), args.batch)]
        means = ablation.capture_head_means(model, mods, nh, batches).to(args.device)

        def run(
            kind, draw, hs, mean=True, _s=s, _m=model, _mods=mods, _means=means, _nh=nh, _nv=n_vocab
        ):
            with ablation.HeadAblation(_mods, hs, _means if mean else None, _nh):
                r = evaluate(_m, sets["B"], length, args.batch, args.device, _nv)
            row = {
                "step": _s,
                "kind": kind,
                "draw": draw,
                "heads": " ".join(f"{li}.{h}" for li, h in hs),
            }
            rows.append(row | r)
            return r

        base = run("baseline", "", [])
        sel = run("chosen_mean", "", chosen)
        zero = run("chosen_zero", "", chosen, mean=False)
        eff = {"random": [], "layer_matched": []}
        sets_r = ablation.random_head_sets(nl, nh, args.k, args.draws, args.seed, exclude=chosen)
        sets_l = ablation.random_head_sets(
            nl, nh, args.k, args.draws, args.seed + 1, [li for li, _ in chosen], chosen
        )
        for i, hs in enumerate(sets_r):
            eff["random"].append(base["logit_diff_mean"] - run("random", i, hs)["logit_diff_mean"])
        for i, hs in enumerate(sets_l):
            r = run("layer_matched", i, hs)
            eff["layer_matched"].append(base["logit_diff_mean"] - r["logit_diff_mean"])
        e_sel = base["logit_diff_mean"] - sel["logit_diff_mean"]
        summary["steps"][s] = {
            "commit": commit,
            "baseline": base,
            "chosen_mean": sel,
            "chosen_zero": zero,
            "effect_chosen": e_sel,
            "effect_zero": base["logit_diff_mean"] - zero["logit_diff_mean"],
            "random_p95": sorted(eff["random"])[int(0.95 * len(eff["random"])) - 1],
            "layer_matched_p95": sorted(eff["layer_matched"])[
                int(0.95 * len(eff["layer_matched"])) - 1
            ],
            "percentile_random": ablation.percentile_of(e_sel, eff["random"]),
            "percentile_layer_matched": ablation.percentile_of(e_sel, eff["layer_matched"]),
            "seconds": round(time.time() - t0, 1),
        }
        print(f"step{s}: " + json.dumps(summary["steps"][s], ensure_ascii=False), flush=True)
        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    with (args.out / "ablation.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (args.out / "ablation_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
