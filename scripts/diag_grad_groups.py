"""초반 스텝의 영역별 기울기 노름 진단 (T-014) — 저장소 원장 · 결과 폴더를 건드리지 않는다.

    python scripts/diag_grad_groups.py --model configs/model/parallel_mixing.yaml \\
        --out C:/t014/diag --tag h03 --steps 300 --set train.lr=1e-3 --set model.init_std=0.02 \\
        --set train.weight_decay=0.1

- CUDA Graph 없이 학습 스텝을 직접 돌리며 ``--every`` 스텝마다 한 줄(JSON)을 쓴다:
  손실 · 배치 정확도 · 자르기 전 기울기 노름(영역별: embed · chains · adapters · head) ·
  자르기 배율 · 영역별 가중치 노름.
- 영역은 파라미터 이름의 첫 부분으로 나눈다. 학습 코드는 바꾸지 않는다. 진단 전용이다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def group_of(name: str) -> str:
    head = name.split(".")[0]
    return head if head in ("embed", "chains", "adapters", "head") else "other"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=ROOT / "configs" / "data" / "add97.yaml")
    ap.add_argument("--train", type=Path, default=ROOT / "configs" / "train" / "base.yaml")
    ap.add_argument("--set", action="append", default=[], dest="sets")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--every", type=int, default=10)
    args = ap.parse_args(argv)

    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415, N812

    from scripts.train import apply_sets  # noqa: PLC0415
    from src.models import load_config  # noqa: PLC0415
    from src.training import RunPaths, TrainConfig, Trainer  # noqa: PLC0415

    cfgs = {
        "model": load_config(args.model),
        "data": load_config(args.data),
        "train": load_config(args.train),
    }
    apply_sets(cfgs, [*args.sets, "train.cuda_graph=false"])
    out = args.out / args.tag
    tr = Trainer(
        cfgs["model"],
        cfgs["data"],
        TrainConfig.from_dict(cfgs["train"]),
        RunPaths.under(out, "diag"),
        "diag",
    )
    named = [(n, p) for n, p in tr.model.named_parameters() if p.requires_grad]
    groups = sorted({group_of(n) for n, _ in named})
    log = out / "grad_groups.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as f:
        for step in range(args.steps):
            tr._load_batch(step)
            with torch.autocast(tr.device.type, dtype=torch.bfloat16, enabled=tr.amp):
                logits = tr.model(tr.x_s)
                loss = F.cross_entropy(logits.float(), tr.y_s)
            loss.backward()
            row = None
            if step % args.every == 0 or step == args.steps - 1:
                gn = {g: 0.0 for g in groups}
                wn = {g: 0.0 for g in groups}
                for n, p in named:
                    if p.grad is not None:
                        gn[group_of(n)] += p.grad.float().pow(2).sum().item()
                    wn[group_of(n)] += p.detach().float().pow(2).sum().item()
                total = sum(gn.values()) ** 0.5
                clip = tr.cfg.grad_clip
                row = {
                    "step": step,
                    "loss": round(loss.item(), 5),
                    "acc": round((logits.argmax(-1) == tr.y_s).float().mean().item(), 4),
                    "grad_total": total,
                    "clip_scale": min(1.0, clip / (total + 1e-6)) if clip else 1.0,
                    "grad": {g: v**0.5 for g, v in gn.items()},
                    "weight": {g: v**0.5 for g, v in wn.items()},
                }
            if tr.cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(tr.params, tr.cfg.grad_clip)
            tr.opt.step()
            tr.opt.zero_grad(set_to_none=True)
            if row is not None:
                f.write(json.dumps(row) + "\n")
    print(log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
