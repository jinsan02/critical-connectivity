---
license: mit
tags:
- grokking
- training-dynamics
- modular-arithmetic
- mixture-of-experts
- research-checkpoints
library_name: pytorch
---

# Critical Connectivity — selected checkpoints (16 runs)

Weights from the *critical-connectivity* study (64M-parameter clusters of 8 small
transformers learning `a + b mod p`). The architectures are custom; load them with the code at
<https://github.com/jinsan02/critical-connectivity>. Training records for all 525 runs are in
the companion dataset
[`haribomalibu/critical-connectivity-runs`](https://huggingface.co/datasets/haribomalibu/critical-connectivity-runs).

한국어 요약: 실험 525회 중 16회의 가중치. 구조가 직접 만든 것이라 저장소 코드로 불러온다.

## Contents

`index.json` lists every file with its training step and the sha256 of the original `.pt`
checkpoint (the same hash as in the repository's `experiments/ARTIFACTS.tsv`).

| Group | Runs | Files per run |
| --- | --- | --- |
| Trajectory | P4 ρ 6.1 % seed 0 for `cross` and `pmix`; P3 ρ 6 % seed 0 for `crossrand` and `crosshash` | `t0` (prediction point: the memorization step, capped at 2,000), snapshots at 1K · 2K · 5K · 10K · 20K · 50K steps, first step with eval accuracy > 50 %, grokking candidate + 5K, `final` |
| Final | P4 ρ 7.1 · 8.4 · 9.9 % seed 0 (`cross`, `pmix`); P2 ρ 0 and 1 seed 0 (`cross`, `pmix`); P7 (p = 113) ρ 6.1 % and 1 seed 0 | `t0`, `final` |

Each run folder also has the run's `config.json`, `summary.json` (T_mem, T_grok, final
accuracies) and, where present, `snapshots.json`. Tensors are bfloat16 as trained.

## Loading

```python
import json
from safetensors.torch import load_file
from src.models import build_model  # from the GitHub repository

run = "p4_exp02_cross_r0.0612245_i0m0o0"
cfg = json.load(open(f"{run}/config.json"))
model = build_model(cfg["model"], cfg["data"]["p"], seed=0, device="cpu")
state = {k: v.float() for k, v in load_file(f"{run}/final.safetensors").items()}
model.load_state_dict(state, strict=True)
```

## Notes

- `pmix` training is not bit-reproducible (CUDA `index_add`, repository TROUBLESHOOTING T-015);
  retraining with the same seed gives a close but different model.
- The files are bfloat16 copies of the fp32 training weights, so accuracy measured from them
  can differ slightly from `summary.json` (checked on 3 runs: identical on 2, 0.9426 vs 0.9405
  on `p4_exp02_cross_r0.0612245_i0m0o0`).
- These are research checkpoints for studying training dynamics, not general-purpose models.
