"""P6 중요 경로 (EXP-05, H5): 간선 중요도와 마스크 선택 (`docs/preregistration-v2.1.md` 4절).

- 간선 중요도 Δ$L_e$ = L(−e) − L: 간선 e 의 Adapter 출력을 0 으로 막았을 때 **Calibration**
  평균 교차 엔트로피의 증가 (v1 $q_e$ 와 같은 측정, 다만 max(0, ·) 로 자르지 않는다 —
  순위를 매기려면 음수와 0 을 구별해야 한다). Validation · Test 는 쓰지 않는다.
- 순위: Δ$L_e$ 내림차순, 같은 값은 ``edge_order(mask_seed)`` 순서로 푼다.
- 상위 마스크 = 앞 n 개, 하위 마스크 = 뒤 n 개, 무작위 마스크 = ``ConnectionMask.nested``.
- 조작 확인: 상위 마스크의 Σ Δ$L_e$ 가 무작위 n 개 마스크 1,000개 (``mask_seed`` 1000 + j)
  의 Σ Δ$L_e$ 95 백분위를 넘는가.

측정은 동결 코드 ``src/analysis/connectivity`` 의 모델 재구성 · 손실 계산을 그대로 쓴다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from src.analysis.connectivity import _adapters, _loss
from src.connectivity.masks import ConnectionMask, Edge, candidate_edges, edge_order
from src.models import build_model
from src.training.data import load_splits

N_RANDOM = 1000
RANDOM_SEED0 = 1000


@torch.no_grad()
def edge_deltas(
    model_cfg: dict,
    data_cfg: dict,
    state_dict: dict,
    *,
    device="cpu",
    batch: int = 1024,
    split: str = "calib",
) -> tuple[float, dict[Edge, float]]:
    """체크포인트 하나에서 허용된 간선마다 Δ$L_e$ (자르지 않음). (기준 손실, {간선: Δ})."""
    p, splits, _ = load_splits(data_cfg, device)
    data = splits[split]
    model = build_model({**model_cfg, "impl": "loop"}, p, device=device)
    model.load_state_dict({k: v.float() for k, v in state_dict.items()})
    model.eval()
    ads = _adapters(model)
    base = _loss(model, data.x, data.y, batch)
    out: dict[Edge, float] = {}
    for e in ads.mask.edges:
        w = ads[e].up.weight
        saved = w.detach().clone()
        w.zero_()
        out[tuple(e)] = _loss(model, data.x, data.y, batch) - base
        w.copy_(saved)
    return base, out


def rank_edges(deltas: dict[Edge, float], mask_seed: int) -> list[Edge]:
    """Δ 내림차순. 같은 값은 ``edge_order(mask_seed)`` 에서 앞선 간선이 먼저."""
    pos = {e: k for k, e in enumerate(edge_order(mask_seed))}
    return sorted(deltas, key=lambda e: (-deltas[e], pos[e]))


def top_bottom(ranked: list[Edge], n: int) -> tuple[list[Edge], list[Edge]]:
    if not 0 < n <= len(ranked) // 2:
        raise ValueError(f"간선 수 n 은 1 ~ {len(ranked) // 2}: {n}")
    return ranked[:n], ranked[-n:]


def random_mask(mask_seed: int, n: int) -> list[Edge]:
    """P2 ~ P5 와 같은 중첩 마스크의 앞 n 개."""
    return list(ConnectionMask.nested(mask_seed, n_edges=n).edges)


@dataclass
class Manipulation:
    ok: bool
    top_sum: float
    random_p95: float
    random_median: float


def manipulation(
    deltas: dict[Edge, float], top: list[Edge], n_random: int = N_RANDOM
) -> Manipulation:
    """상위 마스크 Σ Δ 가 무작위 마스크 Σ Δ 분포의 95 백분위보다 큰가 (4.1절)."""
    sums = np.array(
        [sum(deltas[e] for e in random_mask(RANDOM_SEED0 + j, len(top))) for j in range(n_random)]
    )
    top_sum = float(sum(deltas[e] for e in top))
    p95 = float(np.percentile(sums, 95))
    return Manipulation(top_sum > p95, top_sum, p95, float(np.median(sums)))


def h5_manipulation_ok(results: list[Manipulation], need: int = 6) -> bool:
    """기반 run 10개 중 ``need`` 개 이상이 조작 확인을 넘어야 H5 를 판정한다."""
    return sum(m.ok for m in results) >= need


def masks_record(
    run_id: str, step: int, base_loss: float, deltas: dict[Edge, float], mask_seed: int, n: int
) -> dict:
    """``experiments/runs/<L01 run_id>/masks.json`` 에 쓰는 내용."""
    if set(deltas) != set(candidate_edges()):
        raise ValueError(f"기반 run 은 교차 간선 392개를 모두 가져야 한다: {len(deltas)}개")
    ranked = rank_edges(deltas, mask_seed)
    top, bottom = top_bottom(ranked, n)
    m = manipulation(deltas, top)
    return {
        "run_id": run_id,
        "checkpoint": "final",
        "step": step,
        "split": "calib",
        "base_loss": base_loss,
        "mask_seed": mask_seed,
        "n_edges": n,
        "top": [list(e) for e in top],
        "bottom": [list(e) for e in bottom],
        "random": [list(e) for e in random_mask(mask_seed, n)],
        "manipulation": vars(m),
        "deltas": [[*e, d] for e, d in sorted(deltas.items())],
    }
