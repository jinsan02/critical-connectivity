"""P6 중요 경로 (EXP-05, H5): 간선 중요도와 마스크 선택 (`docs/preregistration-v2.1.md` 4절).

- 간선 중요도 Δ$L_e$ = L(−e) − L: 간선 e 의 Adapter 출력을 0 으로 막았을 때 **Calibration**
  평균 교차 엔트로피의 증가 (v1 $q_e$ 와 같은 측정, 다만 max(0, ·) 로 자르지 않는다 —
  순위를 매기려면 음수와 0 을 구별해야 한다). Validation · Test 는 쓰지 않는다.
- 순위: Δ$L_e$ 내림차순, 같은 값은 ``edge_order(mask_seed)`` 순서로 푼다.
- 상위 마스크 = 앞 n 개, 하위 마스크 = 뒤 n 개, 무작위 마스크 = ``ConnectionMask.nested``.
- 조작 확인 (함께 막기, 4.1절): 상위 n 개를 **함께** 막았을 때의 손실 증가 Δ$L$(상위) 가
  ① 무작위 n 개 마스크 1,000개 (``mask_seed`` 1000 + j) 를 함께 막았을 때 증가의 95 백분위보다
  크고, ② 기준 손실의 10% 이상이어야 통과한다. 간선 하나씩 막은 Δ 의 합은 상위 마스크가
  정의상 늘 크므로 확인이 되지 않는다.

측정은 동결 코드 ``src/analysis/connectivity`` 의 모델 재구성 · 손실 계산을 그대로 쓴다.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch

from src.analysis.connectivity import _adapters, _loss
from src.connectivity.masks import ConnectionMask, Edge, candidate_edges, edge_order
from src.models import build_model
from src.training.data import load_splits

N_RANDOM = 1000
RANDOM_SEED0 = 1000
MIN_REL = 0.10  # 조작 확인 ②: Δ$L$(상위) ≥ 기준 손실 × 10%


class Ablator:
    """체크포인트 하나를 싣고 간선 묶음을 막았을 때의 Calibration 손실 증가를 잰다."""

    @torch.no_grad()
    def __init__(
        self,
        model_cfg: dict,
        data_cfg: dict,
        state_dict: dict,
        *,
        device="cpu",
        batch: int = 1024,
        split: str = "calib",
    ):
        p, splits, _ = load_splits(data_cfg, device)
        self.data, self.batch = splits[split], batch
        self.model = build_model({**model_cfg, "impl": "loop"}, p, device=device)
        self.model.load_state_dict({k: v.float() for k, v in state_dict.items()})
        self.model.eval()
        self.ads = _adapters(self.model)
        self.edges = [tuple(e) for e in self.ads.mask.edges]
        self.base = self._loss()

    def _loss(self) -> float:
        return _loss(self.model, self.data.x, self.data.y, self.batch)

    @torch.no_grad()
    def delta(self, edges: Iterable[Edge]) -> float:
        """간선 묶음의 Adapter 출력을 함께 0 으로 막았을 때 손실 증가 (끝나면 되돌린다)."""
        saved = []
        for e in edges:
            w = self.ads[e].up.weight
            saved.append((w, w.detach().clone()))
            w.zero_()
        try:
            return self._loss() - self.base
        finally:
            for w, s in saved:
                w.copy_(s)


def edge_deltas(ab: Ablator) -> dict[Edge, float]:
    """허용된 간선마다 Δ$L_e$ (하나씩, 자르지 않음)."""
    return {e: ab.delta([e]) for e in ab.edges}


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
    top_joint: float  # 상위 n 개를 함께 막은 손실 증가
    random_p95: float  # 무작위 n 개를 함께 막은 증가의 95 백분위
    random_median: float
    base_loss: float
    min_rel: float = MIN_REL


def joint_check(
    top_joint: float, random_joint: Iterable[float], base_loss: float, min_rel: float = MIN_REL
) -> Manipulation:
    """4.1절 판정: ① 무작위 95 백분위 초과 ② 기준 손실 × ``min_rel`` 이상."""
    r = np.asarray(list(random_joint), float)
    p95 = float(np.percentile(r, 95))
    ok = top_joint > p95 and top_joint >= min_rel * base_loss
    return Manipulation(bool(ok), float(top_joint), p95, float(np.median(r)), base_loss, min_rel)


def manipulation(ab: Ablator, top: list[Edge], n_random: int = N_RANDOM) -> Manipulation:
    rand = [ab.delta(random_mask(RANDOM_SEED0 + j, len(top))) for j in range(n_random)]
    return joint_check(ab.delta(top), rand, ab.base)


def h5_manipulation_ok(results: list[Manipulation], need: int = 6) -> bool:
    """기반 run 10개 중 ``need`` 개 이상이 조작 확인을 넘어야 H5 를 판정한다."""
    return sum(m.ok for m in results) >= need


def masks_record(
    run_id: str,
    step: int,
    base_loss: float,
    deltas: dict[Edge, float],
    mask_seed: int,
    n: int,
    manip: Manipulation,
) -> dict:
    """``experiments/runs/<L01 run_id>/masks.json`` 에 쓰는 내용."""
    if set(deltas) != set(candidate_edges()):
        raise ValueError(f"기반 run 은 교차 간선 392개를 모두 가져야 한다: {len(deltas)}개")
    top, bottom = top_bottom(rank_edges(deltas, mask_seed), n)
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
        "manipulation": vars(manip),
        "deltas": [[*e, d] for e, d in sorted(deltas.items())],
    }


def measure_base(ab: Ablator, run_id: str, step: int, mask_seed: int, n: int) -> dict:
    """기반 run 하나: 간선별 Δ → 순위 · 마스크 → 함께 막기 조작 확인 → 기록."""
    deltas = edge_deltas(ab)
    top, _ = top_bottom(rank_edges(deltas, mask_seed), n)
    return masks_record(run_id, step, ab.base, deltas, mask_seed, n, manipulation(ab, top))
