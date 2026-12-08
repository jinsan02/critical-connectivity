"""EXP-11 head 개입 (기획서 v0.6 §28.5) — head 선택 · 평균 바꾸기 · 무작위 대조.

모델 종류와 무관한 부분만 둔다. 출력 투영(o-proj) 입력은 (B, T, H·d_head) 이고 head h 는
``[h·d_head, (h+1)·d_head)`` 구간이다 (GPT-NeoX 의 ``attention.dense`` 입력).

- ``select_heads``: 탐색 집합 A 의 점수로만 고른다. 구간 증가량 상위 k 개 (§28.5-1).
- ``capture_head_means``: 참조 입력에서 head 별 출력 평균 (위치 · 표본 전체).
- ``HeadAblation``: 고른 head 의 출력을 평균(또는 0)으로 바꾸는 forward pre-hook.
- ``random_head_sets``: 같은 수의 무작위 head (전체 또는 층 분포를 맞춘 대조, §28.5-3).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

Head = tuple[int, int]


def select_heads(rows: Sequence[dict], step_from: int, step_to: int, k: int) -> list[Head]:
    """``heads.csv`` 행(step · layer · head · score_repeat)에서 구간 점수 증가 상위 k 개.

    동점은 (층, head) 순서로 정한다.
    """
    score = {
        (int(r["step"]), int(r["layer"]), int(r["head"])): float(r["score_repeat"]) for r in rows
    }
    heads = sorted({(li, h) for (_, li, h) in score})
    gain = [(score[(step_to, li, h)] - score[(step_from, li, h)], li, h) for li, h in heads]
    gain.sort(key=lambda g: (-g[0], g[1], g[2]))
    return [(li, h) for _, li, h in gain[:k]]


def random_head_sets(
    n_layers: int,
    n_heads: int,
    k: int,
    n: int,
    seed: int,
    match_layers: Sequence[int] | None = None,
    exclude: Sequence[Head] = (),
) -> list[list[Head]]:
    """무작위 head 집합 n 개. ``match_layers`` 를 주면 그 층마다 한 개씩 (층 분포 맞춤).

    ``exclude`` 의 head 는 뽑지 않는다 (고른 head 와 겹치지 않는 대조).
    """
    g = torch.Generator().manual_seed(seed)
    ex = set(exclude)
    out = []
    for _ in range(n):
        if match_layers is None:
            pool = [(li, h) for li in range(n_layers) for h in range(n_heads) if (li, h) not in ex]
            idx = torch.randperm(len(pool), generator=g)[:k].tolist()
            out.append(sorted(pool[i] for i in idx))
        else:
            pick: list[Head] = []
            for li in match_layers:
                pool = [h for h in range(n_heads) if (li, h) not in ex and (li, h) not in pick]
                pick.append((li, pool[int(torch.randint(len(pool), (1,), generator=g))]))
            out.append(sorted(pick))
    return out


class _Capture:
    def __init__(self, n_heads: int):
        self.n_heads, self.sum, self.count = n_heads, None, 0

    def __call__(self, module, args):
        x = args[0].detach().float()
        x = x.reshape(-1, self.n_heads, x.shape[-1] // self.n_heads)
        s = x.sum(dim=0)
        self.sum = s if self.sum is None else self.sum + s
        self.count += x.shape[0]


def capture_head_means(
    model, modules: Sequence[torch.nn.Module], n_heads: int, batches
) -> torch.Tensor:
    """``batches`` (입력 텐서 목록)을 돌려 층 × head × d_head 평균 출력을 돌려준다."""
    caps = [_Capture(n_heads) for _ in modules]
    hooks = [m.register_forward_pre_hook(c) for m, c in zip(modules, caps, strict=True)]
    try:
        with torch.inference_mode():
            for x in batches:
                model(x)
    finally:
        for h in hooks:
            h.remove()
    return torch.stack([c.sum / c.count for c in caps])


class HeadAblation:
    """``with HeadAblation(modules, heads, means):`` 안에서 고른 head 출력을 바꾼다.

    ``means`` 가 None 이면 0 으로 바꾼다 (민감도 분석, §28.5-2).
    """

    def __init__(
        self,
        modules: Sequence[torch.nn.Module],
        heads: Sequence[Head],
        means: torch.Tensor | None,
        n_heads: int,
    ):
        self.modules, self.heads, self.means, self.n_heads = modules, list(heads), means, n_heads
        self._hooks: list = []

    def _hook(self, layer: int, hs: list[int]):
        def fn(module, args):
            x = args[0]
            d = x.shape[-1] // self.n_heads
            x = x.clone()
            for h in hs:
                v = 0.0 if self.means is None else self.means[layer, h].to(x.dtype)
                x[..., h * d : (h + 1) * d] = v
            return (x, *args[1:])

        return fn

    def __enter__(self):
        by_layer: dict[int, list[int]] = {}
        for li, h in self.heads:
            by_layer.setdefault(li, []).append(h)
        for li, hs in by_layer.items():
            self._hooks.append(self.modules[li].register_forward_pre_hook(self._hook(li, hs)))
        return self

    def __exit__(self, *exc):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        return False


def percentile_of(value: float, dist: Sequence[float]) -> float:
    """``dist`` 중 ``value`` 보다 작은 비율 × 100 (동점은 절반)."""
    lo = sum(d < value for d in dist)
    eq = sum(d == value for d in dist)
    return 100.0 * (lo + 0.5 * eq) / len(dist)
