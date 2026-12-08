"""EXP-11 head 개입 도구 (``src/analysis/ablation.py``)."""

import torch

from src.analysis import ablation


class Tiny(torch.nn.Module):
    """층 2개, 각 층 o-proj (head 3 × d_head 2 = 6) 를 항등 행렬로 둔 모델."""

    def __init__(self):
        super().__init__()
        self.dense = torch.nn.ModuleList([torch.nn.Linear(6, 6, bias=False) for _ in range(2)])
        for m in self.dense:
            torch.nn.init.eye_(m.weight)

    def forward(self, x):
        return [m(x) for m in self.dense]


def test_select_heads_takes_largest_gain_with_tiebreak():
    rows = []
    for step, scores in ((512, [0.1, 0.2, 0.0, 0.5]), (1000, [0.9, 0.2, 0.4, 0.9])):
        for i, v in enumerate(scores):
            rows.append({"step": step, "layer": i // 2, "head": i % 2, "score_repeat": v})
    # 증가량: (0,0) 0.8 · (0,1) 0 · (1,0) 0.4 · (1,1) 0.4 → 동점은 (층, head) 순
    assert ablation.select_heads(rows, 512, 1000, 3) == [(0, 0), (1, 0), (1, 1)]


def test_capture_means_and_mean_ablation_replace_only_chosen_heads():
    m = Tiny()
    x = torch.arange(24, dtype=torch.float32).reshape(2, 2, 6)
    means = ablation.capture_head_means(m, m.dense, 3, [x])
    assert means.shape == (2, 3, 2)
    assert torch.allclose(means[0], x.reshape(-1, 3, 2).mean(0))
    with ablation.HeadAblation(m.dense, [(1, 2)], means, 3):
        out = m(x)
    assert torch.equal(out[0], x)  # 층 0 은 그대로
    assert torch.equal(out[1][..., :4], x[..., :4])  # 층 1 head 0 · 1 그대로
    assert torch.allclose(out[1][..., 4:], means[1, 2].expand(2, 2, 2))
    assert torch.equal(m(x)[1], x)  # 나오면 훅이 풀린다


def test_zero_ablation():
    m = Tiny()
    x = torch.ones(1, 1, 6)
    with ablation.HeadAblation(m.dense, [(0, 0)], None, 3):
        out = m(x)
    assert torch.equal(out[0][..., :2], torch.zeros(1, 1, 2))
    assert torch.equal(out[0][..., 2:], torch.ones(1, 1, 4))


def test_random_sets_exclude_and_layer_match():
    chosen = [(4, 10), (4, 11), (5, 0)]
    r = ablation.random_head_sets(12, 12, 3, 50, 0, exclude=chosen)
    assert all(len(s) == 3 and not set(s) & set(chosen) for s in r)
    assert len({tuple(s) for s in r}) > 40
    lm = ablation.random_head_sets(12, 12, 3, 50, 1, [4, 4, 5], chosen)
    assert all(sorted(li for li, _ in s) == [4, 4, 5] and len(set(s)) == 3 for s in lm)
    assert all(not set(s) & set(chosen) for s in lm)
    assert r == ablation.random_head_sets(12, 12, 3, 50, 0, exclude=chosen)  # Seed 고정


def test_percentile_of():
    assert ablation.percentile_of(5.0, [1, 2, 3, 4]) == 100.0
    assert ablation.percentile_of(0.0, [1, 2, 3, 4]) == 0.0
    assert ablation.percentile_of(2.0, [1, 2, 3, 4]) == 37.5
