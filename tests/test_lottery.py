"""P6 마스크 · 간선 중요도 · 2단계 대기열 (prereg-v2.1 3 · 4 · 6절)."""

import json

import pytest
import torch

from scripts import make_masks
from scripts.run_queue import load_queue
from scripts.train import load_initial_weights
from src.analysis import lottery
from src.connectivity.masks import candidate_edges, edge_order, mask_from_config

CFG = {"n_chains": 8, "n_layers": 8}


def test_mask_from_config_explicit_edges():
    edges = [[0, 0, 1], [3, 2, 5], [6, 7, 0]]
    m = mask_from_config({**CFG, "edges": edges, "mask_seed": 4})
    assert m.edges == ((0, 0, 1), (3, 2, 5), (6, 7, 0))
    assert m.mask_seed == 4
    # density 가 있으면 개수가 맞아야 한다 (3개 = 0.0076)
    assert mask_from_config({**CFG, "edges": edges, "density": 3 / 392}).edges == m.edges
    with pytest.raises(ValueError, match="맞지 않는다"):
        mask_from_config({**CFG, "edges": edges, "density": 0.0612245})
    with pytest.raises(ValueError, match="중복"):
        mask_from_config({**CFG, "edges": [[0, 0, 1], [0, 0, 1]]})
    with pytest.raises(ValueError, match="후보가 아니다"):
        mask_from_config({**CFG, "edges": [[0, 1, 1]]})


def test_mask_from_config_without_edges_unchanged():
    a = mask_from_config({**CFG, "density": 0.0612245, "mask_seed": 2})
    assert list(a.edges) == sorted(edge_order(2)[:24])


def test_rank_ties_follow_edge_order():
    cands = candidate_edges()
    deltas = {e: 0.0 for e in cands}
    hi = cands[100]
    deltas[hi] = 0.5
    deltas[cands[5]] = -0.1
    ranked = lottery.rank_edges(deltas, mask_seed=3)
    assert ranked[0] == hi and ranked[-1] == cands[5]
    zeros = [e for e in ranked if deltas[e] == 0.0]
    order = [e for e in edge_order(3) if deltas[e] == 0.0]
    assert zeros == order


def test_top_bottom_and_manipulation():
    cands = candidate_edges()
    important = edge_order(7)[:24]
    deltas = {e: (1.0 if e in important else 0.001) for e in cands}
    top, bottom = lottery.top_bottom(lottery.rank_edges(deltas, 0), 24)
    assert set(top) == set(important) and not set(bottom) & set(important)
    m = lottery.manipulation(deltas, top, n_random=200)
    assert m.ok and m.top_sum == pytest.approx(24.0)
    flat = {e: 0.01 for e in cands}
    assert not lottery.manipulation(flat, lottery.rank_edges(flat, 0)[:24], n_random=200).ok
    with pytest.raises(ValueError):
        lottery.top_bottom(top, 24)


def test_h5_manipulation_needs_six():
    ok = lottery.Manipulation(True, 1, 0, 0)
    no = lottery.Manipulation(False, 0, 1, 0)
    assert lottery.h5_manipulation_ok([ok] * 6 + [no] * 4)
    assert not lottery.h5_manipulation_ok([ok] * 5 + [no] * 5)


def test_masks_record_needs_all_candidates():
    deltas = {e: 0.0 for e in candidate_edges()[:100]}
    with pytest.raises(ValueError, match="392"):
        lottery.masks_record("r", 1, 0.1, deltas, 0, 24)


def _summary(root, run_id, t_grok, steps, t_mem=500):
    d = root / "experiments" / "runs" / run_id
    d.mkdir(parents=True)
    s = {"t_grok": t_grok, "steps_done": steps, "t_mem": t_mem}
    (d / "summary.json").write_text(json.dumps(s), encoding="utf-8")


def test_make_masks_checks(tmp_path):
    for s in range(10):
        _summary(tmp_path, make_masks.BASE.format(s=s), None if s in (8, 9) else 1000 + s, 9000)
    for s in range(3):
        _summary(tmp_path, make_masks.P3_TWIN.format(s=s), 1000 + s, 9000)
    assert make_masks.determinism(tmp_path) == []
    ok, fail, missing = make_masks.base_status(tmp_path)
    assert ok == list(range(8)) and fail == [8, 9] and missing == []
    twin = tmp_path / "experiments" / "runs" / make_masks.P3_TWIN.format(s=1) / "summary.json"
    twin.write_text(json.dumps({"t_grok": 999, "steps_done": 9000, "t_mem": 500}))
    assert any("t_grok" in b for b in make_masks.determinism(tmp_path))


def test_stage_b_queue_parses(tmp_path):
    recs = {
        s: {
            "top": [list(e) for e in edge_order(s)[:24]],
            "bottom": [list(e) for e in edge_order(s)[-24:]],
            "random": [list(e) for e in edge_order(s)[24:48]],
        }
        for s in range(10)
    }
    jobs = make_masks.stage_b_jobs(recs)
    assert len(jobs) == 35  # L03 · L05 10개씩, L02 · L04 · L06 5개씩
    q = tmp_path / "p6b.yaml"
    make_masks.write_queue(q, jobs)
    parsed = load_queue(q)
    ids = [j["run_id"] for j in parsed]
    assert len(set(ids)) == 35
    assert "p6_exp05_crossrand_l04_i100m0o0" in ids
    assert "p6_exp05_crossrand_l05_i9m9o0" in ids
    l02 = [j for j in parsed if "_l02_" in j["run_id"]]
    assert len(l02) == 5 and all(j["init_from"].endswith("final.pt") for j in l02)
    assert any(s.startswith("model.edges=") for s in parsed[0]["sets"])


def test_stage_a_queue_matches_p3_twin():
    jobs = load_queue(make_masks.ROOT / "configs" / "queue" / "p6a.yaml")
    assert [j["run_id"] for j in jobs] == [make_masks.BASE.format(s=s) for s in range(10)]


def test_load_initial_weights_roundtrip(tmp_path):
    torch.manual_seed(0)
    a, b = torch.nn.Linear(4, 3), torch.nn.Linear(4, 3)
    sd = {k: v.to(torch.bfloat16) for k, v in a.state_dict().items()}
    torch.save({"step": 5, "state_dict": sd}, tmp_path / "final.pt")
    load_initial_weights(b, tmp_path / "final.pt")
    assert torch.allclose(b.weight, a.weight, atol=1e-2)
    assert b.weight.dtype == torch.float32
