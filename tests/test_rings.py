"""EXP-11 학습 나이테 지표 (src/analysis/rings.py) — 합성 텐서, CPU."""

import math

import torch

from src.analysis import rings


def test_parse_name():
    assert rings.parse_name("gpt_neox.embed_in.weight") == ("emb", "embed_in", "weight")
    assert rings.parse_name("gpt_neox.layers.3.attention.query_key_value.bias") == (
        3,
        "attention.query_key_value",
        "bias",
    )
    assert rings.parse_name("gpt_neox.layers.11.mlp.dense_4h_to_h.weight")[0] == 11
    assert rings.parse_name("embed_out.weight") == ("out", "embed_out", "weight")
    # 재지 않는 버퍼
    assert rings.parse_name("gpt_neox.layers.0.attention.rotary_emb.inv_freq") is None
    assert rings.parse_name("gpt_neox.layers.0.attention.bias") is None


def test_tensor_stats():
    prev = torch.ones(4, 4)
    cur = torch.full((4, 4), 2.0)
    s = rings.tensor_stats(cur, prev, prev)
    assert math.isclose(s["rms"], 2.0)
    assert math.isclose(s["rms_delta"], 1.0)
    assert math.isclose(s["move"], 1.0)
    assert math.isclose(s["rel_move"], 1.0)
    assert math.isclose(s["rel_move0"], 1.0)
    # 크기는 그대로인데 방향이 바뀐 경우: 증감 0, 이동량 > 0 (§28.3 — 둘을 따로 본다)
    flip = rings.tensor_stats(-prev, prev, None)
    assert math.isclose(flip["rms_delta"], 0.0, abs_tol=1e-12)
    assert math.isclose(flip["move"], 2.0)
    first = rings.tensor_stats(cur, None, None)
    assert first["move"] is None and first["rel_move0"] is None


def test_head_slices_qkv_layout():
    n_heads, hd, d = 2, 3, 4
    # 행 번호를 값으로: (head, q|k|v, head_dim) 순서로 쌓였는지 본다
    w = torch.arange(3 * n_heads * hd, dtype=torch.float32)[:, None].expand(-1, d).clone()
    sl = {(h, p): t for h, p, t in rings.head_slices("attention.query_key_value", "weight", w, 2)}
    assert sl[(0, "q")][:, 0].tolist() == [0, 1, 2]
    assert sl[(0, "v")][:, 0].tolist() == [6, 7, 8]
    assert sl[(1, "q")][:, 0].tolist() == [9, 10, 11]
    o = torch.arange(n_heads * hd, dtype=torch.float32)[None, :].expand(d, -1).clone()
    so = {h: t for h, _, t in rings.head_slices("attention.dense", "weight", o, n_heads)}
    assert so[1][0].tolist() == [3, 4, 5]
    assert rings.head_slices("attention.dense", "bias", torch.zeros(d), n_heads) == []


def test_param_rings_rows_and_na():
    cur = {
        "gpt_neox.layers.0.attention.query_key_value.weight": torch.ones(12, 4),
        "gpt_neox.layers.0.attention.dense.weight": torch.ones(4, 4),
        "gpt_neox.layers.0.attention.dense.bias": torch.ones(4),
        "gpt_neox.layers.0.attention.rotary_emb.inv_freq": torch.ones(2),
    }
    rows = rings.param_rings(cur, None, None, n_heads=2)
    qkv = [r for r in rows if r["module"] == "attention.query_key_value"]
    # 모듈 행 1 + head 2 × q·k·v 3 = 7, bias 가 없으니 N/A 행 1
    assert len([r for r in qkv if r["kind"] == "weight"]) == 7
    na = [r for r in qkv if r["kind"] == "bias"]
    assert len(na) == 1 and na[0]["na"] and na[0]["rms"] is None
    assert not any(r["module"] == "rotary" for r in rows)
    dense_heads = [r for r in rows if r["module"] == "attention.dense" and r["head"] is not None]
    assert len(dense_heads) == 2


def test_inputs_fixed_and_hashed():
    a = rings.repeat_tokens(5, 7, 10, 100, seed=0)
    assert a.shape == (5, 14)
    assert torch.equal(a[:, :7], a[:, 7:])
    assert torch.equal(a, rings.repeat_tokens(5, 7, 10, 100, seed=0))
    assert rings.tokens_sha256(a) == rings.tokens_sha256(rings.repeat_tokens(5, 7, 10, 100, 0))
    assert rings.tokens_sha256(a) != rings.tokens_sha256(rings.repeat_tokens(5, 7, 10, 100, 1))
    c = rings.control_tokens(5, 7, 10, 100, seed=2)
    assert c.shape == (5, 14) and int(c.min()) >= 10 and int(c.max()) < 100


def test_induction_score_perfect_head():
    b, h, length = 3, 2, 5
    t = 2 * length
    attn = torch.zeros(b, h, t, t)
    q, k = rings.induction_positions(length)
    attn[:, 0, q, k] = 1.0  # head 0: 완벽한 반복 패턴 탐지
    attn[:, 1, :, 0] = 1.0  # head 1: 첫 토큰만 봄
    score = rings.induction_sums(attn, length) / (b * (length - 1))
    assert score.tolist() == [1.0, 0.0]
    # 두 번째 복사본 위치 L+i 의 토큰이 r_i, 키 위치 i+1 의 토큰이 r_{i+1}
    toks = rings.repeat_tokens(1, length, 0, 1000, seed=3)[0]
    assert all(int(toks[qq]) == int(toks[kk - 1]) for qq, kk in zip(q, k, strict=True))


def test_repeat_behavior():
    length, vocab = 4, 10
    toks = rings.repeat_tokens(2, length, 0, vocab, seed=0)
    logits = torch.zeros(2, 2 * length, vocab + 3)
    pos = torch.arange(length, 2 * length - 1)
    logits[:, pos, :] = 0.0
    for bi in range(2):
        for p in pos.tolist():
            logits[bi, p, toks[bi, p + 1]] = 3.0
    logits[:, :, vocab:] = 100.0  # 토크나이저 밖 빈 칸 — n_vocab 으로 빼야 한다
    out = rings.repeat_behavior(logits, toks, length, n_vocab=vocab)
    assert out["logit_diff"].shape == (2, length - 1)
    assert torch.allclose(out["logit_diff"], torch.full((2, length - 1), 3.0))
    assert out["acc"].mean() == 1.0
    s = rings.summarize_behavior([out])
    assert math.isclose(s["logit_diff_median"], 3.0) and s["acc"] == 1.0
