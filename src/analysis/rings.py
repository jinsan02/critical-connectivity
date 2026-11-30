"""EXP-11 학습 나이테 지표 (기획서 v0.6 §28.3 · §28.4 · §28.7). 탐색 실험이며 판정에 쓰지 않는다.

- 파라미터 나이테: 연속 체크포인트 두 개의 층 × 모듈(× head) 별
  RMS · RMS 증감 · 이동량 · 상대 이동량
- 기능 나이테: 반복 패턴 입력 r_1..r_L r_1..r_L 에서 head 별 반복 패턴 탐지 점수 (prefix matching)
- 행동 나이테: 두 번째 복사본의 로짓 차이(정답 − 최고 오답) · 손실 · top-1 정확도

모델 의존 부분은 GPT-NeoX(Pythia) 파라미터 이름 규칙뿐이다. transformers 는 여기서 쓰지 않는다
(측정 스크립트 ``scripts/exp11_measure.py`` 만 쓴다).
"""

from __future__ import annotations

import hashlib
import math
import re

import numpy as np
import torch

# GPT-NeoX 이름 → (층, 모듈). 이 목록에 없는 텐서
# (회전 위치 inv_freq, 인과 마스크 버퍼 등)는 재지 않는다.
_LAYER = re.compile(
    r"^gpt_neox\.layers\.(\d+)\.(attention\.query_key_value|attention\.dense|mlp\.dense_h_to_4h"
    r"|mlp\.dense_4h_to_h|input_layernorm|post_attention_layernorm)\.(weight|bias)$"
)
_TOP = {
    "gpt_neox.embed_in.weight": ("emb", "embed_in", "weight"),
    "gpt_neox.final_layer_norm.weight": ("final", "final_layer_norm", "weight"),
    "gpt_neox.final_layer_norm.bias": ("final", "final_layer_norm", "bias"),
    "embed_out.weight": ("out", "embed_out", "weight"),
}
MODULE_ORDER = [
    "input_layernorm",
    "attention.query_key_value",
    "attention.dense",
    "post_attention_layernorm",
    "mlp.dense_h_to_4h",
    "mlp.dense_4h_to_h",
]


def parse_name(name: str) -> tuple[str | int, str, str] | None:
    """파라미터 이름 → (층, 모듈, weight|bias). 재지 않는 텐서는 None."""
    if name in _TOP:
        return _TOP[name]
    m = _LAYER.match(name)
    if m is None:
        return None
    return int(m.group(1)), m.group(2), m.group(3)


def tensor_stats(cur: torch.Tensor, prev: torch.Tensor | None, init: torch.Tensor | None) -> dict:
    """FP64 로 계산. prev · init 이 없으면 해당 칸은 None."""
    c = cur.detach().double()
    rms = math.sqrt(float(c.pow(2).mean()))
    out = {"rms": rms, "rms_delta": None, "move": None, "rel_move": None, "rel_move0": None}
    if prev is not None:
        p = prev.detach().double()
        d = c - p
        out["rms_delta"] = rms - math.sqrt(float(p.pow(2).mean()))
        out["move"] = math.sqrt(float(d.pow(2).mean()))
        pn = float(p.norm())
        out["rel_move"] = float(d.norm()) / pn if pn > 0 else None
    if init is not None:
        i = init.detach().double()
        inn = float(i.norm())
        out["rel_move0"] = float((c - i).norm()) / inn if inn > 0 else None
    return out


def head_slices(module: str, kind: str, t: torch.Tensor, n_heads: int):
    """head 단위 조각. QKV 는 GPT-NeoX 배치 (head, q|k|v, head_dim, ·), 출력 사영은 head 별 열.

    반환: [(head, part, 텐서)] — 해당 없는 모듈이면 빈 목록.
    """
    if module == "attention.query_key_value":
        hd = t.shape[0] // (3 * n_heads)
        v = t.reshape(n_heads, 3, hd, *t.shape[1:])
        return [(h, part, v[h, k]) for h in range(n_heads) for k, part in enumerate("qkv")]
    if module == "attention.dense" and kind == "weight":
        hd = t.shape[1] // n_heads
        v = t.reshape(t.shape[0], n_heads, hd)
        return [(h, "o", v[:, h]) for h in range(n_heads)]
    return []


def param_rings(
    cur: dict[str, torch.Tensor],
    prev: dict[str, torch.Tensor] | None,
    init: dict[str, torch.Tensor] | None,
    n_heads: int,
) -> list[dict]:
    """층 × 모듈 × (weight|bias) 행 + head 조각 행. bias 가 없는 모듈은 값이 None 인 N/A 행."""
    rows = []
    seen: dict[tuple, set] = {}
    for name, t in cur.items():
        key = parse_name(name)
        if key is None or not t.is_floating_point():
            continue
        layer, module, kind = key
        seen.setdefault((layer, module), set()).add(kind)
        p = prev.get(name) if prev else None
        i = init.get(name) if init else None
        base = {"layer": layer, "module": module, "kind": kind, "head": None, "part": None}
        rows.append(base | tensor_stats(t, p, i) | {"na": False})
        psl = _by_head(module, kind, p, n_heads)
        isl = _by_head(module, kind, i, n_heads)
        for h, part, sl in head_slices(module, kind, t, n_heads):
            st = tensor_stats(sl, psl.get((h, part)), isl.get((h, part)))
            rows.append(base | {"head": h, "part": part} | st | {"na": False})
    for (layer, module), kinds in seen.items():
        if "bias" not in kinds and module not in ("embed_in", "embed_out"):
            na = dict.fromkeys(("rms", "rms_delta", "move", "rel_move", "rel_move0"))
            rows.append(
                {"layer": layer, "module": module, "kind": "bias", "head": None, "part": None}
                | na
                | {"na": True}
            )
    return sorted(rows, key=_order)


def _by_head(module, kind, t, n_heads) -> dict:
    if t is None:
        return {}
    return {(h, part): sl for h, part, sl in head_slices(module, kind, t, n_heads)}


def _order(r):
    layer = r["layer"]
    li = (
        -1
        if layer == "emb"
        else (10_000 if layer == "final" else 10_001 if layer == "out" else layer)
    )
    mi = MODULE_ORDER.index(r["module"]) if r["module"] in MODULE_ORDER else 0
    return (li, mi, r["kind"], -1 if r["head"] is None else r["head"], r["part"] or "")


# ---------------------------------------------------------------- 고정 입력


def repeat_tokens(n: int, length: int, low: int, high: int, seed: int) -> torch.Tensor:
    """(n, 2·length): 무작위 토큰열 r_1..r_L 을 한 번 반복 (§28.4, [63])."""
    r = np.random.default_rng(seed).integers(low, high, size=(n, length))
    return torch.from_numpy(np.concatenate([r, r], axis=1)).long()


def control_tokens(n: int, length: int, low: int, high: int, seed: int) -> torch.Tensor:
    """(n, 2·length): 반복 없는 무작위 토큰열 — 탐지 점수 · 행동 지표의 기준 범위."""
    r = np.random.default_rng(seed).integers(low, high, size=(n, 2 * length))
    return torch.from_numpy(r).long()


def tokens_sha256(t: torch.Tensor) -> str:
    a = np.ascontiguousarray(t.cpu().numpy().astype("<i8"))
    return hashlib.sha256(f"{a.shape}".encode() + a.tobytes()).hexdigest()


# ---------------------------------------------------------------- 기능 · 행동


def induction_positions(length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """두 번째 복사본의 r_i 위치(질의) → 첫 복사본의 r_{i+1} 위치(키). i = 1..L−1 (1부터 셈)."""
    i = torch.arange(length - 1)
    return length + i, i + 1


def induction_sums(attn: torch.Tensor, length: int) -> torch.Tensor:
    """attn (B, H, T, T) → head 별 탐지 가중치의 표본 합 (H,). 평균은 합 / (표본 수 · (L−1))."""
    q, k = induction_positions(length)
    return attn[:, :, q, k].double().sum(dim=(0, 2))


def repeat_behavior(
    logits: torch.Tensor, tokens: torch.Tensor, length: int, n_vocab: int | None = None
) -> dict[str, torch.Tensor]:
    """두 번째 복사본 위치 L..2L−2 에서 다음 토큰(r_2..r_L) 예측. 반환은 표본 × 위치 텐서.

    첫 복사본 마지막 위치(→ r_1)는 반복 시작을 알 수 없어 뺀다. ``n_vocab`` 을 주면 그 앞 로짓만
    쓴다 (출력층이 토크나이저보다 큰 경우의 빈 칸 제외).
    """
    pos = torch.arange(length, 2 * length - 1, device=logits.device)
    lg = logits[:, pos].float()
    if n_vocab is not None:
        lg = lg[..., :n_vocab]
    tgt = tokens[:, pos + 1].to(logits.device)
    correct = lg.gather(-1, tgt[..., None]).squeeze(-1)
    wrong = lg.scatter(-1, tgt[..., None], float("-inf")).amax(dim=-1)
    loss = torch.nn.functional.cross_entropy(lg.transpose(1, 2), tgt, reduction="none")
    return {
        "logit_diff": (correct - wrong).cpu(),
        "loss": loss.cpu(),
        "acc": (lg.argmax(dim=-1) == tgt).float().cpu(),
    }


def summarize_behavior(parts: list[dict[str, torch.Tensor]]) -> dict[str, float]:
    """표본별 평균 로짓 차이의 평균 · 중앙값 · 사분위, 위치 전체 손실 · 정확도."""
    diff = torch.cat([p["logit_diff"] for p in parts])
    per_sample = diff.mean(dim=1).double().numpy()
    q25, med, q75 = np.quantile(per_sample, [0.25, 0.5, 0.75])
    return {
        "logit_diff_mean": float(per_sample.mean()),
        "logit_diff_median": float(med),
        "logit_diff_q25": float(q25),
        "logit_diff_q75": float(q75),
        "loss": float(torch.cat([p["loss"] for p in parts]).double().mean()),
        "acc": float(torch.cat([p["acc"] for p in parts]).double().mean()),
    }
