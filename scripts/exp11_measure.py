"""EXP-11 MVP: Pythia 공개 체크포인트의 학습 나이테를 잰다 (기획서 v0.6 §28.6, 탐색).

    python scripts/exp11_measure.py --hf-root C:\\exp11\\hf --out results/exp11/pythia160m-deduped

본체 환경은 ``C:\\exp11\\venv`` (transformers 가 있는 venv, ``env/exp11/README.md``).
체크포인트 위치와 revision 커밋은 ``env/exp11/manifest-20261130.json`` 에서 읽는다.

출력 (``--out``):
- ``inputs.json``: 고정 입력 설정과 토큰 sha256 (탐색 집합 A · 검증 집합 B · 반복 없는 대조)
- ``params.csv``: 구간 (이전 → 현재 체크포인트) 별 층 × 모듈(× head)
  RMS · 증감 · 이동량 · 상대 이동량
- ``heads.csv``: 체크포인트 × 층 × head 반복 패턴 탐지 점수 (A · 대조)
- ``behavior.csv``: 체크포인트 × 입력 집합 별 로짓 차이 · 손실 · 정확도
- ``meta.json``: 모델 · revision · 버전 · 장치 · 시간

검증 집합 B 는 토큰과 해시만 만들어 둔다. 개입(head mean ablation, §28.5)은 B 로만 잰다 — 다음 단계.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.analysis import rings  # noqa: E402

REPO = "EleutherAI/pythia-160m-deduped"
STEPS = [0, 128, 256, 512, 1000, 2000, 4000, 16000]
TOKENS_PER_STEP = 1024 * 2048  # 배치 1,024 × 길이 2,048 (§28.6)


def snapshot_dirs(manifest: Path, hf_root: Path) -> dict[int, tuple[Path, str]]:
    m = json.loads(manifest.read_text(encoding="utf-8"))
    out = {}
    for s in STEPS:
        rel = Path(m[f"step{s}/model.safetensors"]["path"].replace("\\", "/"))
        out[s] = (hf_root / rel.parent, m[f"step{s}/_commit"])
    return out


def load_state(d: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    return load_file(str(d / "model.safetensors"), device="cpu")


def run_inputs(model, tokens: torch.Tensor, length: int, batch: int, device: str, n_vocab: int):
    n_layers = model.config.num_hidden_layers
    n_heads = model.config.num_attention_heads
    sums = torch.zeros(n_layers, n_heads, dtype=torch.float64)
    parts = []
    with torch.inference_mode():
        for b in range(0, len(tokens), batch):
            x = tokens[b : b + batch].to(device)
            out = model(input_ids=x, output_attentions=True)
            for li, a in enumerate(out.attentions):
                sums[li] += rings.induction_sums(a, length).cpu()
            parts.append(rings.repeat_behavior(out.logits, x, length, n_vocab))
    scores = sums / (len(tokens) * (length - 1))
    return scores, rings.summarize_behavior(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--hf-root", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=ROOT / "env/exp11/manifest-20261130.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=1000, help="반복 입력 수 (§28.4: 1,000)")
    ap.add_argument("--length", type=int, default=50, help="반복 단위 길이 (§28.4: 50)")
    ap.add_argument("--low", type=int, default=1000, help="무작위 토큰 ID 하한 (포함)")
    ap.add_argument("--high", type=int, default=50000, help="무작위 토큰 ID 상한 (제외)")
    ap.add_argument("--seed-a", type=int, default=0)
    ap.add_argument("--seed-b", type=int, default=1)
    ap.add_argument("--seed-control", type=int, default=2)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--steps", type=int, nargs="*", default=STEPS)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=0, help="CPU 스레드 수 (0 = 기본값)")
    args = ap.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)

    from transformers import GPTNeoXForCausalLM
    from transformers import __version__ as tf_version

    dirs = snapshot_dirs(args.manifest, args.hf_root)
    args.out.mkdir(parents=True, exist_ok=True)
    sets = {
        "A": rings.repeat_tokens(args.n, args.length, args.low, args.high, args.seed_a),
        "B": rings.repeat_tokens(args.n, args.length, args.low, args.high, args.seed_b),
        "control": rings.control_tokens(
            args.n, args.length, args.low, args.high, args.seed_control
        ),
    }
    inputs = {
        "n": args.n,
        "length": args.length,
        "token_range": [args.low, args.high],
        "seeds": {"A": args.seed_a, "B": args.seed_b, "control": args.seed_control},
        "sha256": {k: rings.tokens_sha256(v) for k, v in sets.items()},
        "note": "A: head 선택 · 지표, B: 개입 검증용 (아직 안 씀), control: 반복 없는 대조",
    }
    (args.out / "inputs.json").write_text(json.dumps(inputs, indent=1), encoding="utf-8")

    init = load_state(dirs[0][0]) if 0 in dirs else None
    prev, prev_step = None, None
    prow, hrow, brow, times = [], [], [], {}
    for s in args.steps:
        d, commit = dirs[s]
        t0 = time.time()
        cur = load_state(d)
        model = GPTNeoXForCausalLM.from_pretrained(
            str(d), torch_dtype=torch.float32, attn_implementation="eager"
        ).to(args.device)
        model.eval()
        cfg = model.config
        dtok = None if prev_step is None else (s - prev_step) * TOKENS_PER_STEP
        for r in rings.param_rings(cur, prev, init, cfg.num_attention_heads):
            mpt = None if r["move"] is None or not dtok else r["move"] / dtok
            prow.append(
                {"step_prev": prev_step, "step": s, "dtok": dtok} | r | {"move_per_tok": mpt}
            )
        n_vocab = min(cfg.vocab_size, 50277)  # 토크나이저 크기 (출력층 50,304 중 빈 칸 제외)
        for name in ("A", "control"):
            scores, beh = run_inputs(
                model, sets[name], args.length, args.batch, args.device, n_vocab
            )
            if name == "A":
                rep = scores
            else:
                for li in range(scores.shape[0]):
                    for h in range(scores.shape[1]):
                        hrow.append(
                            {
                                "step": s,
                                "tokens": s * TOKENS_PER_STEP,
                                "layer": li,
                                "head": h,
                                "score_repeat": float(rep[li, h]),
                                "score_control": float(scores[li, h]),
                            }
                        )
            brow.append({"step": s, "tokens": s * TOKENS_PER_STEP, "set": name} | beh)
        times[s] = {"seconds": round(time.time() - t0, 1), "commit": commit}
        print(
            f"step{s}: {times[s]['seconds']}s · 최고 탐지 점수 {float(rep.max()):.3f} "
            f"· 반복 정확도 {brow[-2]['acc']:.3f}",
            flush=True,
        )
        prev, prev_step = cur, s
        del model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    _write(args.out / "params.csv", prow)
    _write(args.out / "heads.csv", hrow)
    _write(args.out / "behavior.csv", brow)
    meta = {
        "repo": REPO,
        "checkpoints": times,
        "tokens_per_step": TOKENS_PER_STEP,
        "torch": torch.__version__,
        "transformers": tf_version,
        "device": args.device
        if not args.device.startswith("cuda")
        else torch.cuda.get_device_name(),
        "dtype": "float32",
        "python": platform.python_version(),
        "argv": sys.argv[1:],
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return 0


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: "" if v is None else v for k, v in r.items()})


if __name__ == "__main__":
    raise SystemExit(main())
