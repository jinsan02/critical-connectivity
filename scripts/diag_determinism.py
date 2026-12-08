"""실행 간 비결정성 진단 (T-015) — 같은 설정을 두 번 돌려 가중치를 비교한다.

    python scripts/diag_determinism.py --model configs/model/parallel_mixing.yaml \\
        --out C:/t015/diag --tag base --steps 200 --set train.weight_decay=1.0
    python scripts/diag_determinism.py ... --deterministic   # 결정론 모드: 비결정 연산이면 오류

- 저장소 밖 ``--out`` 아래 ``<tag>_a`` · ``<tag>_b`` 에 run 두 개를 만든다 (저장소 원장은 그대로).
- ``--deterministic``: ``torch.use_deterministic_algorithms(True)`` 와
  ``CUBLAS_WORKSPACE_CONFIG=:4096:8``. 결정적 구현이 없는 연산은 RuntimeError 로 이름을 낸다.
- ``--warn-only``: 오류 대신 경고만 내고 끝까지 돈다 (여러 연산을 한 번에 본다).
- 끝나면 두 run 의 최종 가중치 텐서를 비교해 다른 텐서 수와 최대 차이를 출력한다.
- 학습 코드는 바꾸지 않는다. 진단 전용이다.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def compare(a: Path, b: Path) -> dict:
    import torch  # noqa: PLC0415

    sa = torch.load(a, map_location="cpu", weights_only=False)["state_dict"]
    sb = torch.load(b, map_location="cpu", weights_only=False)["state_dict"]
    diff = {}
    for k in sa:
        d = (sa[k].float() - sb[k].float()).abs().max().item()
        if d > 0:
            diff[k] = d
    top = sorted(diff.items(), key=lambda kv: -kv[1])[:8]
    return {"tensors": len(sa), "different": len(diff), "top": top}


def patch_mix(which: str) -> None:
    """B-5 ``_mix`` 의 모으기(``x[src]``) · 더하기(``index_add``) 를 one-hot 행렬곱으로 바꾼다.

    one-hot 행렬곱은 atomic 덧셈을 쓰지 않는다. 진단 전용 (학습 코드 파일은 그대로).
    """
    import torch  # noqa: PLC0415

    from src.models.parallel_mixing import ParallelMixing  # noqa: PLC0415

    def _mix(self, k, x):
        edges = self._edges_at[k]
        src, dst = getattr(self, f"_src{k}"), getattr(self, f"_dst{k}")
        down = torch.stack([self.adapters[e].down.weight for e in edges])
        up = torch.stack([self.adapters[e].up.weight for e in edges])
        e, (n, b, t, d) = len(edges), x.shape
        if which in ("gather", "both"):
            s = torch.nn.functional.one_hot(src, n).to(x.dtype)  # (E, N)
            xs = (s @ x.reshape(n, -1)).view(e, b, t, d)
        else:
            xs = x[src]
        z = torch.bmm(xs.reshape(e, b * t, d), down.transpose(1, 2))
        msg = torch.bmm(z, up.transpose(1, 2)).view(e, b, t, d).to(x.dtype)
        if which in ("add", "both"):
            dm = torch.nn.functional.one_hot(dst, n).to(x.dtype).T  # (N, E)
            return (dm @ msg.reshape(e, -1)).view(n, b, t, d)
        return torch.zeros_like(x).index_add(0, dst, msg)

    ParallelMixing._mix = _mix


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=ROOT / "configs" / "data" / "add97.yaml")
    ap.add_argument("--train", type=Path, default=ROOT / "configs" / "train" / "base.yaml")
    ap.add_argument("--set", action="append", default=[], dest="sets")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--warn-only", action="store_true")
    ap.add_argument("--patch", choices=("none", "gather", "add", "both"), default="none")
    args = ap.parse_args(argv)

    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch  # noqa: PLC0415

    from scripts.train import run_job  # noqa: PLC0415

    if args.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=args.warn_only)
    if args.patch != "none":
        patch_mix(args.patch)
    sets = [*args.sets, f"train.s_max={args.steps}", "train.early_stop.enabled=false"]
    seen: list[str] = []
    ckpts = []
    for side in ("a", "b"):
        out = args.out / f"{args.tag}_{side}"
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            s = run_job("diag", args.model, args.data, args.train, sets, out)
        seen += sorted({str(x.message)[:300] for x in w if "deterministic" in str(x.message)})
        ckpts.append(out / "checkpoints" / "diag" / "final.pt")
        print(json.dumps({k: s.get(k) for k in ("steps_done", "eval_acc")}, ensure_ascii=False))
    for msg in sorted(set(seen)):
        print("WARN", msg)
    print(json.dumps(compare(*ckpts), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
