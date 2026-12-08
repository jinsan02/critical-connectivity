"""Hugging Face 공개용 데이터셋 · 모델 폴더를 만든다 (업로드는 하지 않는다).

    python scripts/hf_export.py dataset --out C:/hf_release/dataset
    python scripts/hf_export.py model --out C:/hf_release/model \\
        --ckpt-root C:/critical-connectivity/checkpoints \\
        --ckpt-root C:/cc-dev/checkpoints --ckpt-root C:/cc-dev2/checkpoints

safetensors 가 있는 Python 에서 돌린다 (본체 ``C:\\exp11\\venv``, critconn torch 를 그대로 씀).

dataset (저장소 파일만 읽는다):
- ``data/runs.parquet``: 원장의 ``status == ok`` 행 (run 당 한 줄, 525) + ``config`` (JSON 문자열)
- ``data/curves.parquet``: run 별 ``metrics.parquet`` 를 이어 붙임
  (+ run_id · phase · arch · rho · router)
- ``data/ledger.tsv``: 원장 원본 (start 행 포함)
- ``data/exp11/*.csv``: EXP-11 측정 · 개입 결과
- ``README.md``: 데이터셋 카드는 ``docs/hf/dataset_card.md`` 를 복사한다

model (본체 체크포인트를 읽는다):
- ``MODEL_RUNS`` 의 run 마다 ``<run_id>/`` 에 ``config.json`` · ``summary.json`` ·
  ``*.safetensors``.
  ``trajectory`` run 은 t0 · 스냅샷 · final, ``final`` run 은 t0 · final 만.
- 원본 ``.pt`` 의 sha256 을 run 의 ``artifacts.json`` 과 대조한다. 다르면 멈춘다.
- safetensors 메타데이터에 run_id · step · 원본 sha256 을 적는다. 텐서 값은 bf16 그대로다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 고른 run (2026-12-08). 기준: 확증 분석의 중심인 P4 (ρ 6.1 ~ 9.9%) Seed 0 과,
# 같은 ρ 근처의 Router 종류 비교 (P3 고정 무작위 · 해시), 밀도 양 끝 (P2 ρ 0 · 100%),
# 외부 과제 (P7).
MODEL_RUNS = {
    "trajectory": [
        "p4_exp02_cross_r0.0612245_i0m0o0",
        "p4_exp02_pmix_r0.0612245_i0m0o0",
        "p3_exp04_crossrand_r0.06_i0m0o0",
        "p3_exp04_crosshash_r0.06_i0m0o0",
    ],
    "final": [
        "p4_exp02_cross_r0.0714286_i0m0o0",
        "p4_exp02_cross_r0.0841837_i0m0o0",
        "p4_exp02_cross_r0.0994898_i0m0o0",
        "p4_exp02_pmix_r0.0714286_i0m0o0",
        "p4_exp02_pmix_r0.0841837_i0m0o0",
        "p4_exp02_pmix_r0.0994898_i0m0o0",
        "p2_exp02_cross_r0_i0m0o0",
        "p2_exp02_cross_r1_i0m0o0",
        "p2_exp02_pmix_r0_i0m0o0",
        "p2_exp02_pmix_r1_i0m0o0",
        "p7_exp06_cross_r0.0612245_i0m0o0",
        "p7_exp06_cross_r1_i0m0o0",
    ],
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _num(v: str):
    if v in ("", "NA"):
        return None
    try:
        return float(v)
    except ValueError:
        return v


def export_dataset(out: Path) -> None:
    import polars as pl

    runs_dir = ROOT / "experiments" / "runs"
    lines = (ROOT / "experiments" / "LEDGER.tsv").read_text(encoding="utf-8").splitlines()
    head = lines[0].split("\t")
    ok = [dict(zip(head, ln.split("\t"), strict=True)) for ln in lines[1:]]
    ok = [r for r in ok if r["status"] == "ok"]
    text_cols = {"ts_utc", "run_id", "phase", "exp_id", "status", "arch", "task", "router"}
    text_cols |= {"stop_reason", "git_commit", "config_sha256", "env_sha256", "note"}
    rows = []
    for r in ok:
        row = {k: (v if k in text_cols else _num(v)) for k, v in r.items()}
        row["config"] = (runs_dir / r["run_id"] / "config.json").read_text(encoding="utf-8")
        rows.append(row)
    runs = pl.DataFrame(rows, infer_schema_length=None)
    if runs["run_id"].n_unique() != len(runs):
        raise SystemExit("원장 ok 행에 run_id 중복")
    curves = []
    for r in ok:
        m = pl.read_parquet(runs_dir / r["run_id"] / "metrics.parquet")
        keep = {
            "run_id": r["run_id"],
            "phase": r["phase"],
            "arch": r["arch"],
            "rho": _num(r["rho"]),
            "router": r["router"],
        }
        curves.append(m.with_columns(*[pl.lit(v).alias(k) for k, v in keep.items()]))
    curves = pl.concat(curves, how="diagonal_relaxed")
    lead = ["run_id", "phase", "arch", "rho", "router"]
    curves = curves.select(lead + [c for c in curves.columns if c not in lead])
    data = out / "data"
    (data / "exp11").mkdir(parents=True, exist_ok=True)
    runs.write_parquet(data / "runs.parquet")
    curves.write_parquet(data / "curves.parquet")
    shutil.copy2(ROOT / "experiments" / "LEDGER.tsv", data / "ledger.tsv")
    ex = ROOT / "results" / "exp11" / "pythia160m-deduped"
    for f in sorted(ex.glob("*.csv")) + [ex / "inputs.json", ex / "ablation_summary.json"]:
        if f.exists():
            shutil.copy2(f, data / "exp11" / f.name)
    shutil.copy2(ROOT / "docs" / "hf" / "dataset_card.md", out / "README.md")
    print(f"runs {len(runs)} · curves {len(curves)} 행 → {out}")


def _artifact_sha(run_id: str) -> dict[str, str]:
    art = json.loads((ROOT / "experiments" / "runs" / run_id / "artifacts.json").read_text("utf-8"))
    return {Path(f["path"]).name: f["sha256"] for f in art["files"] if f["path"].endswith(".pt")}


def export_model(out: Path, ckpt_roots: list[Path]) -> None:
    import torch
    from safetensors.torch import save_file

    total = 0
    index = []
    for kind, run_ids in MODEL_RUNS.items():
        for run_id in run_ids:
            src = next((r / run_id for r in ckpt_roots if (r / run_id).is_dir()), None)
            if src is None:
                raise SystemExit(f"체크포인트 폴더 없음: {run_id}")
            want = _artifact_sha(run_id)
            names = ["t0.pt", "final.pt"]
            if kind == "trajectory":
                names = ["t0.pt", *sorted(p.name for p in src.glob("snap_*.pt")), "final.pt"]
            dst = out / run_id
            dst.mkdir(parents=True, exist_ok=True)
            for meta in ("config.json", "summary.json", "snapshots.json"):
                p = ROOT / "experiments" / "runs" / run_id / meta
                if p.exists():
                    shutil.copy2(p, dst / meta)
            files = []
            for name in names:
                digest = sha256(src / name)
                if want.get(name) != digest:
                    raise SystemExit(f"sha256 불일치: {run_id}/{name}")
                st = torch.load(src / name, map_location="cpu", weights_only=True)
                sd = {k: v.contiguous() for k, v in st["state_dict"].items()}
                meta = {"run_id": run_id, "step": str(st["step"]), "source_sha256": digest}
                target = dst / name.replace(".pt", ".safetensors")
                save_file(sd, str(target), metadata=meta)
                total += target.stat().st_size
                files.append({"file": target.name, "step": st["step"], "source_sha256": digest})
            index.append({"run_id": run_id, "kind": kind, "files": files})
            print(f"{run_id}: {len(files)} 파일", flush=True)
    (out / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    shutil.copy2(ROOT / "docs" / "hf" / "model_card.md", out / "README.md")
    print(f"합계 {total / 1e9:.1f} GB → {out}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("dataset", "model"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ckpt-root", type=Path, action="append", default=[])
    args = ap.parse_args(argv)
    if args.what == "dataset":
        export_dataset(args.out)
    else:
        if not args.ckpt_root:
            raise SystemExit("--ckpt-root 를 하나 이상 준다")
        export_model(args.out, args.ckpt_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
