"""Router 0 분배의 유효 체인 수 $n_{eff}$ (prereg-v2 2 · 5절).

평가 스텝마다 기록한 첫 층 블록 사용 비율 u (``metrics.parquet`` 의 ``block_usage[0]``)로
exp(엔트로피) 를 구하고, 스텝 ≤ w 인 평가의 평균을 낸다. 1 이면 한 체인, 8 이면 8 체인에 고르게.
P3 탐색(``reports/p3/routing.py``) · P1 ~ P4 종합(``reports/p1234/analyze.py``) 과 같은 정의다.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

WINDOW = 1000  # 처음 1,000 스텝 (P3b 강제 기간과 같다)


def exp_entropy(usage: Sequence[float]) -> float:
    p = np.clip(np.asarray(usage, float), 1e-12, 1.0)
    p = p / p.sum()
    return math.exp(-float((p * np.log(p)).sum()))


def n_eff_from_rows(rows: Iterable[tuple[int, list | None]], w: int = WINDOW) -> float | None:
    """(step, block_usage) 행들에서 스텝 ≤ w 의 첫 층 exp 엔트로피 평균. 기록이 없으면 None."""
    vals = [exp_entropy(u[0]) for step, u in rows if u and step <= w]
    return float(np.mean(vals)) if vals else None


def n_eff_run(run_dir: Path, w: int = WINDOW) -> float | None:
    import pyarrow.parquet as pq  # noqa: PLC0415

    t = pq.read_table(Path(run_dir) / "metrics.parquet")
    if "block_usage" not in t.column_names:
        return None
    rows = zip(t["step"].to_pylist(), t["block_usage"].to_pylist(), strict=True)
    return n_eff_from_rows(rows, w)
