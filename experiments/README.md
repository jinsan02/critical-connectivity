# experiments/

실험 기록. 커밋되는 것은 원장 · 산출물 목록 · run 별 요약과 지표 사본이다.

| 경로 | 내용 | git |
| --- | --- | --- |
| `LEDGER.tsv` | append-only 원장. 열 정의는 [`docs/LEDGER_SCHEMA.md`](../docs/LEDGER_SCHEMA.md) | 커밋 |
| `ARTIFACTS.tsv` | run 별 산출물 전체 목록 (가중치 경로 · 크기 · sha256) | 커밋 |
| `runs/<run_id>/` | `config.json` · `summary.json` · `metrics.parquet` 사본 · `artifacts.json`, 있으면 `snapshots.json` · `ceff.json` · `masks.json` (P6) | 커밋 (`raw/`, `*.log`, TensorBoard 이벤트 제외) |
| `logs/` | 대기열 · 분리 실행 로그 (`<대기열>-<시각>.log`, `launch-*.log`) | 본체에만 있다. 지금까지 커밋하지 않았다 |

체크포인트 (가중치) 는 `checkpoints/` 에 두고 목록 · sha256 만 커밋한다. 원본 지표 Parquet 은 `results/metrics/` (둘 다 git 밖). 모으기는 `scripts/collect_outputs.py` (대기열이 끝날 때 자동).
