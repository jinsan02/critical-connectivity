# experiments/

실험 기록. 커밋되는 것은 원장 · 산출물 목록 · run 별 요약과 지표 사본이다.

| 경로 | 내용 | git |
| --- | --- | --- |
| `LEDGER.tsv` | append-only 원장. 열 정의는 [`docs/LEDGER_SCHEMA.md`](../docs/LEDGER_SCHEMA.md) | 커밋 |
| `ARTIFACTS.tsv` | run 별 산출물 전체 목록 (가중치 경로 · 크기 · sha256) | 커밋 |
| `runs/<run_id>/` | `config.json` · `summary.json` · `metrics.parquet` 사본 · `artifacts.json`, 있으면 `snapshots.json` · `ceff.json` · `masks.json` (P6) | 커밋 (`raw/`, `*.log`, TensorBoard 이벤트 제외) |
| `logs/` | 대기열 · 분리 실행 로그 (`<대기열>-<시각>.log`, `launch-*.log`, `chain-*.log`, `ceff-*.log`, `make_masks-p6.log`). P2 ~ P7 22개, 12-08 에 세 작업 트리(본체 라이브 · `C:\cc-dev` · `C:\cc-dev2`)에서 모아 내용을 고치지 않고 커밋. 텍스트 18개는 git 이 줄바꿈만 LF 로 저장한다. `launch-p6a` · `launch-p6b` · `launch-p7` · `make_masks-p6` 는 UTF-16 LE 라 (PowerShell 리디렉션, T-005) git 이 바이너리로 그대로 저장한다 | 커밋 |

체크포인트 (가중치) 는 `checkpoints/` 에 두고 목록 · sha256 만 커밋한다. 원본 지표 Parquet 은 `results/metrics/` (둘 다 git 밖). 모으기는 `scripts/collect_outputs.py` (대기열이 끝날 때 자동).
